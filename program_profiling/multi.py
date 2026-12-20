# -*- coding: utf-8 -*-
"""multi-program life-flow runner: N programs, 6 event kinds, wall+model truth, resume.

Events (one JSON per line, `t` = monotonic since run start):
  run, req_start, first_token, req_end, tool_start, tool_end, program_end, summary
Every event carries pid. `dur_model_s` (cost model) and `wall_s` (measured) are both recorded.
"""
import argparse, hashlib, json, math, os, random, sys, threading, time, traceback

from tools import TOOLS, eta_class, sample_dur, validate_args
import pred_online
try:
    from . import trajectory
    from .sim import FakeWorkspaceState, fake_detailed
except Exception:  # pragma: no cover - script mode
    import trajectory
    from sim import FakeWorkspaceState, fake_detailed
try:  # both ``python -m harness.multi`` and ``python harness/multi.py``
    from program_profiling import arrival as _arrival, pauses as _pauses, workload as _workload
    from program_profiling import tool_time as _tool_time
    from program_profiling.events_schema import SCHEMA_VERSION
    from program_profiling.version import HARNESS_VERSION
except Exception:  # pragma: no cover - script mode
    import arrival as _arrival
    import pauses as _pauses
    import workload as _workload
    import tool_time as _tool_time
    from events_schema import SCHEMA_VERSION
    from version import HARNESS_VERSION

CLOCK = "monotonic-relative-t0"
FAKE_TOOL_BACKEND = "synthetic-duration-model"

_PM = pred_online.load()
_HIST = {}

OUT_LEN = {'view_file': (6.0, 0.9), 'grep': (6.6, 1.0), 'edit_file': (2.2, 0.6),
           'run_pytest': (7.4, 1.3), 'run_build': (8.2, 1.1), 'batch_script': (6.9, 1.2)}
P_FAIL = {'view_file': 0.05, 'grep': 0.10, 'edit_file': 0.12,
          'run_pytest': 0.35, 'run_build': 0.20, 'batch_script': 0.15}

TOOL_MIX = [("view_file", 30), ("grep", 22), ("edit_file", 18), ("run_pytest", 15), ("run_build", 6), ("batch_script", 9)]
LOCK = threading.Lock()
_STATS = {}
STATE_SCHEMA = "harness-state/v1"


class ResumeError(Exception):
    """Raised when a resume archive cannot be validated without guessing."""


def _bad(msg):
    raise SystemExit("[multi] " + msg)


def _derive_seed(seed, pid, purpose="flow"):
    """Stable per-program/per-purpose seed (does not collide across base seeds)."""
    h = hashlib.sha256(("harness-multi|%s|%s|%s" % (seed, pid, purpose)).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _finite_num(name, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError("%s must be a finite number, got %r" % (name, v))
    return float(v)


def _finite_int(name, v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("%s must be an integer, got %r" % (name, v))
    return v


def _source_fingerprint():
    """Hash sibling modules that determine generated behaviour."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = ["multi.py", "tools.py", "tool_time.py", "tool_time.json", "arrival.py",
             "pauses.py", "pred_online.py", "sim.py", "trajectory.py", "tool_joint.py",
             "events_schema.py"]
    out = {}
    for fn in files:
        p = os.path.join(here, fn)
        try:
            with open(p, "rb") as f:
                out[fn] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            out[fn] = None
    return out


def _read_state_records(path):
    """Read state.jsonl tolerating a truncated/corrupt trailing line (crash-safe).

    Returns ``(records, bad_lines)``; never raises on malformed lines.
    """
    recs, bad = [], 0
    if not os.path.exists(path):
        return recs, bad
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    bad += 1
                    continue
                if isinstance(rec, dict):
                    recs.append(rec)
                else:
                    bad += 1
    except Exception:
        pass
    return recs, bad


def _reset_stats():
    with LOCK:
        _STATS.clear()
        _STATS.update({"n": 0, "durs": [], "by_family": {}})


def _record_dur(name, dm):
    with LOCK:
        _STATS["n"] += 1
        _STATS["durs"].append(float(dm))
        _STATS["by_family"].setdefault(name, []).append(float(dm))


def _pct(sorted_vals, p):
    if not sorted_vals:
        return None
    # linear-interpolated quantile (matches fidelity.py / numpy default)
    pos = (len(sorted_vals) - 1) * float(p)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac, 4)


def _realized(threshold):
    with LOCK:
        durs = sorted(_STATS.get("durs", []))
        by_family = {k: sorted(v) for k, v in _STATS.get("by_family", {}).items()}
    n = len(durs)
    if not n:
        return {"n": 0, "long_threshold_s": threshold}
    long_n = sum(1 for x in durs if x >= threshold)
    fam = {}
    for k, v in by_family.items():
        fam[k] = {"n": len(v), "median": _pct(v, 0.5), "p90": _pct(v, 0.9),
                  "max": round(v[-1], 4),
                  "long_share": round(sum(1 for x in v if x >= threshold) / len(v), 4)}
    return {"n": n, "long_threshold_s": threshold,
            "long_share": round(long_n / n, 4),
            "median": _pct(durs, 0.5), "p90": _pct(durs, 0.9), "max": round(durs[-1], 4),
            "by_family": fam}


def _archive_realized(ev_path, threshold):
    """Realized duration stats over *all* tool_end events in the archive."""
    pairs = []
    if os.path.exists(ev_path):
        try:
            with open(ev_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(e, dict) and e.get("kind") == "tool_end":
                        try:
                            pairs.append((str(e.get("tool")), float(e["dur_model_s"])))
                        except (KeyError, TypeError, ValueError):
                            pass
        except OSError:
            pass
    n = len(pairs)
    if not n:
        return {"n": 0, "long_threshold_s": threshold}
    durs = sorted(d for _, d in pairs)
    by_family = {}
    for name, d in pairs:
        by_family.setdefault(name, []).append(d)
    fam = {}
    for k, v in by_family.items():
        v.sort()
        fam[k] = {"n": len(v), "median": _pct(v, 0.5), "p90": _pct(v, 0.9),
                  "max": round(v[-1], 4),
                  "long_share": round(sum(1 for x in v if x >= threshold) / len(v), 4)}
    return {"n": n, "long_threshold_s": threshold,
            "long_share": round(sum(1 for x in durs if x >= threshold) / n, 4),
            "median": _pct(durs, 0.5), "p90": _pct(durs, 0.9), "max": round(durs[-1], 4),
            "by_family": fam}


def _ensure_trailing_newline(path):
    """Make appends safe after a crash-truncated last line."""
    if not os.path.exists(path):
        return
    try:
        with open(path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                return
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
    except OSError:
        pass


_STEP_SEQ = ("req_start", "first_token", "req_end", "tool_start", "tool_end")


def _validate_resume_state(path, expected_turns, config_fp, trajectory_model="fixed"):
    """Strictly parse state.jsonl; raise ResumeError on any ambiguity."""
    latest = {}
    kept_raw = []
    try:
        with open(path, encoding="utf-8") as f:
            raw_lines = f.readlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ResumeError("cannot read state.jsonl: %s" % exc)
    for ln, raw in enumerate(raw_lines, 1):
        if not raw.strip():
            continue
        is_last = all(not x.strip() for x in raw_lines[ln:])
        if not raw.endswith("\n"):
            if is_last:
                break
            raise ResumeError("state.jsonl:%d is a truncated line (no newline)" % ln)
        try:
            rec = json.loads(raw)
        except Exception as exc:
            if is_last:
                break
            raise ResumeError("state.jsonl:%d is not valid JSON (%s)" % (ln, exc))
        if not isinstance(rec, dict):
            if is_last:
                break
            raise ResumeError("state.jsonl:%d is not an object" % ln)
        if rec.get("schema") != STATE_SCHEMA:
            raise ResumeError("state.jsonl:%d unsupported schema %r" % (ln, rec.get("schema")))
        pid = rec.get("pid")
        if pid not in expected_turns:
            raise ResumeError("state.jsonl:%d unknown pid %r" % (ln, pid))
        try:
            turns = _finite_int("turns", rec.get("turns"))
            done = _finite_int("step_done", rec.get("step_done"))
            ctx = _finite_int("ctx", rec.get("ctx"))
        except ValueError as exc:
            raise ResumeError("state.jsonl:%d %s" % (ln, exc))
        if turns != int(expected_turns[pid]):
            raise ResumeError("state.jsonl:%d turns=%r != effective turns %r for %s"
                              % (ln, turns, expected_turns[pid], pid))
        if rec.get("config_fp") != config_fp:
            raise ResumeError("state.jsonl:%d config_fp differs from current config" % ln)
        rec_tm = rec.get("trajectory_model", "fixed")
        if trajectory_model == "agentic":
            if rec_tm != "agentic":
                raise ResumeError("state.jsonl:%d is not an agentic trajectory state" % ln)
            ts = rec.get("traj_state")
            try:
                trajectory.validate_state(ts, turns)
            except Exception as exc:
                raise ResumeError("state.jsonl:%d invalid traj_state (%s)" % (ln, exc))
            if int(ts.get("turn", -1)) != done:
                raise ResumeError("state.jsonl:%d traj_state.turn != step_done" % ln)
            finished = rec.get("finished")
            if not isinstance(finished, bool):
                raise ResumeError("state.jsonl:%d finished must be bool" % ln)
            end_reason = rec.get("end_reason")
            if finished and end_reason not in ("final", "max_turns"):
                raise ResumeError("state.jsonl:%d finished without valid end_reason" % ln)
            if not finished and end_reason is not None:
                raise ResumeError("state.jsonl:%d unfinished with end_reason=%r"
                                  % (ln, end_reason))
            if end_reason == "final" and not ts.get("finished"):
                raise ResumeError("state.jsonl:%d end_reason differs from traj_state" % ln)
            if done == turns and not finished:
                raise ResumeError("state.jsonl:%d at turn cap but not finished" % ln)
            if end_reason == "max_turns" and done != turns:
                raise ResumeError("state.jsonl:%d max_turns ended before turn cap" % ln)
            agentic_lp = rec.get("long_plan")
            if agentic_lp is not None:
                if not isinstance(agentic_lp, list):
                    raise ResumeError("state.jsonl:%d agentic long_plan must be a list" % ln)
                for x in agentic_lp:
                    if x is not None and not isinstance(x, bool):
                        raise ResumeError("state.jsonl:%d long_plan item must be bool/null" % ln)
            try:
                FakeWorkspaceState().restore(rec.get("workspace"))
            except Exception as exc:
                raise ResumeError("state.jsonl:%d invalid workspace snapshot (%s)" % (ln, exc))
        else:
            if rec_tm not in (None, "fixed"):
                raise ResumeError("state.jsonl:%d is %r state but current mode is fixed"
                                  % (ln, rec_tm))
            if "workspace" not in rec:
                raise ResumeError("state.jsonl:%d fixed state missing workspace snapshot" % ln)
            try:
                FakeWorkspaceState().restore(rec.get("workspace"))
            except Exception as exc:
                raise ResumeError("state.jsonl:%d invalid workspace snapshot (%s)" % (ln, exc))
        if done < 0 or done > turns or ctx < 0:
            raise ResumeError("state.jsonl:%d step_done/ctx out of range" % ln)
        t_last = rec.get("t_last")
        try:
            t_last = _finite_num("t_last", t_last)
        except ValueError as exc:
            raise ResumeError("state.jsonl:%d %s" % (ln, exc))
        if t_last < 0:
            raise ResumeError("state.jsonl:%d t_last < 0" % ln)
        try:
            _rng_from_json(rec.get("rng_state"))
            _rng_from_json(rec.get("pause_rng_state"))
        except Exception as exc:
            raise ResumeError("state.jsonl:%d invalid rng_state (%s)" % (ln, exc))
        hist = rec.get("hist")
        if not isinstance(hist, dict):
            raise ResumeError("state.jsonl:%d hist must be an object" % ln)
        for nm, vals in hist.items():
            if not isinstance(nm, str) or not isinstance(vals, list):
                raise ResumeError("state.jsonl:%d invalid hist entry %r" % (ln, nm))
            for x in vals:
                try:
                    if _finite_num("hist", x) < 0:
                        raise ValueError("negative")
                except ValueError as exc:
                    raise ResumeError("state.jsonl:%d invalid hist value (%s)" % (ln, exc))
        lp = rec.get("long_plan")
        if lp is not None and trajectory_model != "agentic":
            if not isinstance(lp, list) or len(lp) != turns - done:
                raise ResumeError("state.jsonl:%d long_plan must have %d items (has %r)"
                                  % (ln, turns - done, None if not isinstance(lp, list) else len(lp)))
            for x in lp:
                if x is not None and not isinstance(x, bool):
                    raise ResumeError("state.jsonl:%d long_plan item must be bool/null" % ln)
        prev = latest.get(pid)
        if prev is not None and done < int(prev.get("step_done", 0)):
            raise ResumeError("state.jsonl:%d step_done moved backwards for %s" % (ln, pid))
        latest[pid] = rec
        kept_raw.append(raw)
    return latest, kept_raw


def _validate_and_clean_events(path, done_map, expected_turns):
    """Strict event prefix check; returns (kept_lines, kept_run, complete_terminal).

    Only lines committed by state.jsonl are kept.  Any malformed line, unknown
    pid/kind, or missing committed step event raises ResumeError (archive is left
    untouched so the caller can inspect it).
    """
    if not os.path.exists(path):
        if any(v > 0 for v in done_map.values()):
            raise ResumeError("events.jsonl is missing but state.jsonl has progress")
        return [], False, False
    try:
        with open(path, encoding="utf-8") as f:
            raw_lines = f.readlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ResumeError("cannot read events.jsonl: %s" % exc)
    kept = []
    run_seen = False
    run_line = None
    agentic = False
    agentic_state = {}
    summary_line = None
    phase = {pid: {"step": 0, "pos": 0} for pid in done_map}
    program_end_seen = set()
    summary_seen = False
    dropped_uncommitted = 0
    _last_nonblank = max((i for i, x in enumerate(raw_lines) if x.strip()), default=-1)
    for ln, raw in enumerate(raw_lines, 1):
        if not raw.strip():
            continue
        is_last = (ln - 1) == _last_nonblank
        if not raw.endswith("\n"):
            if is_last:
                break
            raise ResumeError("events.jsonl:%d is a truncated line (no newline)" % ln)
        try:
            e = json.loads(raw)
        except Exception as exc:
            if is_last:
                break
            raise ResumeError("events.jsonl:%d is not valid JSON (%s)" % (ln, exc))
        if not isinstance(e, dict):
            if is_last:
                break
            raise ResumeError("events.jsonl:%d is not an object" % ln)
        if e.get("schema") != SCHEMA_VERSION:
            raise ResumeError("events.jsonl:%d unsupported schema %r" % (ln, e.get("schema")))
        kind = e.get("kind")
        if kind == "run":
            if run_seen:
                raise ResumeError("events.jsonl:%d duplicate run event" % ln)
            if e.get("clock") != CLOCK:
                raise ResumeError("events.jsonl:%d run clock %r != %r"
                                  % (ln, e.get("clock"), CLOCK))
            agentic = e.get("trajectory_model") == "agentic"
            run_seen = True
            run_line = raw.rstrip("\n")
            continue
        if not run_seen:
            raise ResumeError("events.jsonl:%d event appears before run" % ln)
        if kind in ("summary", "program_end"):
            if agentic:
                if kind == "summary":
                    summary_line = raw.rstrip("\n")
                    summary_seen = True
                    continue
                pid = e.get("pid")
                if pid not in done_map:
                    raise ResumeError("events.jsonl:%d program_end unknown pid %r" % (ln, pid))
                ast = agentic_state.get(pid)
                done = int(done_map[pid])
                terminal = (done == int(expected_turns[pid])
                            or bool(ast and ast.get("final_seen")))
                if not terminal or ast is None or ast.get("step") != done - 1 \
                        or ast.get("phase") not in (3, 5, 6) or ast.get("open"):
                    raise ResumeError("events.jsonl:%d program_end before committed completion" % ln)
                program_end_seen.add(pid)
                kept.append(raw.rstrip("\n"))
                continue
            if kind == "summary":
                summary_seen = True
            else:
                program_end_seen.add(e.get("pid"))
            continue
        if kind == "pause":
            pid = e.get("pid")
            if pid not in done_map:
                raise ResumeError("events.jsonl:%d pause unknown pid %r" % (ln, pid))
            if e.get("applied") not in (False, None) or e.get("mode") not in (None, "record-only"):
                raise ResumeError("events.jsonl:%d pause is not record-only" % ln)
            step = e.get("step")
            if step is not None:
                try:
                    step = _finite_int("pause.step", step)
                except ValueError as exc:
                    raise ResumeError("events.jsonl:%d %s" % (ln, exc))
                if step >= done_map[pid]:
                    dropped_uncommitted += 1
                    continue
            kept.append(raw.rstrip("\n"))
            continue
        pid = e.get("pid")
        if pid not in done_map:
            raise ResumeError("events.jsonl:%d unknown pid %r" % (ln, pid))
        if kind not in _STEP_SEQ and not (agentic and kind == "final"):
            raise ResumeError("events.jsonl:%d unknown kind %r" % (ln, kind))
        try:
            step = _finite_int("step", e.get("step"))
        except ValueError as exc:
            raise ResumeError("events.jsonl:%d %s" % (ln, exc))
        done = int(done_map[pid])
        if step >= done:
            dropped_uncommitted += 1
            continue
        if agentic:
            ast = agentic_state.setdefault(pid, {
                "step": -1, "phase": 0, "open": set(), "used": set(),
                "final_seen": False})
            if kind == "req_start":
                if ast["phase"] not in (0, 3, 5):
                    raise ResumeError("events.jsonl:%d req_start mid-turn pid %s"
                                      % (ln, pid))
                if step != ast["step"] + 1:
                    raise ResumeError("events.jsonl:%d req_start step %d not next after %d"
                                      % (ln, step, ast["step"]))
                ast["step"] = step
                ast["phase"] = 1
                ast["open"] = set()
                ast["used"] = set()
            elif kind == "first_token":
                if ast["step"] != step or ast["phase"] != 1:
                    raise ResumeError("events.jsonl:%d first_token out of order pid %s"
                                      % (ln, pid))
                ast["phase"] = 2
            elif kind == "req_end":
                if ast["step"] != step or ast["phase"] != 2:
                    raise ResumeError("events.jsonl:%d req_end out of order pid %s"
                                      % (ln, pid))
                ast["phase"] = 3
            elif kind == "tool_start":
                if ast["step"] != step or ast["phase"] not in (3, 4, 5):
                    raise ResumeError("events.jsonl:%d tool_start out of order pid %s"
                                      % (ln, pid))
                idx = _finite_int("tool_index", e.get("tool_index"))
                if idx < 0 or idx in ast["open"] or idx in ast["used"]:
                    raise ResumeError("events.jsonl:%d invalid tool_index %r" % (ln, idx))
                ast["used"].add(idx)
                ast["open"].add(idx)
                ast["phase"] = 4
            elif kind == "tool_end":
                if ast["step"] != step or ast["phase"] not in (4, 5):
                    raise ResumeError("events.jsonl:%d tool_end out of order pid %s"
                                      % (ln, pid))
                idx = _finite_int("tool_index", e.get("tool_index"))
                if idx not in ast["open"]:
                    raise ResumeError("events.jsonl:%d tool_end without open tool" % ln)
                ast["open"].remove(idx)
                ast["phase"] = 5
            elif kind == "final":
                if ast["step"] != step or ast["phase"] != 3 or ast["open"]:
                    raise ResumeError("events.jsonl:%d final out of order pid %s"
                                      % (ln, pid))
                ast["final_seen"] = True
                ast["phase"] = 6
            kept.append(raw.rstrip("\n"))
            continue
        ps = phase[pid]
        if step != ps["step"] or ps["pos"] >= len(_STEP_SEQ) or kind != _STEP_SEQ[ps["pos"]]:
            raise ResumeError("events.jsonl:%d unexpected %s for pid %s step %s "
                              "(expected step %d phase %d)"
                              % (ln, kind, pid, step, ps["step"], ps["pos"]))
        ps["pos"] += 1
        if ps["pos"] == len(_STEP_SEQ):
            ps["step"] += 1
            ps["pos"] = 0
        kept.append(raw.rstrip("\n"))
    if agentic:
        for pid, done in done_map.items():
            done = int(done)
            ast = agentic_state.get(pid)
            if done == 0:
                if ast is not None and ast["step"] >= 0:
                    raise ResumeError("events.jsonl has committed events for pid %s but state says 0" % pid)
                continue
            if ast is None or ast["step"] != done - 1:
                raise ResumeError("events.jsonl lacks committed events for pid %s "
                                  "(expected %d turns, has %d)"
                                  % (pid, done, 0 if ast is None else ast["step"] + 1))
            if ast["phase"] not in (3, 5, 6) or ast["open"]:
                raise ResumeError("events.jsonl lacks complete committed turn for pid %s" % pid)
        terminal = {}
        for pid in done_map:
            ast = agentic_state.get(pid)
            terminal[pid] = (int(done_map[pid]) == int(expected_turns[pid])
                             or bool(ast and ast.get("final_seen")))
        all_terminal = all(terminal.values())
        if summary_line is not None:
            if all_terminal:
                kept.append(summary_line)
            else:
                summary_seen = False
                dropped_uncommitted += 1
    else:
        for pid, done in done_map.items():
            ps = phase[pid]
            if ps["step"] != int(done) or ps["pos"] != 0:
                raise ResumeError("events.jsonl lacks committed events for pid %s "
                                  "(expected %d steps, has %d complete steps)" % (pid, done, ps["step"]))
            if ps["step"] == ps["pos"] == 0 and int(done) == 0:
                pass
    if run_seen:
        kept.insert(0, run_line)
    if agentic:
        complete_terminal = (all(terminal.values())
                             and program_end_seen == set(done_map)
                             and summary_seen and summary_line is not None)
    else:
        complete_terminal = (all(int(done_map[p]) == int(expected_turns[p]) for p in done_map)
                             and program_end_seen == set(done_map) and summary_seen
                             and dropped_uncommitted == 0)
    return kept, run_seen, complete_terminal


def _rng_to_json(rnd):
    s = rnd.getstate()
    return {"version": int(s[0]), "state": [int(x) for x in s[1]], "gauss": s[2]}


def _rng_from_json(st):
    rnd = random.Random()
    rnd.setstate((int(st["version"]), tuple(int(x) for x in st["state"]), st.get("gauss")))
    return rnd


def _flag_given(argv, flag):
    return any(tok == flag or tok.startswith(flag + "=") for tok in argv)


def _extract_profiles(raw):
    """Accept a profile list, a load spec with program_profiles, or one profile."""
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        return raw
    for k in ("program_profiles", "profiles"):
        if isinstance(raw.get(k), list):
            return raw[k]
    if isinstance(raw.get("programs"), list):
        return raw["programs"]
    if any(k in raw for k in ("name", "turns", "tool_time_model", "time_scale",
                              "tool_time", "l0", "growth", "inf_s")):
        return [raw]
    return []


def pick_tool(rnd):
    tot = sum(w for _, w in TOOL_MIX)
    x = rnd.uniform(0, tot)
    for name, w in TOOL_MIX:
        x -= w
        if x <= 0:
            return name
    return TOOL_MIX[-1][0]


def mk_args(name, rnd):
    if name == "view_file":
        return {"path": "src/mod_%d.py" % rnd.randint(1, 40), "start": 1, "end": rnd.choice([80, 200, 600])}
    if name == "grep":
        return {"pattern": rnd.choice(["retry", "timeout", "assert"]), "path": "src/"}
    if name == "edit_file":
        return {"path": "src/mod_%d.py" % rnd.randint(1, 40), "old": "x=1", "new": "x=2"}
    if name == "run_pytest":
        return {"args": rnd.choice(["-q tests/test_api.py::test_retry", "-q tests/", "-q tests/ -k e2e", "-q tests/test_core.py"])}
    if name == "run_build":
        return {"target": rnd.choice(["all", "pkg", "lib"])}
    return {"commands": [pick_tool(rnd) for _ in range(rnd.randint(1, 3))]}


def wait(sec, scale):
    if scale > 0:
        time.sleep(max(0.0, sec * scale))


def start_pause_sink(port, ev):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    """A2: control plane POSTs /pause {pid, from, to, reason}; we only record it."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            if self.path != "/pause":
                self.send_response(404); self.end_headers(); return
            pid = body.get("pid")
            t_from = body.get("from")
            t_to = body.get("to")
            if pid is None or t_from is None:
                self.send_response(400); self.end_headers(); return
            ev("pause", pid=pid, **{"from": float(t_from), "to": float(t_to) if t_to is not None else None},
               reason=body.get("reason", ""), applied=False, mode="record-only")
            self.send_response(204); self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run_agentic_program(pid, a, ev, t0, seed, delay=0.0):
    """Closed-loop synthetic agent trajectory.

    Unlike the fixed-cost legacy loop (exactly one tool per turn), this path
    uses ``trajectory`` to decide phases and 0..N tool calls per turn, feeds
    fake workspace observations back into the plan, and can finish early with
    a ``final`` event or hit ``max_turns`` without a final answer.
    """
    rnd = random.Random(_derive_seed(seed, pid, "flow"))
    pause_rnd = random.Random(_derive_seed(seed, pid, "pause"))
    if delay > 0:
        wait(delay, a.time_scale)
    ctx = int(a.l0)
    _t_base = 0.0
    st_path = os.path.join(a.out_dir, "state.jsonl")
    saved = (getattr(a, "_resume_state", {}) or {}).get(pid) if a.resume else None
    workspace = FakeWorkspaceState(task_id="unit")
    max_turns = int(a.turns)
    long_plan = None
    if saved is not None:
        done = int(saved.get("step_done", 0))
        ctx = int(saved.get("ctx", ctx))
        _t_base = float(saved.get("t_last", 0.0))
        try:
            rnd = _rng_from_json(saved["rng_state"])
            pause_rnd = _rng_from_json(saved["pause_rng_state"])
        except Exception as exc:
            raise ResumeError("%s: invalid rng_state (%s)" % (pid, exc))
        traj_state = saved.get("traj_state")
        if not isinstance(traj_state, dict):
            raise ResumeError("%s: agentic state has no traj_state" % pid)
        try:
            trajectory.validate_state(traj_state, max_turns)
        except Exception as exc:
            raise ResumeError("%s: invalid traj_state (%s)" % (pid, exc))
        if int(traj_state.get("turn", 0)) != done:
            raise ResumeError("%s: traj_state.turn != step_done" % pid)
        try:
            workspace.restore(saved.get("workspace"))
        except Exception as exc:
            raise ResumeError("%s: invalid workspace snapshot (%s)" % (pid, exc))
        saved_lp = saved.get("long_plan")
        long_plan = list(saved_lp) if isinstance(saved_lp, list) else None
    else:
        done = 0
        traj_state = trajectory.initial_state(
            rnd, max_turns, min_turns=int(getattr(a, "min_turns", 0)),
            length_mode=getattr(a, "length_model", "mixed"))
        max_tools = int(getattr(a, "max_tools_per_turn", 3))
        long_plan = _tool_time.plan_long(
            rnd, max_turns * max(1, max_tools), act=getattr(a, "_act", None))

    def _now():
        return time.monotonic() - t0 + _t_base

    def _save_state():
        payload = {
            "schema": STATE_SCHEMA, "turns": max_turns,
            "config_fp": getattr(a, "_config_fp", None), "pid": pid,
            "step_done": int(traj_state.get("turn", 0)), "ctx": ctx,
            "rng_state": _rng_to_json(rnd),
            "pause_rng_state": _rng_to_json(pause_rnd),
            "hist": {}, "long_plan": long_plan, "t_last": round(_now(), 3),
            "trajectory_model": "agentic",
            "finished": bool(traj_state.get("finished", False)),
            "end_reason": traj_state.get("end_reason"),
            "traj_state": traj_state,
            "workspace": workspace.snapshot(),
        }
        with LOCK, open(st_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    if saved is not None and traj_state.get("finished"):
        # Terminal state from an earlier run: main() repairs a missing
        # program_end from state and must not emit a duplicate here.
        return

    if saved is None and max_turns == 0:
        traj_state["finished"] = True
        traj_state["end_reason"] = "max_turns"
        ev("program_end", pid=pid, t=round(_now(), 3), ctx=ctx,
           profile=getattr(a, "_profile_name", "base"),
           end_reason="max_turns", executed_turns=0, trajectory_model="agentic")
        return

    while int(traj_state.get("turn", 0)) < max_turns:
        turn_idx = int(traj_state.get("turn", 0))
        plan = trajectory.plan_turn(
            rnd, traj_state, workspace=workspace,
            max_tools_per_turn=int(getattr(a, "max_tools_per_turn", 3)))
        if plan.get("final") or plan.get("done"):
            if a.growth_sigma and a.growth_sigma > 0:
                ctx += max(0, int(round(a.growth * math.exp(rnd.gauss(0.0, a.growth_sigma)))))
            else:
                ctx += int(a.growth)
            inf = (a.inf_s + a.inf_ctx_us * 1e-6 * ctx) * rnd.uniform(0.85, 1.15)
            t_req = _now()
            ev("req_start", pid=pid, step=turn_idx, t=round(t_req, 3), ctx=ctx,
               nblk=-(-ctx // 128), inf_s=round(inf, 3),
               profile=getattr(a, "_profile_name", "base"), phase="final")
            wait(inf * 0.9, a.time_scale)
            ev("first_token", pid=pid, step=turn_idx, t=round(_now(), 3),
               after_s=round(inf * 0.9 * a.time_scale, 3),
               first_token_source="synthetic", synthetic=True)
            wait(inf * 0.1, a.time_scale)
            ev("req_end", pid=pid, step=turn_idx, t=round(_now(), 3),
               wall_s=round(inf * a.time_scale, 3))
            traj_state["turn"] = turn_idx + 1
            traj_state["phase"] = "final"
            traj_state["finished"] = True
            traj_state["end_reason"] = "final"
            ev("final", pid=pid, step=turn_idx, t=round(_now(), 3),
               target_turns=int(traj_state.get("target_turns", 0)),
               executed_turns=turn_idx + 1,
               verified=bool(traj_state.get("verified", False)),
               tool_calls_total=int(traj_state.get("tool_calls_total", 0)),
               phase="final")
            _save_state()
            break
        calls = plan.get("calls") or []
        phase = str(plan.get("phase", "explore"))
        # one reasoning/request turn before the (0..N) tool calls
        if a.growth_sigma and a.growth_sigma > 0:
            ctx += max(0, int(round(a.growth * math.exp(rnd.gauss(0.0, a.growth_sigma)))))
        else:
            ctx += int(a.growth)
        inf = (a.inf_s + a.inf_ctx_us * 1e-6 * ctx) * rnd.uniform(0.85, 1.15)
        ev("req_start", pid=pid, step=turn_idx, t=round(_now(), 3), ctx=ctx,
           nblk=-(-ctx // 128), inf_s=round(inf, 3),
           profile=getattr(a, "_profile_name", "base"), phase=phase)
        wait(inf * 0.9, a.time_scale)
        ev("first_token", pid=pid, step=turn_idx, t=round(_now(), 3),
           after_s=round(inf * 0.9 * a.time_scale, 3),
           first_token_source="synthetic", synthetic=True)
        wait(inf * 0.1, a.time_scale)
        ev("req_end", pid=pid, step=turn_idx, t=round(_now(), 3),
           wall_s=round(inf * a.time_scale, 3))
        results = []
        for ci, call in enumerate(calls):
            name = call.get("tool", "grep")
            argsobj = call.get("args") or {}
            clean_args, aerr = validate_args(name, argsobj)
            if aerr is not None or clean_args is None:
                name, argsobj = "grep", {"pattern": "fallback", "path": "src/"}
            else:
                argsobj = clean_args
            force_long = None
            if long_plan is not None:
                force_long = long_plan.pop(0) if long_plan else None
            dm = sample_dur(name, argsobj, rnd, force_long=force_long,
                            act=getattr(a, "_act", None))
            if getattr(a, "dur_jitter", 0.0) > 0:
                dm *= math.exp(rnd.gauss(0.0, a.dur_jitter))
            dm = min(dm, a.max_tool_s) if a.max_tool_s > 0 else dm
            ts = _now()
            ev("tool_start", pid=pid, step=turn_idx, tool_index=ci, t=round(ts, 3),
               tool=name, args=argsobj, phase=phase,
               profile=getattr(a, "_profile_name", "base"))
            if a.pause_model not in (None, "", "none") and pause_rnd.random() < a.pause_prob:
                pd = _pauses.sample(
                    pause_rnd, a.pause_model, lo=a.pause_lo, hi=a.pause_hi,
                    median=a.pause_median, sigma=a.pause_sigma, cap=a.pause_cap,
                    empirical=getattr(a, "pause_samples", None))
                if pd:
                    ev("pause", pid=pid, step=turn_idx,
                       **{"from": round(ts, 3),
                          "to": round(ts + pd * a.time_scale, 3)},
                       reason="pause-model:%s" % a.pause_model,
                       applied=False, mode="record-only")
            wait(dm, a.time_scale)
            te = _now()
            pf = (a.p_fail if a.p_fail is not None
                  else min(1.0, max(0.0, P_FAIL[name] * a.fail_scale)))
            res = fake_detailed(name, argsobj, rnd=rnd, p_fail=pf,
                                state=workspace, duration_s=dm, outcome=None)
            out_text = str(res.get("output") or "")
            failed = bool(res.get("failed", False))
            out_len = len(out_text.encode("utf-8"))
            task_result = res.get("task_result")
            if task_result is None:
                task_result = "failed" if failed else "ok"
            ev("tool_end", pid=pid, step=turn_idx, tool_index=ci, t=round(te, 3),
               tool=name, pred_s=None, pred_lo=None, pred_hi=None,
               dur_model_s=round(dm, 3), wall_s=round(te - ts, 3),
               eta_true=eta_class(dm), out_len=out_len, ok=(not failed),
               returncode=int(res.get("returncode", 0 if not failed else 1)),
               failure_kind=res.get("failure_kind"),
               injection_failed=bool(res.get("injection_failed", False)),
               task_result=task_result,
               profile=getattr(a, "_profile_name", "base"), phase=phase)
            ctx += max(64, out_len // 4)
            _record_dur(name, dm)
            results.append({
                "ok": not failed, "failed": failed,
                "task_result": task_result,
                "failure_kind": res.get("failure_kind"),
            })
        trajectory.observe_turn(traj_state, calls, results, workspace=workspace)
        if int(traj_state.get("turn", 0)) >= max_turns and not traj_state.get("finished"):
            traj_state["finished"] = True
            traj_state["end_reason"] = "max_turns"
        _save_state()
    if not traj_state.get("finished"):
        traj_state["finished"] = True
        traj_state["end_reason"] = "max_turns"
        _save_state()
    ev("program_end", pid=pid, t=round(_now(), 3), ctx=ctx,
       profile=getattr(a, "_profile_name", "base"),
       end_reason=traj_state.get("end_reason"),
       executed_turns=int(traj_state.get("turn", 0)),
       target_turns=int(traj_state.get("target_turns", 0)),
       verified=bool(traj_state.get("verified", False)),
       tool_calls_total=int(traj_state.get("tool_calls_total", 0)),
       trajectory_model="agentic")


def run_program(pid, a, ev, t0, seed, delay=0.0):
    if getattr(a, "trajectory_model", "fixed") == "agentic":
        return _run_agentic_program(pid, a, ev, t0, seed, delay=delay)
    rnd = random.Random(_derive_seed(seed, pid, "flow"))
    pause_rnd = random.Random(_derive_seed(seed, pid, "pause"))
    if delay > 0:
        wait(delay, a.time_scale)  # arrival-process offset (Mooncake-style)
    ctx = a.l0
    done = 0
    saved = None
    _t_base = 0.0
    workspace = FakeWorkspaceState(task_id="unit")
    st_path = os.path.join(a.out_dir, "state.jsonl")
    if a.resume:
        saved = (getattr(a, "_resume_state", {}) or {}).get(pid)
    if saved is not None:
        done = int(saved["step_done"])
        ctx = int(saved["ctx"])
        _t_base = float(saved["t_last"])
        try:
            rnd = _rng_from_json(saved["rng_state"])
            pause_rnd = _rng_from_json(saved["pause_rng_state"])
        except Exception as exc:
            raise ResumeError("%s: invalid rng_state (%s)" % (pid, exc))
        for nm, durs in (saved.get("hist") or {}).items():
            _HIST[(pid, nm)] = [float(x) for x in durs]
        try:
            workspace.restore(saved.get("workspace"))
        except Exception as exc:
            raise ResumeError("%s: invalid workspace snapshot (%s)" % (pid, exc))
    def _now():
        return time.monotonic() - t0 + _t_base
    if done >= a.turns:
        if saved is None:
            ev("program_end", pid=pid, t=round(_now(), 3), ctx=ctx,
               profile=getattr(a, "_profile_name", "base"))
        return
    if saved is not None:
        _saved_lp = saved.get("long_plan")
        _long_plan = list(_saved_lp) if isinstance(_saved_lp, list) else None
    else:
        _long_plan = _tool_time.plan_long(rnd, a.turns - done, act=getattr(a, "_act", None))
    for step in range(done, a.turns):
        if a.growth_sigma and a.growth_sigma > 0:
            ctx += max(0, int(round(a.growth * math.exp(rnd.gauss(0.0, a.growth_sigma)))))
        else:
            ctx += a.growth
        inf = (a.inf_s + a.inf_ctx_us * 1e-6 * ctx) * rnd.uniform(0.85, 1.15)
        t_req = _now()
        ev("req_start", pid=pid, step=step, t=round(t_req, 3), ctx=ctx, nblk=-(-ctx // 128),
           inf_s=round(inf, 3), profile=getattr(a, "_profile_name", "base"))
        wait(inf * 0.9, a.time_scale)
        ev("first_token", pid=pid, step=step, t=round(_now(), 3),
           after_s=round(inf * 0.9 * a.time_scale, 3),
           first_token_source="synthetic", synthetic=True)
        wait(inf * 0.1, a.time_scale)
        ev("req_end", pid=pid, step=step, t=round(_now(), 3), wall_s=round(inf * a.time_scale, 3))
        name = pick_tool(rnd)
        argsobj = mk_args(name, rnd)
        clean_args, aerr = validate_args(name, argsobj)
        if aerr is not None or clean_args is None:
            name, argsobj = "grep", {"pattern": "fallback", "path": "src/"}
        else:
            argsobj = clean_args
        _fl = _long_plan[step - done] if _long_plan is not None else None
        dm = sample_dur(name, argsobj, rnd, force_long=_fl, act=getattr(a, "_act", None))
        if getattr(a, 'dur_jitter', 0.0) > 0:
            dm *= math.exp(rnd.gauss(0.0, a.dur_jitter))
        dm = min(dm, a.max_tool_s) if a.max_tool_s > 0 else dm
        ts = _now()
        ev("tool_start", pid=pid, step=step, t=round(ts, 3), tool=name, args=argsobj)
        if a.pause_model not in (None, "", "none") and pause_rnd.random() < a.pause_prob:
            pd = _pauses.sample(pause_rnd, a.pause_model, lo=a.pause_lo, hi=a.pause_hi,
                                median=a.pause_median, sigma=a.pause_sigma, cap=a.pause_cap,
                                empirical=getattr(a, "pause_samples", None))
            if pd:
                ev("pause", pid=pid, step=step,
                   **{"from": round(ts, 3),
                      "to": round(ts + pd * a.time_scale, 3)},
                   reason="pause-model:%s" % a.pause_model,
                   applied=False, mode="record-only")
        wait(dm, a.time_scale)
        te = _now()
        pf = a.p_fail if a.p_fail is not None else min(1.0, max(0.0, P_FAIL[name] * a.fail_scale))
        res = fake_detailed(name, argsobj, rnd=rnd, p_fail=pf, state=workspace,
                            duration_s=dm)
        out_text = str(res.get("output") or "")
        out_len = len(out_text.encode("utf-8"))
        failed = bool(res.get("failed"))
        _h = _HIST.setdefault((pid, name), [])
        _pd = pred_online.predict(_PM, name, argsobj, ctx, step,
                                  sorted(_h)[len(_h) // 2] if _h else 0.0, len(_h)) or {}
        _h.append(dm)
        ev("tool_end", pid=pid, step=step, t=round(te, 3), tool=name,
           pred_s=_pd.get("pred_s"), pred_lo=_pd.get("pred_lo"), pred_hi=_pd.get("pred_hi"),
           dur_model_s=round(dm, 3), wall_s=round(te - ts, 3),
           eta_true=eta_class(dm), out_len=out_len, ok=(not failed),
           failure_kind=res.get("failure_kind"), returncode=res.get("returncode"),
           task_result=res.get("task_result"),
           profile=getattr(a, "_profile_name", "base"))
        ctx += max(64, out_len // 4)
        _record_dur(name, dm)
        rem_plan = _long_plan[step - done + 1:] if _long_plan is not None else None
        hist_ship = {n: _HIST.get((pid, n), []) for (p, n) in list(_HIST.keys()) if p == pid}
        with LOCK, open(st_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"schema": STATE_SCHEMA, "turns": a.turns,
                                 "config_fp": getattr(a, "_config_fp", None),
                                 "trajectory_model": "fixed",
                                 "pid": pid, "step_done": step + 1, "ctx": ctx,
                                 "rng_state": _rng_to_json(rnd),
                                 "pause_rng_state": _rng_to_json(pause_rnd), "hist": hist_ship,
                                 "workspace": workspace.snapshot(),
                                 "long_plan": rem_plan, "t_last": round(te, 3)}) + "\n")
    ev("program_end", pid=pid, t=round(_now(), 3), ctx=ctx,
       profile=getattr(a, "_profile_name", "base"))


def main():
    argv = sys.argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=3)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--trajectory-model", default="fixed", choices=["fixed", "agentic"],
                    help="fixed=legacy one-tool-per-turn loop; agentic=stateful "
                         "reasoning/tool trajectory with variable turns and final events")
    ap.add_argument("--min-turns", type=int, default=0,
                    help="minimum target turns for agentic trajectories (default 0)")
    ap.add_argument("--length-model", default="mixed",
                    choices=list(trajectory.LENGTH_MODES),
                    help="agentic target-length distribution: short/medium/long/mixed")
    ap.add_argument("--max-tools-per-turn", type=int, default=3,
                    help="maximum tool calls per agentic turn (1..8)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dur-jitter", type=float, default=0.0,
                    help="lognormal sigma on tool duration (0 = deterministic)")
    ap.add_argument("--l0", type=int, default=8000)
    ap.add_argument("--growth", type=int, default=1500)
    ap.add_argument("--growth-sigma", type=float, default=0.0,
                    help="if >0, per-turn context growth ~ lognormal(growth, sigma)")
    ap.add_argument("--inf-s", type=float, default=6.0)
    ap.add_argument("--inf-ctx-us", type=float, default=0.0,
                    help="extra inference seconds per context token (microseconds/token)")
    ap.add_argument("--time-scale", type=float, default=0.02)
    ap.add_argument("--max-tool-s", type=float, default=0.0)
    ap.add_argument("--p-fail", type=float, default=None,
                    help="uniform tool failure probability; default None = per-family P_FAIL * fail_scale")
    ap.add_argument("--fail-scale", type=float, default=1.0,
                    help="multiplier on the built-in per-family failure probabilities")
    ap.add_argument("--out-dir", default="logs")
    ap.add_argument("--pause-port", type=int, default=0, help="A2: POST /pause sink port")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--load", default="", help="path to loads/*.json")
    ap.add_argument("--arrival-model", default="sync", choices=["sync", "poisson", "bursty"],
                    help="program start process (default sync = all at 0)")
    ap.add_argument("--arrival-rate", type=float, default=2.0, help="program starts per minute")
    ap.add_argument("--arrival-shape", type=float, default=2.0,
                    help="gamma shape for the bursty arrival model")
    ap.add_argument("--pause-model", default="none", choices=["none", "uniform", "lognormal", "empirical"],
                    help="scenario pause windows (control-plane stub; harness only records them)")
    ap.add_argument("--pause-prob", type=float, default=0.0, help="probability of a pause window per tool_start")
    ap.add_argument("--pause-median", type=float, default=4.0, help="lognormal median pause seconds")
    ap.add_argument("--pause-lo", type=float, default=1.0, help="uniform pause lower bound (s)")
    ap.add_argument("--pause-hi", type=float, default=10.0, help="uniform pause upper bound (s)")
    ap.add_argument("--pause-sigma", type=float, default=0.9, help="lognormal pause sigma")
    ap.add_argument("--pause-cap", type=float, default=120.0, help="pause cap (s)")
    ap.add_argument("--pause-samples", default="",
                    help="JSON file with explicit empirical pause samples (for --pause-model empirical)")
    ap.add_argument("--tool-time-model", default="formula",
                    choices=["formula", "short", "heavy", "mixed", "j1v3"],
                    help="tool duration model: formula=legacy cost model; short=mini-swe-like; "
                         "heavy=short base + long mix; mixed=empirical per-family quantiles (J1 sum_*)")
    ap.add_argument("--tool-time-scale", type=float, default=1.0,
                    help="multiply every sampled tool duration by this factor")
    ap.add_argument("--long-tool-prob", type=float, default=None,
                    help="probability of replacing a draw with a long duration (heavy default 0.55)")
    ap.add_argument("--long-tool-threshold", type=float, default=None,
                    help="minimum seconds of a long draw (default 30)")
    ap.add_argument("--long-tool-median", type=float, default=None,
                    help="median seconds of a long draw (default 45)")
    ap.add_argument("--long-tool-sigma", type=float, default=None,
                    help="lognormal sigma of a long draw (default 0.55)")
    ap.add_argument("--tool-time-config", default="",
                    help="path to a JSON preset file (default program_profiling/tool_time.json)")
    ap.add_argument("--program-profiles", default="",
                    help="JSON file with a list of per-program overrides (e.g. different "
                         "tool_time models / inference seconds per program); profiles are "
                         "assigned to programs round-robin")
    a = ap.parse_args()
    def _bad(msg):
        raise SystemExit("[multi] " + msg)
    os.environ["SIM_P_FAIL"] = str(a.p_fail if a.p_fail is not None else 0.0)
    global TOOL_MIX
    _KEY_FLAGS = {
        "programs": "--programs", "turns": "--turns", "seed": "--seed",
        "dur_jitter": "--dur-jitter", "l0": "--l0", "growth": "--growth",
        "growth_sigma": "--growth-sigma", "inf_s": "--inf-s",
        "inf_ctx_us": "--inf-ctx-us", "time_scale": "--time-scale",
        "max_tool_s": "--max-tool-s", "p_fail": "--p-fail",
        "fail_scale": "--fail-scale", "out_dir": "--out-dir",
        "pause_port": "--pause-port", "arrival_model": "--arrival-model",
        "arrival_rate": "--arrival-rate", "arrival_shape": "--arrival-shape",
        "pause_model": "--pause-model", "pause_prob": "--pause-prob",
        "pause_median": "--pause-median", "pause_lo": "--pause-lo",
        "pause_hi": "--pause-hi", "pause_sigma": "--pause-sigma",
        "pause_cap": "--pause-cap",
        "trajectory_model": "--trajectory-model", "min_turns": "--min-turns",
        "length_model": "--length-model", "max_tools_per_turn": "--max-tools-per-turn",
    }
    _KNOWN_SPEC = set(_KEY_FLAGS) | {
        "name", "desc", "workload", "scenario", "tool_mix", "shared_prefix",
        "tool_time", "tool_time_model", "tool_time_scale", "long_tool_prob",
        "long_tool_threshold", "long_tool_median", "long_tool_sigma",
        "tool_time_config", "program_profiles",
        "pause_samples", "pause_empirical",
        "trajectory_model", "min_turns", "length_model", "max_tools_per_turn",
    }
    load_profiles = None
    load_pause_samples = None
    if a.load:
        try:
            with open(a.load, encoding="utf-8") as lf:
                spec = _workload.normalize(json.load(lf))
        except Exception as e:
            _bad("cannot read --load %r: %s" % (a.load, e))
        if not isinstance(spec, dict):
            _bad("--load %r must contain a JSON object" % a.load)
        load_profiles = spec.get("program_profiles")
        load_pause_samples = spec.get("pause_samples", spec.get("pause_empirical"))
        unknown = sorted(k for k in spec if k not in _KNOWN_SPEC)
        if unknown:
            print("[program-profiling] warning: unknown load keys ignored: %s" % ", ".join(unknown), file=sys.stderr)
        for k, flag in _KEY_FLAGS.items():
            if k in spec and not _flag_given(argv, flag):
                setattr(a, k, spec[k])
        if spec.get("tool_mix"):
            TOOL_MIX = [(n, w) for n, w in spec["tool_mix"]]
        _tool_spec = dict(spec.get("tool_time") or {})
        for k in ("tool_time_model", "tool_time_scale", "long_tool_prob", "long_tool_threshold",
                  "long_tool_median", "long_tool_sigma", "tool_time_config"):
            if k in spec:
                _tool_spec[k] = spec[k]
        for dest, key, flag in (
                ("tool_time_model", "tool_time_model", "--tool-time-model"),
                ("tool_time_scale", "tool_time_scale", "--tool-time-scale"),
                ("long_tool_prob", "long_tool_prob", "--long-tool-prob"),
                ("long_tool_threshold", "long_tool_threshold", "--long-tool-threshold"),
                ("long_tool_median", "long_tool_median", "--long-tool-median"),
                ("long_tool_sigma", "long_tool_sigma", "--long-tool-sigma"),
                ("tool_time_config", "tool_time_config", "--tool-time-config")):
            if not _flag_given(argv, flag) and _tool_spec.get(key) not in (None, ""):
                setattr(a, dest, _tool_spec[key])
    # Resolve empirical pause samples (list, or path string from CLI/load).
    pause_samples = None
    if a.pause_samples:
        # CLI --pause-samples always wins if given
        try:
            with open(a.pause_samples, encoding="utf-8") as pf:
                pause_samples = json.load(pf)
        except Exception as e:
            _bad("cannot read --pause-samples %r: %s" % (a.pause_samples, e))
    if pause_samples is None and load_pause_samples is not None:
        pause_samples = load_pause_samples
        if isinstance(pause_samples, str):
            try:
                with open(pause_samples, encoding="utf-8") as pf:
                    pause_samples = json.load(pf)
            except Exception as e:
                _bad("cannot read pause_samples %r: %s" % (pause_samples, e))
    if pause_samples is not None:
        if not isinstance(pause_samples, list) or not pause_samples:
            _bad("pause samples must be a non-empty JSON list of numbers")
        try:
            pause_samples = [_finite_num("pause_samples[]", x) for x in pause_samples]
        except ValueError as exc:
            _bad(str(exc))
        if any(x < 0 for x in pause_samples):
            _bad("pause samples must be non-negative")
    a.pause_samples = pause_samples

    def _range(name, val, lo=None, hi=None, allow_none=False, integer=False):
        if val is None:
            if allow_none:
                return
            _bad("%s must not be null" % name)
        try:
            if integer:
                _finite_int(name, val)
            else:
                _finite_num(name, val)
        except ValueError as exc:
            _bad(str(exc))
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            _bad("%s out of range: %r" % (name, val))
    _range("programs", a.programs, 1, integer=True)
    _range("turns", a.turns, 0, integer=True)
    _range("seed", a.seed, integer=True)
    _range("l0", a.l0, 0, integer=True)
    _range("growth", a.growth, 0, integer=True)
    _range("growth_sigma", a.growth_sigma, 0, 10)
    _range("inf_s", a.inf_s, 0)
    _range("inf_ctx_us", a.inf_ctx_us, 0)
    _range("time_scale", a.time_scale, 0)
    _range("max_tool_s", a.max_tool_s, 0)
    _range("p_fail", a.p_fail, 0, 1, allow_none=True)
    _range("fail_scale", a.fail_scale, 0)
    _range("dur_jitter", a.dur_jitter, 0)
    _range("min_turns", a.min_turns, 0, integer=True)
    _range("max_tools_per_turn", a.max_tools_per_turn, 1, 8, integer=True)
    if a.trajectory_model not in ("fixed", "agentic"):
        _bad("unknown trajectory_model: %r" % a.trajectory_model)
    if a.length_model not in trajectory.LENGTH_MODES:
        _bad("unknown length_model: %r" % a.length_model)
    _range("arrival_rate", a.arrival_rate, 1e-9)
    _range("arrival_shape", a.arrival_shape, 0)
    _range("pause_prob", a.pause_prob, 0, 1)
    _range("pause_median", a.pause_median, 0)
    _range("pause_lo", a.pause_lo, 0)
    _range("pause_hi", a.pause_hi, a.pause_lo)
    _range("pause_sigma", a.pause_sigma, 0)
    _range("pause_cap", a.pause_cap, 0)
    _range("tool_time_scale", a.tool_time_scale, 0)
    _range("long_tool_prob", a.long_tool_prob, 0, 1, allow_none=True)
    _range("long_tool_threshold", a.long_tool_threshold, 1e-6, allow_none=True)
    _range("long_tool_median", a.long_tool_median, 1e-6, allow_none=True)
    _range("long_tool_sigma", a.long_tool_sigma, 0, allow_none=True)
    if a.arrival_model not in ("sync", "poisson", "bursty"):
        _bad("unknown arrival_model: %r" % a.arrival_model)
    if a.pause_model not in ("none", "uniform", "lognormal", "empirical"):
        _bad("unknown pause_model: %r" % a.pause_model)
    if a.pause_model == "empirical" and not a.pause_samples:
        _bad("pause_model=empirical requires --pause-samples or load pause_samples (non-empty list)")
    if a.tool_time_model not in ("formula", "short", "heavy", "mixed", "j1v3"):
        _bad("unknown tool_time_model: %r" % a.tool_time_model)

    PROF_KEYS = {"name", "tool_time_model", "tool_time_scale", "long_tool_prob",
                 "long_tool_threshold", "long_tool_median", "long_tool_sigma",
                 "tool_time_config", "inf_s", "inf_ctx_us", "growth", "growth_sigma",
                 "l0", "max_tool_s", "turns", "dur_jitter", "p_fail", "fail_scale"}
    PROF_FLOAT = {"tool_time_scale", "long_tool_prob", "long_tool_threshold",
                  "long_tool_median", "long_tool_sigma", "inf_s", "inf_ctx_us",
                  "growth_sigma", "max_tool_s", "dur_jitter", "p_fail", "fail_scale"}
    PROF_INT = {"l0", "growth", "turns"}

    def _check_profiles(profs, where):
        if profs is None:
            return []
        if not isinstance(profs, list):
            _bad("%s: program profiles must be a list of objects" % where)
        out = []
        for i, p in enumerate(profs):
            if not isinstance(p, dict):
                _bad("%s: profile %d must be an object" % (where, i))
            unknown = sorted(k for k in p if k not in PROF_KEYS)
            if unknown:
                print("[harness] warning: unknown profile keys ignored: %s" % ", ".join(unknown),
                      file=sys.stderr)
            q = {k: v for k, v in p.items() if k in PROF_KEYS and k != "name"}
            for k in list(q):
                v = q[k]
                if v is None:
                    if k not in ("p_fail", "long_tool_prob", "long_tool_threshold",
                                 "long_tool_median", "long_tool_sigma", "tool_time_config"):
                        _bad("%s: profile %d key %s must not be null" % (where, i, k))
                    continue
                if k == "tool_time_config":
                    if not isinstance(v, str):
                        _bad("%s: profile %d tool_time_config must be a string" % (where, i))
                    continue
                if isinstance(v, bool):
                    _bad("%s: profile %d key %s must not be boolean" % (where, i, k))
                try:
                    if k in PROF_FLOAT:
                        q[k] = float(q[k])
                    elif k in PROF_INT:
                        if not isinstance(v, int):
                            if isinstance(v, float) and v.is_integer():
                                q[k] = int(v)
                            else:
                                raise ValueError("not an integer")
                        else:
                            q[k] = v
                except Exception:
                    _bad("%s: profile %d key %s is not numeric" % (where, i, k))
                if k in PROF_FLOAT:
                    try:
                        _finite_num("%s profile %d %s" % (where, i, k), q[k])
                    except ValueError as exc:
                        _bad(str(exc))
            if "tool_time_model" in q and q["tool_time_model"] not in ("formula", "short", "heavy", "mixed", "j1v3"):
                _bad("%s: profile %d unknown tool_time_model %r" % (where, i, q["tool_time_model"]))
            for key, lo, hi in (("tool_time_scale", 0, None), ("long_tool_prob", 0, 1),
                                ("long_tool_threshold", 1e-6, None), ("long_tool_median", 1e-6, None),
                                ("long_tool_sigma", 0, None), ("inf_s", 0, None),
                                ("inf_ctx_us", 0, None), ("growth", 0, None),
                                ("growth_sigma", 0, 10), ("l0", 0, None),
                                ("max_tool_s", 0, None), ("turns", 0, None),
                                ("dur_jitter", 0, None), ("p_fail", 0, 1), ("fail_scale", 0, None)):
                if key in q and q[key] is not None:
                    _range("%s profile %d %s" % (where, i, key), q[key], lo, hi)
            q["name"] = str(p.get("name") or ("profile%d" % i))
            out.append(q)
        return out

    cli_profiles = None
    if a.program_profiles:
        try:
            with open(a.program_profiles, encoding="utf-8") as pf:
                raw = json.load(pf)
        except Exception as e:
            _bad("cannot read --program-profiles %r: %s" % (a.program_profiles, e))
        cli_profiles = _extract_profiles(raw)
    _profiles = _check_profiles(cli_profiles if cli_profiles is not None else load_profiles,
                                "profiles")

    _tool_time.configure(model=a.tool_time_model, scale=a.tool_time_scale,
                         long_prob=a.long_tool_prob, long_threshold=a.long_tool_threshold,
                         long_median=a.long_tool_median, long_sigma=a.long_tool_sigma,
                         config_path=a.tool_time_config or None)
    _act = _tool_time.active()
    _thr = a.long_tool_threshold
    if _thr is None:
        _thr = float(_act.get("long_threshold", 30.0)) if _act else 30.0
    a._long_threshold = float(_thr)
    _HIST.clear()
    _reset_stats()

    def _program_ns(i):
        pa = argparse.Namespace(**vars(a))
        prof = _profiles[i % len(_profiles)] if _profiles else {}
        prof_flags = {
            "tool_time_model": "--tool-time-model", "tool_time_scale": "--tool-time-scale",
            "long_tool_prob": "--long-tool-prob", "long_tool_threshold": "--long-tool-threshold",
            "long_tool_median": "--long-tool-median", "long_tool_sigma": "--long-tool-sigma",
            "tool_time_config": "--tool-time-config", "inf_s": "--inf-s",
            "inf_ctx_us": "--inf-ctx-us", "growth": "--growth",
            "growth_sigma": "--growth-sigma", "l0": "--l0", "max_tool_s": "--max-tool-s",
            "turns": "--turns", "dur_jitter": "--dur-jitter", "p_fail": "--p-fail",
            "fail_scale": "--fail-scale",
        }
        for k, v in prof.items():
            if k != "name" and not _flag_given(argv, prof_flags.get(k, "")):
                setattr(pa, k, v)
        act = _tool_time.build_act(model=pa.tool_time_model, scale=pa.tool_time_scale,
                                   long_prob=pa.long_tool_prob,
                                   long_threshold=pa.long_tool_threshold,
                                   long_median=pa.long_tool_median,
                                   long_sigma=pa.long_tool_sigma,
                                   config_path=(pa.tool_time_config or None))
        if act is None:
            act = {"model": "formula", "scale": 1.0, "long_prob": None,
                   "long_threshold": 30.0, "long_median": 45.0,
                   "long_sigma": 0.55, "long_cap": 240.0, "cfg": {}, "preset": {}}
        pa._act = act
        _th = pa.long_tool_threshold
        if _th is None:
            _th = float(act.get("long_threshold", 30.0))
        pa._long_threshold = float(_th)
        pa._profile_name = prof.get("name", "base")
        return pa

    _prog_ns = [_program_ns(i) for i in range(a.programs)]
    if a.trajectory_model == "agentic":
        for _i, _ns in enumerate(_prog_ns):
            if int(_ns.turns) < 1:
                _bad("trajectory_model=agentic requires turns >= 1 (program p%d)" % _i)
            if int(a.min_turns) > int(_ns.turns):
                _bad("min_turns=%d exceeds turns=%d for program p%d"
                     % (a.min_turns, _ns.turns, _i))
    _profile_desc = [{
        "pid": "p%d" % i, "name": ns._profile_name,
        "tool_time_model": ns.tool_time_model, "tool_time_scale": ns.tool_time_scale,
        "long_tool_prob": ns.long_tool_prob, "long_threshold_s": ns._long_threshold,
        "long_tool_median": ns.long_tool_median, "long_tool_sigma": ns.long_tool_sigma,
        "inf_s": ns.inf_s, "inf_ctx_us": ns.inf_ctx_us, "growth": ns.growth,
        "growth_sigma": ns.growth_sigma, "l0": ns.l0, "max_tool_s": ns.max_tool_s,
        "turns": ns.turns, "time_scale": ns.time_scale, "p_fail": ns.p_fail,
        "fail_scale": ns.fail_scale, "dur_jitter": ns.dur_jitter,
        "tool_time_config": (ns.tool_time_config or None),
    } for i, ns in enumerate(_prog_ns)]
    _effective_by_program = [{
        "pid": "p%d" % i, "profile": ns._profile_name, "turns": ns.turns,
        "time_scale": ns.time_scale, "l0": ns.l0, "growth": ns.growth,
        "growth_sigma": ns.growth_sigma, "inf_s": ns.inf_s, "inf_ctx_us": ns.inf_ctx_us,
        "max_tool_s": ns.max_tool_s, "dur_jitter": ns.dur_jitter,
        "p_fail": ns.p_fail, "fail_scale": ns.fail_scale,
        "tool_time_model": ns.tool_time_model, "tool_time_scale": ns.tool_time_scale,
        "long_tool_prob": ns.long_tool_prob, "long_threshold_s": ns._long_threshold,
        "long_tool_median": ns.long_tool_median, "long_tool_sigma": ns.long_tool_sigma,
        "tool_time_config": (ns.tool_time_config or None),
    } for i, ns in enumerate(_prog_ns)]

    load_path = os.path.abspath(a.load) if a.load else None
    load_sha = None
    if load_path and os.path.exists(load_path):
        with open(load_path, "rb") as lf:
            load_sha = hashlib.sha256(lf.read()).hexdigest()
    cfg = {
        "harness_version": HARNESS_VERSION,
        "programs": a.programs, "turns": a.turns, "seed": a.seed, "l0": a.l0,
        "growth": a.growth, "growth_sigma": a.growth_sigma, "inf_s": a.inf_s,
        "inf_ctx_us": a.inf_ctx_us, "time_scale": a.time_scale, "max_tool_s": a.max_tool_s,
        "p_fail": a.p_fail, "fail_scale": a.fail_scale, "dur_jitter": a.dur_jitter,
        "arrival_model": a.arrival_model, "arrival_rate": a.arrival_rate,
        "arrival_shape": a.arrival_shape, "pause_model": a.pause_model,
        "pause_prob": a.pause_prob, "pause_median": a.pause_median, "pause_lo": a.pause_lo,
        "pause_hi": a.pause_hi, "pause_sigma": a.pause_sigma, "pause_cap": a.pause_cap,
        "tool_time_model": a.tool_time_model, "tool_time_scale": a.tool_time_scale,
        "long_tool_prob": a.long_tool_prob, "long_tool_threshold": a.long_tool_threshold,
        "long_tool_median": a.long_tool_median, "long_tool_sigma": a.long_tool_sigma,
        "tool_time_config": a.tool_time_config or None, "tool_mix": TOOL_MIX,
        "load": (os.path.basename(load_path) if load_path else None),
        "load_sha256": load_sha, "profiles": _profile_desc,
        "effective_by_program": _effective_by_program,
        "source_sha256": _source_fingerprint(),
        "pause_samples_count": (len(a.pause_samples) if a.pause_samples else 0),
    }
    if a.trajectory_model != "fixed":
        cfg.update({
            "trajectory_model": a.trajectory_model,
            "min_turns": a.min_turns,
            "length_model": a.length_model,
            "max_tools_per_turn": a.max_tools_per_turn,
            "trajectory_source_sha256": trajectory.source_sha256(),
        })
    if a.trajectory_model == "agentic":
        for _pd in _profile_desc:
            _pd["trajectory_model"] = a.trajectory_model
            _pd["min_turns"] = a.min_turns
            _pd["length_model"] = a.length_model
            _pd["max_tools_per_turn"] = a.max_tools_per_turn
        for _ed in _effective_by_program:
            _ed["trajectory_model"] = a.trajectory_model
            _ed["min_turns"] = a.min_turns
            _ed["length_model"] = a.length_model
            _ed["max_tools_per_turn"] = a.max_tools_per_turn
    cfg_fp = hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    a._config_fp = cfg_fp
    for _ns in _prog_ns:
        _ns._config_fp = cfg_fp

    os.makedirs(a.out_dir, exist_ok=True)
    ev_path = os.path.join(a.out_dir, "events.jsonl")
    st_path_main = os.path.join(a.out_dir, "state.jsonl")
    expected_turns = {"p%d" % i: int(_prog_ns[i].turns) for i in range(a.programs)}
    _had_run_event = False
    _resume_state = {}
    _resume_done_info = {}
    _resume_terminal_pids = set()
    _resume_existing_ends = set()
    _resume_summary_present = False
    _repaired_events = False
    a._resume_state = {}
    if not a.resume:
        for _p in (st_path_main, os.path.join(a.out_dir, "manifest.json")):
            if os.path.exists(_p):
                os.remove(_p)
        open(st_path_main, "w", encoding="utf-8").close()
    else:
        _state_exists = os.path.exists(st_path_main)
        _ev_exists = os.path.exists(ev_path)
        if _state_exists:
            try:
                _resume_state, _state_kept = _validate_resume_state(
                    st_path_main, expected_turns, cfg_fp,
                    trajectory_model=a.trajectory_model)
            except ResumeError as exc:
                _bad("resume refused (state archive left untouched): %s" % exc)
            try:
                with open(st_path_main, encoding="utf-8") as _sf:
                    _state_raw = _sf.readlines()
            except OSError:
                _state_raw = []
            if _state_raw != _state_kept:
                with open(st_path_main, "w", encoding="utf-8") as _sf:
                    _sf.writelines(_state_kept)
                print("[multi] repaired state.jsonl: dropped uncommitted/corrupt tail",
                      file=sys.stderr)
            _done_map = {pid: int(_resume_state.get(pid, {}).get("step_done", 0))
                         for pid in expected_turns}
            try:
                _kept, _kept_run, _complete_terminal = _validate_and_clean_events(
                    ev_path, _done_map, expected_turns)
            except ResumeError as exc:
                _bad("resume refused (event archive left untouched): %s" % exc)
            _noop_terminal = (_complete_terminal and
                              (a.trajectory_model == "agentic"
                               or all(_done_map[p] == expected_turns[p] for p in expected_turns)))
            if _noop_terminal:
                try:
                    with open(os.path.join(a.out_dir, "manifest.json"), encoding="utf-8") as mf:
                        _man = json.load(mf)
                    with open(ev_path, "rb") as ef:
                        _sha_now = hashlib.sha256(ef.read()).hexdigest()
                    _noop = (_man.get("config_fp") == cfg_fp
                             and _man.get("events_sha256") == _sha_now
                             and _man.get("schema") == SCHEMA_VERSION)
                except Exception:
                    _noop = False
                if _noop:
                    print(json.dumps({"events": ev_path, "programs": a.programs, "turns": a.turns,
                                      "skipped": "all programs already complete"}))
                    return
            _tmp = ev_path + ".resume.tmp"
            _all_lines = list(_kept)
            if not _kept_run and _kept:
                raise SystemExit("[multi] resume refused: events.jsonl has no run event")
            with open(_tmp, "w", encoding="utf-8") as ef:
                for _ln in _all_lines:
                    ef.write(_ln + "\n")
            _old_sha = hashlib.sha256(open(ev_path, "rb").read()).hexdigest()
            _new_sha = hashlib.sha256(open(_tmp, "rb").read()).hexdigest()
            os.replace(_tmp, ev_path)
            if _old_sha != _new_sha:
                print("[multi] repaired events.jsonl: dropped uncommitted/corrupt tail",
                      file=sys.stderr)
            _had_run_event = _kept_run
            _resume_state = _resume_state
            for _ln in _kept:
                try:
                    _ev = json.loads(_ln)
                except Exception:
                    continue
                if _ev.get("kind") == "program_end":
                    _resume_existing_ends.add(_ev.get("pid"))
                elif _ev.get("kind") == "summary":
                    _resume_summary_present = True
            if a.trajectory_model == "agentic":
                for _pid in expected_turns:
                    _s = _resume_state.get(_pid)
                    if _s is not None and bool(_s.get("finished")):
                        _resume_done_info[_pid] = (int(_s["ctx"]), float(_s["t_last"]))
                        _resume_terminal_pids.add(_pid)
            else:
                _resume_done_info = {pid: (int(_resume_state[pid]["ctx"]),
                                           float(_resume_state[pid]["t_last"]))
                                     for pid in expected_turns
                                     if pid in _resume_state
                                     and int(_resume_state[pid]["step_done"]) >= expected_turns[pid]}
            a._resume_state = _resume_state
            for _ns in _prog_ns:
                _ns._resume_state = _resume_state
            _repaired_events = True
        elif _ev_exists:
            _bad("resume refused: events.jsonl exists but state.jsonl is missing")
    f = open(ev_path, "a" if a.resume else "w", encoding="utf-8")

    def ev(kind, **kw):
        with LOCK:
            f.write(json.dumps(dict(schema=SCHEMA_VERSION, clock=CLOCK, kind=kind, **kw),
                               ensure_ascii=False) + "\n")
            f.flush()

    if getattr(a, "pause_port", 0):
        start_pause_sink(a.pause_port, ev)

    t0 = time.monotonic()
    if not (a.resume and _had_run_event):
        _traj_run = ({"trajectory_model": a.trajectory_model,
                      "min_turns": a.min_turns, "length_model": a.length_model,
                      "max_tools_per_turn": a.max_tools_per_turn}
                     if a.trajectory_model == "agentic" else {})
        ev("run", programs=a.programs, turns=a.turns, seed=a.seed, l0=a.l0, growth=a.growth,
       growth_sigma=a.growth_sigma, inf_s=a.inf_s, inf_ctx_us=a.inf_ctx_us,
       time_scale=a.time_scale, max_tool_s=a.max_tool_s, tools=list(TOOLS),
       load=(os.path.basename(a.load) if a.load else None), tool_mix=TOOL_MIX,
       fake_tools=True, tool_backend=FAKE_TOOL_BACKEND, backend="synthetic",
       pause_mode="record-only",
       arrival_model=a.arrival_model, arrival_rate=a.arrival_rate, pause_model=a.pause_model,
       arrival_shape=a.arrival_shape, pause_prob=a.pause_prob, pause_median=a.pause_median,
       pause_lo=a.pause_lo, pause_hi=a.pause_hi, pause_sigma=a.pause_sigma,
       pause_cap=a.pause_cap, p_fail=a.p_fail, fail_scale=a.fail_scale,
       tool_time_model=a.tool_time_model, tool_time_scale=a.tool_time_scale,
       long_tool_prob=a.long_tool_prob, long_tool_threshold=a.long_tool_threshold,
       long_tool_median=a.long_tool_median, long_tool_sigma=a.long_tool_sigma,
           long_threshold_s=a._long_threshold, tool_time_config=(a.tool_time_config or None),
           resume=bool(a.resume), profiles=_profile_desc, **_traj_run)
    delays = _arrival.offsets(random.Random(_derive_seed(a.seed, "*", "arrival")),
                              a.arrival_model, a.programs, a.arrival_rate, a.arrival_shape)
    _worker_errors = []

    def _worker(pid, ns, delay):
        try:
            run_program(pid, ns, ev, t0, a.seed, delay=delay)
        except BaseException as exc:  # noqa: BLE001 - must propagate worker failure
            with LOCK:
                _worker_errors.append({"pid": pid, "error": repr(exc),
                                       "traceback": traceback.format_exc()})

    ths = [threading.Thread(target=_worker, args=("p%d" % i, _prog_ns[i], delays[i]))
           for i in range(a.programs)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if not _worker_errors:
        if a.trajectory_model == "agentic":
            for _pid in sorted(_resume_terminal_pids - _resume_existing_ends):
                _s = _resume_state.get(_pid) or {}
                _ts = _s.get("traj_state") or {}
                _prof = next((ns._profile_name for i, ns in enumerate(_prog_ns)
                              if "p%d" % i == _pid), "base")
                ev("program_end", pid=_pid, t=round(float(_s.get("t_last", 0.0)), 3),
                   ctx=int(_s.get("ctx", 0)), profile=_prof,
                   end_reason=_ts.get("end_reason") or _s.get("end_reason"),
                   executed_turns=int(_ts.get("turn", 0)),
                   target_turns=int(_ts.get("target_turns", 0)),
                   verified=bool(_ts.get("verified", False)),
                   tool_calls_total=int(_ts.get("tool_calls_total", 0)),
                   trajectory_model="agentic")
        else:
            for _pid, (_ctx0, _tl) in _resume_done_info.items():
                _prof = next((ns._profile_name for i, ns in enumerate(_prog_ns)
                              if "p%d" % i == _pid), "base")
                ev("program_end", pid=_pid, t=round(float(_tl), 3), ctx=int(_ctx0), profile=_prof)
    def _write_manifest(status="ok", repaired=False):
        try:
            f.flush()
            f.close()
        except Exception:
            pass
        with open(ev_path, "rb") as ef:
            _events_sha = hashlib.sha256(ef.read()).hexdigest()
        manifest = dict(schema=SCHEMA_VERSION, clock=CLOCK, kind="manifest/v1",
                        harness_version=HARNESS_VERSION, status=status,
                        backend="synthetic", fake_tools=True, tool_backend=FAKE_TOOL_BACKEND,
                        pause_mode="record-only", cli=sys.argv, config=cfg, config_fp=cfg_fp,
                        config_sha256=cfg_fp, events="events.jsonl",
                        events_sha256=_events_sha,
                        expected_turns=expected_turns,
                        worker_errors=_worker_errors,
                        resume=bool(a.resume), repaired_events=bool(repaired),
                        started_at=round(time.time() - (time.monotonic() - t0), 3))
        tmp_m = os.path.join(a.out_dir, "manifest.json.tmp")
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, ensure_ascii=False, indent=2)
        os.replace(tmp_m, os.path.join(a.out_dir, "manifest.json"))
        return manifest
    if _worker_errors:
        _write_manifest(status="failed", repaired=_repaired_events)
        for _e in _worker_errors:
            print("[multi] worker %s failed: %s\n%s"
                  % (_e["pid"], _e["error"], _e["traceback"]), file=sys.stderr)
        raise SystemExit(1)
    rz = _archive_realized(ev_path, a._long_threshold)
    _this_run = _realized(a._long_threshold)
    _traj_summary = ({"trajectory_model": a.trajectory_model,
                      "min_turns": a.min_turns, "length_model": a.length_model,
                      "max_tools_per_turn": a.max_tools_per_turn}
                     if a.trajectory_model == "agentic" else {})
    if not (a.trajectory_model == "agentic" and _resume_summary_present):
        ev("summary", wall_s=round(time.monotonic() - t0, 3), programs=a.programs, turns=a.turns,
           realized=rz, this_run=_this_run, profiles=_profile_desc,
           effective_by_program=_effective_by_program,
           effective={"tool_time_model": a.tool_time_model, "tool_time_scale": a.tool_time_scale,
                      "long_tool_prob": a.long_tool_prob, "long_threshold_s": a._long_threshold,
                      "long_tool_median": a.long_tool_median, "long_tool_sigma": a.long_tool_sigma,
                      "time_scale": a.time_scale, "max_tool_s": a.max_tool_s,
                      "growth_sigma": a.growth_sigma, "inf_ctx_us": a.inf_ctx_us,
                      "p_fail": a.p_fail, "fail_scale": a.fail_scale}, **_traj_summary)
    _write_manifest(status="ok", repaired=_repaired_events)
    print(json.dumps({"events": ev_path, "programs": a.programs, "turns": a.turns}))


if __name__ == "__main__":
    main()
