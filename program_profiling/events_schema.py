"""Versioned schema + semantic validator for harness events.

Covers both event producers:
  * multi.py  -- kind-based, relative monotonic clock, fully synthetic lifecycle
  * loop.py   -- type-based, Unix epoch clock, real LLM + fake tools

The raw logs are not rewritten.  This module defines the v3 contract
(``SCHEMA_VERSION``), validates required fields/types and checks the semantic
invariants that matter for analysis:

  * events are ordered per program (clock never goes backwards)
  * req_start < first_token < req_end (multi) and tool_start < tool_end
  * loop streaming requests carry a non-null first_token; mock/non-streaming
    requests explicitly record stream=false and first_token=null
  * summary counters agree with the emitted events
  * fake tools are marked as such (``fake_tool`` / ``tool_backend``)
  * pause is record-only (continuation of the run is not claimed)

Run ``python events_schema.py validate --events "logs/**/events.jsonl"`` or
call :func:`validate_paths` from a runner.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

SCHEMA_VERSION = "harness-events/v3"
MULTI_CLOCK = "monotonic-relative-t0"
LOOP_CLOCK = "unix-epoch"

MULTI_KINDS = {"run", "req_start", "first_token", "req_end", "tool_start",
               "tool_end", "pause", "program_end", "summary"}
MULTI_AGENTIC_KINDS = MULTI_KINDS | {"final"}
LOOP_TYPES = {"run", "req", "tool", "protocol_error", "req_error", "final",
              "release", "pause", "summary", "eta_pre", "eta_q", "empty_retry",
        "args_coerced", "final_early", "retry"}
ETA_CLASSES = {"short", "mid", "long"}


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _req(e, key, pred, msg, errors, lineno, where):
    if key not in e:
        errors.append("%s:%s missing required field %r" % (where, lineno, key))
        return False
    if not pred(e[key]):
        errors.append("%s:%s field %r invalid: %r" % (where, lineno, key, e[key]))
        return False
    return True


def _nonneg(e, key, errors, lineno, where, optional=False):
    if key not in e and optional:
        return
    if _req(e, key, lambda v: _num(v) and v >= 0, "non-negative number", errors, lineno, where):
        return


def _validate_schema_field(e, errors, warnings, lineno, where, allow_legacy=False):
    if "schema" not in e:
        msg = "%s:%s missing schema (legacy log?)" % (where, lineno)
        (warnings if allow_legacy else errors).append(msg)
        return
    if e.get("schema") != SCHEMA_VERSION:
        errors.append("%s:%s unsupported schema %r (expected %r)"
                      % (where, lineno, e.get("schema"), SCHEMA_VERSION))


def _pid_state(st, pid):
    return st.setdefault(pid, {"prev_t": None, "req_steps": [], "req_seen": set(),
                               "ft_seen": set(), "req_end": set(),
                               "tool_open": {}, "tool_end": set(),
                               "req_time": {}, "tool_steps": set(),
                               "n_req": 0, "n_tool": 0, "n_req_error": 0,
                               "n_protocol_error": 0, "n_truncated": 0,
                               "n_retry": 0, "program_end": False,
                               "program_end_seen": False, "summary": None,
                               "summary_seen": False, "step_phase": {},
                               "n_final": 0, "n_final_early": 0})


def _validate_multi(events, errors, warnings, allow_legacy=False):
    if (events and isinstance(events[0], dict)
            and events[0].get("kind") == "run"
            and events[0].get("trajectory_model") == "agentic"):
        return _validate_multi_agentic(events, errors, warnings, allow_legacy)
    run = None
    st = {}
    summary_seen = False
    seen_non_run = False
    pids_with_program_end = set()
    counts = {"tool_end": 0, "req_start": 0, "first_token": 0, "req_end": 0,
              "tool_start": 0, "program_end": 0}
    for lineno, e in enumerate(events, 1):
        where = "multi"
        if not isinstance(e, dict):
            errors.append("%s:%d event is not an object" % (where, lineno))
            continue
        _validate_schema_field(e, errors, warnings, lineno, where, allow_legacy)
        if "clock" not in e:
            msg = "%s:%d missing clock" % (where, lineno)
            (warnings if allow_legacy else errors).append(msg)
        elif e.get("clock") != MULTI_CLOCK:
            errors.append("%s:%d clock=%r (expected %r)"
                          % (where, lineno, e.get("clock"), MULTI_CLOCK))
        kind = e.get("kind")
        if not isinstance(kind, str):
            errors.append("%s:%d missing kind" % (where, lineno))
            continue
        if kind not in MULTI_KINDS:
            msg = "%s:%d unknown kind %r" % (where, lineno, kind)
            (warnings if allow_legacy else errors).append(msg)
            continue
        if summary_seen:
            errors.append("%s:%d event %s after summary" % (where, lineno, kind))
        counts[kind] = counts.get(kind, 0) + 1
        pid = e.get("pid")
        if kind in ("run", "summary"):
            pass
        elif not isinstance(pid, str) or not pid:
            errors.append("%s:%d %s requires non-empty pid" % (where, lineno, kind))
            continue
        if kind == "run":
            if run is not None:
                errors.append("%s:%d duplicate run event" % (where, lineno))
            if seen_non_run:
                errors.append("%s:%d run event must be first" % (where, lineno))
            run = e
            if e.get("trajectory_model") not in (None, "fixed"):
                errors.append("%s:%d multi run trajectory_model=%r (expected fixed)"
                              % (where, lineno, e.get("trajectory_model")))
            for k, cond in (("programs", lambda v: _int(v) and v >= 1),
                            ("turns", lambda v: _int(v) and v >= 0),
                            ("seed", lambda v: _int(v)),
                            ("time_scale", lambda v: _num(v) and v >= 0)):
                _req(e, k, cond, "run field", errors, lineno, where)
            _req(e, "tools", lambda v: isinstance(v, list) and len(v) >= 1,
                 "run tools", errors, lineno, where)
            if e.get("fake_tools") is not True:
                errors.append("%s:%d run fake_tools must be true" % (where, lineno))
            if not isinstance(e.get("tool_backend"), str) or not e.get("tool_backend"):
                errors.append("%s:%d run missing tool_backend" % (where, lineno))
            prof = e.get("profiles")
            if prof is not None:
                if not isinstance(prof, list) or not all(isinstance(p, dict) for p in prof):
                    errors.append("%s:%d run profiles must be a list of objects" % (where, lineno))
                else:
                    seen_prof = set()
                    for p in prof:
                        ppid = p.get("pid")
                        pturns = p.get("turns")
                        if not isinstance(ppid, str) or not ppid:
                            errors.append("%s:%d run profile requires pid" % (where, lineno))
                        elif ppid in seen_prof:
                            errors.append("%s:%d duplicate profile pid %s" % (where, lineno, ppid))
                        elif not isinstance(pturns, int) or isinstance(pturns, bool) or pturns < 0:
                            errors.append("%s:%d profile %s invalid turns %r"
                                          % (where, lineno, ppid, pturns))
                        seen_prof.add(ppid)
            seen_non_run = True
            continue
        if kind == "summary":
            if summary_seen:
                errors.append("%s:%d duplicate summary event" % (where, lineno))
            summary_seen = True
            _req(e, "wall_s", lambda v: _num(v) and v >= 0, "summary wall_s", errors, lineno, where)
            _req(e, "programs", lambda v: _int(v) and v >= 1, "summary programs", errors, lineno, where)
            _req(e, "turns", lambda v: _int(v) and v >= 0, "summary turns", errors, lineno, where)
            _req(e, "realized", lambda v: isinstance(v, dict), "summary realized", errors, lineno, where)
            if isinstance(e.get("realized"), dict):
                _req(e["realized"], "n", lambda v: _int(v) and v >= 0,
                     "summary realized.n", errors, lineno, where)
                if _int(e["realized"].get("n")) and e["realized"]["n"] != counts["tool_end"]:
                    errors.append("%s:%d summary realized.n=%r != tool_end count %d"
                                  % (where, lineno, e["realized"]["n"], counts["tool_end"]))
            if run is not None and _int(e.get("programs")) and e["programs"] != run.get("programs"):
                errors.append("%s:%d summary programs=%r != run programs=%r"
                              % (where, lineno, e.get("programs"), run.get("programs")))
            if run is not None and _int(e.get("turns")) and e["turns"] != run.get("turns"):
                errors.append("%s:%d summary turns=%r != run turns=%r"
                              % (where, lineno, e.get("turns"), run.get("turns")))
            continue
        seen_non_run = True
        ps = _pid_state(st, pid)
        if kind == "pause":
            _req(e, "from", lambda v: _num(v), "pause from", errors, lineno, where)
            if e.get("to") is not None:
                _req(e, "to", lambda v: _num(v) and _num(e.get("from")) and v >= e["from"],
                     "pause to>=from", errors, lineno, where)
            if "applied" in e and e.get("applied") is not False:
                errors.append("%s:%d multi pause must be record-only (applied=false)" % (where, lineno))
            if "mode" in e and e.get("mode") not in (None, "record-only"):
                errors.append("%s:%d multi pause mode must be record-only" % (where, lineno))
            if "applied" not in e or "mode" not in e:
                msg = "%s:%d multi pause missing applied=false/mode=record-only" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            continue
        if ps.get("program_end"):
            errors.append("%s:%d %s after program_end for pid %s" % (where, lineno, kind, pid))
        t = e.get("t")
        if not (_num(t)):
            errors.append("%s:%d %s requires numeric t" % (where, lineno, kind))
            continue
        if ps["prev_t"] is not None and t + 1e-6 < ps["prev_t"]:
            errors.append("%s:%d clock moved backwards for pid %s: %.3f < %.3f"
                          % (where, lineno, pid, t, ps["prev_t"]))
        ps["prev_t"] = t
        step = e.get("step")
        if kind in ("req_start", "first_token", "req_end", "tool_start", "tool_end"):
            if not _int(step) or step < 0:
                errors.append("%s:%d %s requires non-negative int step" % (where, lineno, kind))
                continue
        if kind == "req_start":
            phase = ps["step_phase"]
            if ps["tool_open"]:
                errors.append("%s:%d req_start with open tool_start pid=%s step=%d"
                              % (where, lineno, pid, step))
            if ps["req_steps"]:
                last = ps["req_steps"][-1]
                if step != last + 1:
                    errors.append("%s:%d req_start step %d is not previous+1 (%d)"
                                  % (where, lineno, step, last))
                if phase.get(last) not in (3, 5):
                    errors.append("%s:%d req_start while previous step %d incomplete"
                                  % (where, lineno, last))
            _req(e, "ctx", lambda v: _int(v) and v >= 0, "req_start ctx", errors, lineno, where)
            _req(e, "nblk", lambda v: _int(v) and v >= 0, "req_start nblk", errors, lineno, where)
            _req(e, "inf_s", lambda v: _num(v) and v >= 0, "req_start inf_s", errors, lineno, where)
            if step in ps["req_seen"]:
                errors.append("%s:%d duplicate req_start pid=%s step=%d" % (where, lineno, pid, step))
            ps["req_seen"].add(step)
            ps["req_steps"].append(step)
            ps["step_phase"][step] = 1
            ps.setdefault("req_start_t", {})[step] = t
            ps.setdefault("req_inf_s", {})[step] = e.get("inf_s")
        elif kind == "first_token":
            phase = ps["step_phase"]
            if phase.get(step) != 1:
                errors.append("%s:%d first_token out of order pid=%s step=%d" % (where, lineno, pid, step))
            elif step in ps["ft_seen"]:
                errors.append("%s:%d duplicate first_token pid=%s step=%d" % (where, lineno, pid, step))
            _req(e, "after_s", lambda v: _num(v) and v >= 0, "first_token after_s", errors, lineno, where)
            if step not in ps["req_seen"]:
                errors.append("%s:%d first_token without req_start pid=%s step=%d" % (where, lineno, pid, step))
            _req(e, "first_token_source", lambda v: v == "synthetic",
                 "first_token_source=synthetic", errors, lineno, where)
            _req(e, "synthetic", lambda v: v is True, "first_token synthetic=true",
                 errors, lineno, where)
            t_start = ps.get("req_start_t", {}).get(step)
            if _num(t_start) and _num(e.get("after_s")) \
                    and float(e["after_s"]) > (t - t_start) + 0.003 + 0.01 * float(e["after_s"]):
                errors.append("%s:%d first_token after_s=%.3f exceeds elapsed %.3f"
                              % (where, lineno, float(e["after_s"]), t - t_start))
            if run is not None and _num(e.get("after_s")) and _num(ps.get("req_inf_s", {}).get(step)) \
                    and _num(run.get("time_scale")):
                expected_ft = float(ps["req_inf_s"][step]) * 0.9 * float(run["time_scale"])
                if abs(float(e["after_s"]) - expected_ft) > 0.003 + 0.02 * expected_ft:
                    errors.append("%s:%d first_token after_s=%.3f != 0.9*inf_s*time_scale %.3f"
                                  % (where, lineno, float(e["after_s"]), expected_ft))
            ps.setdefault("ft_after", {})[step] = e.get("after_s")
            ps["ft_seen"].add(step)
            ps["step_phase"][step] = 2
        elif kind == "req_end":
            phase = ps["step_phase"]
            if phase.get(step) != 2:
                errors.append("%s:%d req_end out of order pid=%s step=%d" % (where, lineno, pid, step))
            if step in ps["req_end"]:
                errors.append("%s:%d duplicate req_end pid=%s step=%d" % (where, lineno, pid, step))
            if step not in ps["ft_seen"]:
                errors.append("%s:%d req_end without first_token pid=%s step=%d" % (where, lineno, pid, step))
            _req(e, "wall_s", lambda v: _num(v) and v >= 0, "req_end wall_s", errors, lineno, where)
            if _num(ps.get("ft_after", {}).get(step)) and _num(e.get("wall_s")) \
                    and float(e["wall_s"]) + 0.003 + 0.01 * float(ps["ft_after"][step]) \
                    < float(ps["ft_after"][step]):
                errors.append("%s:%d req_end wall_s=%.3f < first_token after_s=%.3f"
                              % (where, lineno, float(e["wall_s"]), float(ps["ft_after"][step])))
            if run is not None and _num(e.get("wall_s")) and _num(ps.get("req_inf_s", {}).get(step)) \
                    and _num(run.get("time_scale")):
                expected = float(ps["req_inf_s"][step]) * float(run["time_scale"])
                if abs(float(e["wall_s"]) - expected) > 0.003 + 0.02 * expected:
                    errors.append("%s:%d req_end wall_s=%.3f != inf_s*time_scale %.3f"
                                  % (where, lineno, float(e["wall_s"]), expected))
            ps["req_end"].add(step)
            ps["step_phase"][step] = 3
        elif kind == "tool_start":
            phase = ps["step_phase"]
            if phase.get(step) != 3:
                errors.append("%s:%d tool_start out of order pid=%s step=%d" % (where, lineno, pid, step))
            _req(e, "tool", lambda v: isinstance(v, str) and v, "tool_start tool", errors, lineno, where)
            _req(e, "args", lambda v: isinstance(v, dict), "tool_start args", errors, lineno, where)
            if step in ps["tool_open"]:
                errors.append("%s:%d duplicate tool_start pid=%s step=%d" % (where, lineno, pid, step))
            ps["tool_open"][step] = e.get("tool")
            ps.setdefault("tool_start_t", {})[step] = t
            ps["step_phase"][step] = 4
        elif kind == "tool_end":
            phase = ps["step_phase"]
            if phase.get(step) != 4:
                errors.append("%s:%d tool_end out of order pid=%s step=%d" % (where, lineno, pid, step))
            _req(e, "tool", lambda v: isinstance(v, str) and v, "tool_end tool", errors, lineno, where)
            _req(e, "dur_model_s", lambda v: _num(v) and v >= 0, "tool_end dur_model_s", errors, lineno, where)
            _req(e, "wall_s", lambda v: _num(v) and v >= 0, "tool_end wall_s", errors, lineno, where)
            _req(e, "out_len", lambda v: _int(v) and v >= 0, "tool_end out_len", errors, lineno, where)
            _req(e, "ok", lambda v: isinstance(v, bool), "tool_end ok", errors, lineno, where)
            if step not in ps["tool_open"]:
                errors.append("%s:%d tool_end without tool_start pid=%s step=%d" % (where, lineno, pid, step))
            else:
                if e.get("tool") != ps["tool_open"][step]:
                    errors.append("%s:%d tool_end tool mismatch pid=%s step=%d" % (where, lineno, pid, step))
                del ps["tool_open"][step]
            if run is not None and _num(e.get("wall_s")) and _num(e.get("dur_model_s")) \
                    and _num(run.get("time_scale")) and float(run["time_scale"]) > 0:
                expected_wall = float(e["dur_model_s"]) * float(run["time_scale"])
                # Real sleeps overshoot the requested duration by scheduler
                # jitter; at small time_scale even a short sleep rounds up to
                # roughly one OS tick, so keep a floor like loop tool events.
                if abs(float(e["wall_s"]) - expected_wall) > 0.05 + 0.05 * expected_wall:
                    errors.append("%s:%d tool_end wall_s=%.3f != dur_model_s*time_scale %.3f"
                                  % (where, lineno, float(e["wall_s"]), expected_wall))
            t_start = ps.get("tool_start_t", {}).get(step)
            if _num(t_start) and _num(e.get("wall_s")) \
                    and float(e["wall_s"]) > (t - t_start) + 0.003 + 0.02 * float(e["wall_s"]):
                errors.append("%s:%d tool_end wall_s=%.3f exceeds elapsed %.3f"
                              % (where, lineno, float(e["wall_s"]), t - t_start))
            if e.get("ok") is False and not (isinstance(e.get("failure_kind"), str)
                                             and e["failure_kind"]):
                errors.append("%s:%d tool_end ok=false requires non-empty failure_kind"
                              % (where, lineno))
            if e.get("ok") is True and e.get("failure_kind") not in (None, ""):
                errors.append("%s:%d tool_end ok=true but failure_kind=%r"
                              % (where, lineno, e.get("failure_kind")))
            if _int(e.get("returncode")) and e.get("ok") is not None:
                if bool(e["ok"]) != (e["returncode"] == 0):
                    errors.append("%s:%d tool_end ok=%r inconsistent with returncode=%d"
                                  % (where, lineno, e["ok"], e["returncode"]))
            ps["tool_end"].add(step)
            ps["n_tool"] += 1
            ps["step_phase"][step] = 5
        elif kind == "program_end":
            if ps["program_end_seen"]:
                errors.append("%s:%d duplicate program_end pid=%s" % (where, lineno, pid))
            ps["program_end_seen"] = True
            _req(e, "ctx", lambda v: _int(v) and v >= 0, "program_end ctx", errors, lineno, where)
            if ps["tool_open"]:
                errors.append("%s:%d program_end with open tool_start steps %s"
                              % (where, lineno, sorted(ps["tool_open"])))
            if len(ps["req_end"]) != len(ps["req_seen"]):
                errors.append("%s:%d program_end with unmatched req_start steps"
                              % (where, lineno))
            for _st, _ph in ps["step_phase"].items():
                if _ph not in (3, 5):
                    errors.append("%s:%d program_end with incomplete step %s phase %s"
                                  % (where, lineno, _st, _ph))
            ps["program_end"] = True
            pids_with_program_end.add(pid)
    for pid, ps in st.items():
        if ps["tool_open"]:
            errors.append("multi: pid %s has unclosed tool_start %s" % (pid, sorted(ps["tool_open"])))
        if not ps["program_end"] and (ps["req_seen"] or ps["tool_end"]):
            errors.append("multi: pid %s has no program_end" % pid)
    expected = {}
    if run is not None:
        prof = run.get("profiles")
        if isinstance(prof, list) and prof:
            for p in prof:
                if not isinstance(p, dict):
                    continue
                ppid = p.get("pid")
                pturns = p.get("turns")
                if isinstance(ppid, str) and isinstance(pturns, int) and not isinstance(pturns, bool):
                    expected[ppid] = pturns
        else:
            nprog = run.get("programs")
            turns = run.get("turns")
            if _int(nprog) and nprog >= 1 and _int(turns) and turns >= 0:
                expected = {"p%d" % i: turns for i in range(nprog)}
    if expected:
        for pid, turns in expected.items():
            ps = st.get(pid)
            if ps is None or not ps.get("program_end"):
                errors.append("multi: expected pid %s missing program_end" % pid)
            elif len(ps["req_seen"]) != turns:
                errors.append("multi: pid %s has %d req steps but expected turns=%d"
                              % (pid, len(ps["req_seen"]), turns))
        for pid in st:
            if pid not in expected:
                errors.append("multi: unexpected pid %s (not in run.profiles)" % pid)
        total_turns = sum(expected.values())
        if counts["req_start"] != total_turns:
            errors.append("multi: req_start count %d != total expected turns %d"
                          % (counts["req_start"], total_turns))
    if not summary_seen and run is not None:
        errors.append("multi: missing summary event")
    if run is None:
        errors.append("multi: missing run event")
    return counts


def _validate_multi_agentic(events, errors, warnings, allow_legacy=False):
    """Variable-turn, 0..N-tool-per-turn multi schema (trajectory-agentic/v1)."""
    run = None
    summary = None
    summary_seen = False
    st = {}
    seen_non_run = False
    counts = {"tool_end": 0, "req_start": 0, "final": 0, "program_end": 0}
    for lineno, e in enumerate(events, 1):
        where = "multi-agentic"
        if not isinstance(e, dict):
            errors.append("%s:%d event is not an object" % (where, lineno))
            continue
        _validate_schema_field(e, errors, warnings, lineno, where, allow_legacy)
        if e.get("clock") != MULTI_CLOCK:
            errors.append("%s:%d clock=%r (expected %r)"
                          % (where, lineno, e.get("clock"), MULTI_CLOCK))
        kind = e.get("kind")
        if not isinstance(kind, str) or kind not in MULTI_AGENTIC_KINDS:
            errors.append("%s:%d unknown kind %r" % (where, lineno, kind))
            continue
        if summary_seen:
            errors.append("%s:%d event %s after summary" % (where, lineno, kind))
        counts[kind] = counts.get(kind, 0) + 1
        pid = e.get("pid")
        if kind in ("run", "summary"):
            pass
        elif not isinstance(pid, str) or not pid:
            errors.append("%s:%d %s requires non-empty pid" % (where, lineno, kind))
            continue
        if kind == "run":
            if run is not None:
                errors.append("%s:%d duplicate run event" % (where, lineno))
            if seen_non_run:
                errors.append("%s:%d run event must be first" % (where, lineno))
            run = e
            if e.get("trajectory_model") != "agentic":
                errors.append("%s:%d agentic run requires trajectory_model='agentic' (got %r)"
                              % (where, lineno, e.get("trajectory_model")))
            for k, cond in (("programs", lambda v: _int(v) and v >= 1),
                            ("turns", lambda v: _int(v) and v >= 0),
                            ("seed", lambda v: _int(v)),
                            ("time_scale", lambda v: _num(v) and v >= 0),
                            ("min_turns", lambda v: _int(v) and v >= 0),
                            ("max_tools_per_turn", lambda v: _int(v) and 1 <= v <= 8),
                            ("length_model", lambda v: v in ("short", "medium", "long", "mixed"))):
                _req(e, k, cond, "run field", errors, lineno, where)
            _req(e, "tools", lambda v: isinstance(v, list) and len(v) >= 1,
                 "run tools", errors, lineno, where)
            if e.get("fake_tools") is not True:
                errors.append("%s:%d run fake_tools must be true" % (where, lineno))
            if not isinstance(e.get("tool_backend"), str) or not e.get("tool_backend"):
                errors.append("%s:%d run missing tool_backend" % (where, lineno))
            prof = e.get("profiles")
            if prof is not None and (not isinstance(prof, list)
                                     or not all(isinstance(p, dict) for p in prof)):
                errors.append("%s:%d run profiles must be a list of objects" % (where, lineno))
            seen_non_run = True
            continue
        if kind == "summary":
            if summary_seen:
                errors.append("%s:%d duplicate summary event" % (where, lineno))
            summary_seen = True
            summary = e
            for k, cond in (("wall_s", lambda v: _num(v) and v >= 0),
                            ("programs", lambda v: _int(v) and v >= 1),
                            ("turns", lambda v: _int(v) and v >= 0),
                            ("realized", lambda v: isinstance(v, dict))):
                _req(e, k, cond, "summary field", errors, lineno, where)
            if isinstance(e.get("realized"), dict):
                _req(e["realized"], "n", lambda v: _int(v) and v >= 0,
                     "summary realized.n", errors, lineno, where)
                if _int(e["realized"].get("n")) and e["realized"]["n"] != counts["tool_end"]:
                    errors.append("%s:%d summary realized.n=%r != tool_end count %d"
                                  % (where, lineno, e["realized"]["n"], counts["tool_end"]))
            if run is not None:
                for k in ("programs", "turns"):
                    if _int(e.get(k)) and e[k] != run.get(k):
                        errors.append("%s:%d summary %s=%r != run %r"
                                      % (where, lineno, k, e.get(k), run.get(k)))
            continue
        seen_non_run = True
        ps = st.setdefault(pid, {
            "prev_t": None, "req_seen": set(), "req_steps": [], "req_phase": {},
            "tool_open": {}, "used_index": {}, "tool_count": 0,
            "req_start_t": {}, "req_inf_s": {}, "ft_after": {},
            "final_seen": False, "final_step": None,
            "final": None, "program_end_seen": False, "program_end": None,
            "pause_windows": []})
        if ps["program_end_seen"]:
            errors.append("%s:%d %s after program_end for pid %s" % (where, lineno, kind, pid))
        if kind == "pause":
            _req(e, "from", lambda v: _num(v), "pause from", errors, lineno, where)
            if e.get("to") is not None:
                _req(e, "to", lambda v: _num(v) and _num(e.get("from")) and v >= e["from"],
                     "pause to>=from", errors, lineno, where)
            if e.get("applied") is not False or e.get("mode") != "record-only":
                errors.append("%s:%d multi pause must be record-only" % (where, lineno))
            if _num(e.get("to")):
                ps["pause_windows"].append(e.get("to"))
            continue
        t = e.get("t")
        if not _num(t):
            errors.append("%s:%d %s requires numeric t" % (where, lineno, kind))
            continue
        if ps["prev_t"] is not None and t + 1e-6 < ps["prev_t"]:
            errors.append("%s:%d clock moved backwards for pid %s" % (where, lineno, pid))
        ps["prev_t"] = t
        if ps["final_seen"] and kind != "program_end":
            errors.append("%s:%d %s after final for pid %s" % (where, lineno, kind, pid))
        step = e.get("step")
        if kind in ("req_start", "first_token", "req_end", "tool_start", "tool_end", "final"):
            if not _int(step) or step < 0:
                errors.append("%s:%d %s requires non-negative int step" % (where, lineno, kind))
                continue
        if kind == "req_start":
            if ps["tool_open"]:
                errors.append("%s:%d req_start with open tools pid=%s step=%d"
                              % (where, lineno, pid, step))
            if ps["req_steps"]:
                last = ps["req_steps"][-1]
                if step != last + 1:
                    errors.append("%s:%d req_start step %d not previous+1 (%d)"
                                  % (where, lineno, step, last))
                if ps["req_phase"].get(last) not in (3, 5):
                    errors.append("%s:%d req_start while previous step %d incomplete"
                                  % (where, lineno, last))
            if step in ps["req_seen"]:
                errors.append("%s:%d duplicate req_start pid=%s step=%d" % (where, lineno, pid, step))
            for k, cond in (("ctx", lambda v: _int(v) and v >= 0),
                            ("nblk", lambda v: _int(v) and v >= 0),
                            ("inf_s", lambda v: _num(v) and v >= 0)):
                _req(e, k, cond, "req_start field", errors, lineno, where)
            if "phase" in e and not (isinstance(e["phase"], str) and e["phase"]):
                errors.append("%s:%d req_start phase invalid" % (where, lineno))
            ps["req_seen"].add(step)
            ps["req_steps"].append(step)
            ps["req_phase"][step] = 1
            ps.setdefault("req_start_t", {})[step] = t
            ps.setdefault("req_inf_s", {})[step] = e.get("inf_s")
            ps["used_index"][step] = set()
        elif kind == "first_token":
            if ps["req_phase"].get(step) != 1:
                errors.append("%s:%d first_token out of order pid=%s step=%d"
                              % (where, lineno, pid, step))
            _req(e, "after_s", lambda v: _num(v) and v >= 0, "first_token after_s",
                 errors, lineno, where)
            _req(e, "first_token_source", lambda v: v == "synthetic",
                 "first_token_source=synthetic", errors, lineno, where)
            t_start = ps.get("req_start_t", {}).get(step)
            if _num(t_start) and _num(e.get("after_s")) \
                    and float(e["after_s"]) > (t - t_start) + 0.003 + 0.01 * float(e["after_s"]):
                errors.append("%s:%d first_token after_s=%.3f exceeds elapsed %.3f"
                              % (where, lineno, float(e["after_s"]), t - t_start))
            if run is not None and _num(e.get("after_s")) \
                    and _num(ps.get("req_inf_s", {}).get(step)) and _num(run.get("time_scale")):
                expected_ft = float(ps["req_inf_s"][step]) * 0.9 * float(run["time_scale"])
                if abs(float(e["after_s"]) - expected_ft) > 0.003 + 0.02 * expected_ft:
                    errors.append("%s:%d first_token after_s=%.3f != 0.9*inf_s*time_scale %.3f"
                                  % (where, lineno, float(e["after_s"]), expected_ft))
            ps.setdefault("ft_after", {})[step] = e.get("after_s")
            ps["req_phase"][step] = 2
        elif kind == "req_end":
            if ps["req_phase"].get(step) != 2:
                errors.append("%s:%d req_end out of order pid=%s step=%d"
                              % (where, lineno, pid, step))
            _req(e, "wall_s", lambda v: _num(v) and v >= 0, "req_end wall_s",
                 errors, lineno, where)
            if _num(ps.get("ft_after", {}).get(step)) and _num(e.get("wall_s")) \
                    and float(e["wall_s"]) + 0.003 + 0.01 * float(ps["ft_after"][step]) \
                    < float(ps["ft_after"][step]):
                errors.append("%s:%d req_end wall_s=%.3f < first_token after_s=%.3f"
                              % (where, lineno, float(e["wall_s"]), float(ps["ft_after"][step])))
            if run is not None and _num(e.get("wall_s")) \
                    and _num(ps.get("req_inf_s", {}).get(step)) and _num(run.get("time_scale")):
                expected = float(ps["req_inf_s"][step]) * float(run["time_scale"])
                if abs(float(e["wall_s"]) - expected) > 0.003 + 0.02 * expected:
                    errors.append("%s:%d req_end wall_s=%.3f != inf_s*time_scale %.3f"
                                  % (where, lineno, float(e["wall_s"]), expected))
            ps["req_phase"][step] = 3
        elif kind == "tool_start":
            if ps["req_phase"].get(step) not in (3, 4, 5):
                errors.append("%s:%d tool_start out of order pid=%s step=%d"
                              % (where, lineno, pid, step))
            idx = e.get("tool_index")
            if not _int(idx) or idx < 0:
                errors.append("%s:%d tool_start requires non-negative int tool_index"
                              % (where, lineno))
                continue
            if idx in ps["used_index"].get(step, set()):
                errors.append("%s:%d duplicate tool_index pid=%s step=%d" % (where, lineno, pid, step))
            ps["used_index"].setdefault(step, set()).add(idx)
            if run is not None and len(ps["used_index"][step]) > int(run.get("max_tools_per_turn", 0) or 99):
                errors.append("%s:%d too many tools in step pid=%s step=%d"
                              % (where, lineno, pid, step))
            _req(e, "tool", lambda v: isinstance(v, str) and v, "tool_start tool",
                 errors, lineno, where)
            _req(e, "args", lambda v: isinstance(v, dict), "tool_start args",
                 errors, lineno, where)
            if idx in ps["tool_open"]:
                errors.append("%s:%d duplicate open tool_start pid=%s step=%d"
                              % (where, lineno, pid, step))
            ps["tool_open"][idx] = {"tool": e.get("tool"), "step": step, "t": t}
            ps["req_phase"][step] = 4
        elif kind == "tool_end":
            if ps["req_phase"].get(step) not in (4, 5):
                errors.append("%s:%d tool_end out of order pid=%s step=%d"
                              % (where, lineno, pid, step))
            idx = e.get("tool_index")
            if not _int(idx) or idx < 0:
                errors.append("%s:%d tool_end requires non-negative int tool_index"
                              % (where, lineno))
                continue
            for k, cond in (("tool", lambda v: isinstance(v, str) and v),
                            ("dur_model_s", lambda v: _num(v) and v >= 0),
                            ("wall_s", lambda v: _num(v) and v >= 0),
                            ("out_len", lambda v: _int(v) and v >= 0),
                            ("ok", lambda v: isinstance(v, bool)),
                            ("returncode", lambda v: _int(v))):
                _req(e, k, cond, "tool_end field", errors, lineno, where)
            if idx not in ps["tool_open"]:
                errors.append("%s:%d tool_end without tool_start pid=%s step=%d"
                              % (where, lineno, pid, step))
            else:
                if e.get("tool") != ps["tool_open"][idx]["tool"]:
                    errors.append("%s:%d tool_end tool mismatch pid=%s step=%d"
                                  % (where, lineno, pid, step))
                if run is not None and _num(e.get("wall_s")) and _num(e.get("dur_model_s")) \
                        and _num(run.get("time_scale")) and float(run["time_scale"]) > 0:
                    expected_wall = float(e["dur_model_s"]) * float(run["time_scale"])
                    if abs(float(e["wall_s"]) - expected_wall) > 0.05 + 0.05 * expected_wall:
                        errors.append("%s:%d tool_end wall_s=%.3f != dur_model_s*time_scale %.3f"
                                      % (where, lineno, float(e["wall_s"]), expected_wall))
                t_start = ps["tool_open"][idx].get("t")
                if _num(t_start) and _num(e.get("wall_s")) \
                        and float(e["wall_s"]) > (t - t_start) + 0.003 + 0.02 * float(e["wall_s"]):
                    errors.append("%s:%d tool_end wall_s=%.3f exceeds elapsed %.3f"
                                  % (where, lineno, float(e["wall_s"]), t - t_start))
                del ps["tool_open"][idx]
            if e.get("ok") is False and not (isinstance(e.get("failure_kind"), str)
                                             and e["failure_kind"]):
                errors.append("%s:%d tool_end ok=false requires non-empty failure_kind"
                              % (where, lineno))
            if e.get("ok") is True and e.get("failure_kind") not in (None, ""):
                errors.append("%s:%d tool_end ok=true but failure_kind=%r"
                              % (where, lineno, e.get("failure_kind")))
            if _int(e.get("returncode")) and e.get("ok") is not None:
                if bool(e["ok"]) != (e["returncode"] == 0):
                    errors.append("%s:%d tool_end ok=%r inconsistent with returncode=%d"
                                  % (where, lineno, e["ok"], e["returncode"]))
            ps["tool_count"] += 1
            ps["req_phase"][step] = 5
        elif kind == "final":
            if ps["tool_open"]:
                errors.append("%s:%d final with open tools pid=%s" % (where, lineno, pid))
            if ps["final_seen"]:
                errors.append("%s:%d duplicate final pid=%s" % (where, lineno, pid))
            if ps["req_phase"].get(step) != 3:
                errors.append("%s:%d final step %d has no completed request" % (where, lineno, step))
            for k, cond in (("executed_turns", lambda v: _int(v) and v >= 0),
                            ("target_turns", lambda v: _int(v) and v >= 0),
                            ("verified", lambda v: isinstance(v, bool)),
                            ("tool_calls_total", lambda v: _int(v) and v >= 0)):
                _req(e, k, cond, "final field", errors, lineno, where)
            if _int(e.get("executed_turns")) and e["executed_turns"] != len(ps["req_seen"]):
                errors.append("%s:%d final executed_turns=%d != requests=%d"
                              % (where, lineno, e["executed_turns"], len(ps["req_seen"])))
            if _int(e.get("tool_calls_total")) and e["tool_calls_total"] != ps["tool_count"]:
                errors.append("%s:%d final tool_calls_total=%d != tool_end count=%d"
                              % (where, lineno, e["tool_calls_total"], ps["tool_count"]))
            if run is not None and _int(e.get("target_turns")):
                if _int(run.get("turns")) and not (1 <= e["target_turns"] <= run["turns"]):
                    errors.append("%s:%d final target_turns=%d outside [1, run.turns=%d]"
                                  % (where, lineno, e["target_turns"], run["turns"]))
                if _int(run.get("min_turns")) and e["target_turns"] < run["min_turns"]:
                    errors.append("%s:%d final target_turns=%d < run.min_turns=%d"
                                  % (where, lineno, e["target_turns"], run["min_turns"]))
            ps["final_seen"] = True
            ps["final_step"] = step
            ps["final"] = e
        elif kind == "program_end":
            if ps["program_end_seen"]:
                errors.append("%s:%d duplicate program_end pid=%s" % (where, lineno, pid))
            ps["program_end_seen"] = True
            ps["program_end"] = e
            _req(e, "ctx", lambda v: _int(v) and v >= 0, "program_end ctx",
                 errors, lineno, where)
            _req(e, "executed_turns", lambda v: _int(v) and v >= 0,
                 "program_end executed_turns", errors, lineno, where)
            _req(e, "end_reason", lambda v: v in ("final", "max_turns"),
                 "program_end end_reason", errors, lineno, where)
            if ps["tool_open"]:
                errors.append("%s:%d program_end with open tools pid=%s" % (where, lineno, pid))
            for stp, ph in ps["req_phase"].items():
                if ph not in (3, 5):
                    errors.append("%s:%d program_end step %s phase %s incomplete"
                                  % (where, lineno, stp, ph))
            if _int(e.get("executed_turns")):
                if e["executed_turns"] != len(ps["req_seen"]):
                    errors.append("%s:%d program_end executed_turns=%d != requests=%d"
                                  % (where, lineno, e["executed_turns"], len(ps["req_seen"])))
                if e.get("end_reason") == "final" and not ps["final_seen"]:
                    errors.append("%s:%d program_end end_reason=final without final event pid=%s"
                                  % (where, lineno, pid))
                if e.get("end_reason") == "max_turns" and not ps["final_seen"]:
                    pass
            if ps["final"] is not None:
                if _int(e.get("tool_calls_total")) and e["tool_calls_total"] != ps["tool_count"]:
                    errors.append("%s:%d program_end tool_calls_total=%d != tool_end count=%d"
                                  % (where, lineno, e["tool_calls_total"], ps["tool_count"]))
                if e.get("verified") is not None \
                        and bool(e.get("verified")) != bool(ps["final"].get("verified")):
                    errors.append("%s:%d program_end verified=%r != final verified=%r"
                                  % (where, lineno, e.get("verified"), ps["final"].get("verified")))
            max_pause = max(ps.get("pause_windows") or [0.0])
            if max_pause and _num(e.get("t")) and e["t"] + 0.003 < max_pause:
                errors.append("%s:%d pause to=%.3f exceeds program_end t=%.3f"
                              % (where, lineno, max_pause, e["t"]))
    expected = {}
    if run is not None:
        prof = run.get("profiles")
        if isinstance(prof, list) and prof:
            for p in prof:
                if isinstance(p, dict) and isinstance(p.get("pid"), str) \
                        and _int(p.get("turns")):
                    expected[p["pid"]] = p["turns"]
        elif _int(run.get("programs")) and _int(run.get("turns")):
            expected = {"p%d" % i: run["turns"] for i in range(run["programs"])}
    if expected:
        total_req = 0
        for pid, turns in expected.items():
            ps = st.get(pid)
            if ps is None or ps["program_end"] is None:
                errors.append("multi-agentic: expected pid %s missing program_end" % pid)
                continue
            pe = ps["program_end"]
            nreq = len(ps["req_seen"])
            total_req += nreq
            if nreq > turns:
                errors.append("multi-agentic: pid %s has %d requests > max_turns=%d"
                              % (pid, nreq, turns))
            if ps["final_seen"] and ps["final_step"] != nreq - 1:
                errors.append("multi-agentic: pid %s final is not last request" % pid)
            if pe.get("end_reason") == "max_turns" and nreq != turns:
                errors.append("multi-agentic: pid %s end_reason=max_turns but requests %d != %d"
                              % (pid, nreq, turns))
            if ps["final_seen"] and pe.get("end_reason") != "final":
                errors.append("multi-agentic: pid %s final event but end_reason=%r"
                              % (pid, pe.get("end_reason")))
        for pid in st:
            if pid not in expected:
                errors.append("multi-agentic: unexpected pid %s" % pid)
        if _int(run.get("programs")) and len(expected) != run["programs"]:
            errors.append("multi-agentic: profiles count != run programs")
        if summary is not None and _num(summary.get("wall_s")):
            pass
    if run is None:
        errors.append("multi-agentic: missing run event")
    if not summary_seen:
        errors.append("multi-agentic: missing summary event")
    return counts


def _loop_counts_and_checks(events, errors, warnings, allow_legacy=False):
    run = None
    st = {}
    seen_non_run = False
    counts = {"req": 0, "tool": 0, "req_error": 0, "protocol_error": 0}
    for lineno, e in enumerate(events, 1):
        where = "loop"
        if not isinstance(e, dict):
            errors.append("%s:%d event is not an object" % (where, lineno))
            continue
        _validate_schema_field(e, errors, warnings, lineno, where, allow_legacy)
        if "clock" not in e:
            msg = "%s:%d missing clock" % (where, lineno)
            (warnings if allow_legacy else errors).append(msg)
        elif e.get("clock") != LOOP_CLOCK:
            errors.append("%s:%d clock=%r (expected %r)"
                          % (where, lineno, e.get("clock"), LOOP_CLOCK))
        typ = e.get("type")
        if not isinstance(typ, str):
            errors.append("%s:%d missing type" % (where, lineno))
            continue
        if typ not in LOOP_TYPES:
            msg = "%s:%d unknown type %r" % (where, lineno, typ)
            (warnings if allow_legacy else errors).append(msg)
            continue
        pid = e.get("pid")
        if not isinstance(pid, str) or not pid:
            errors.append("%s:%d %s requires non-empty pid" % (where, lineno, typ))
            continue
        if typ in ("req", "tool", "req_error", "protocol_error"):
            counts[typ] = counts.get(typ, 0) + 1
        if typ == "run":
            if run is not None:
                errors.append("%s:%d duplicate run event" % (where, lineno))
            if seen_non_run:
                errors.append("%s:%d run event must be first" % (where, lineno))
            run = e
            for k, cond in (("run_id", lambda v: isinstance(v, str) and v),
                            ("program_id", lambda v: isinstance(v, str) and v),
                            ("seed", lambda v: _int(v)),
                            ("model", lambda v: isinstance(v, str) and v),
                            ("max_steps", lambda v: _int(v) and v >= 0),
                            ("time_scale", lambda v: _num(v) and v >= 0),
                            ("mock", lambda v: isinstance(v, bool)),
                            ("tool_time_model", lambda v: isinstance(v, str) and v)):
                _req(e, k, cond, "run field", errors, lineno, where)
            if e.get("fake_tools") is False:
                errors.append("%s:%d run declares fake_tools=false" % (where, lineno))
            if e.get("fake_tools") is not True:
                msg = "%s:%d run missing fake_tools=true" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            if e.get("tool_backend") != "fake_catalog":
                msg = "%s:%d run tool_backend must be fake_catalog (got %r)" % (
                    where, lineno, e.get("tool_backend"))
                (warnings if allow_legacy else errors).append(msg)
            continue
        seen_non_run = True
        ps = _pid_state(st, pid)
        if ps.get("summary_seen"):
            errors.append("%s:%d %s after summary for pid %s" % (where, lineno, typ, pid))
        if typ == "summary":
            if ps.get("summary_seen"):
                errors.append("%s:%d duplicate summary for pid %s" % (where, lineno, pid))
            ps["summary_seen"] = True
            for k in ("n_req", "n_tool", "n_req_error", "n_protocol_error", "n_final"):
                _req(e, k, lambda v: _int(v) and v >= 0, "summary field", errors, lineno, where)
            _req(e, "realized", lambda v: isinstance(v, dict), "summary realized", errors, lineno, where)
            _req(e, "status", lambda v: v in ("completed", "req_error", "truncated",
                                              "protocol_errors", "incomplete"),
                 "summary status", errors, lineno, where)
            _req(e, "ended_by", lambda v: v in ("final", "max_steps", "req_error",
                                                "protocol_errors", "truncated", "incomplete"),
                 "summary ended_by", errors, lineno, where)
            _req(e, "n_attempts", lambda v: _int(v) and v >= 0, "summary n_attempts",
                 errors, lineno, where)
            if "n_truncated" in e and not (_int(e.get("n_truncated")) and e["n_truncated"] >= 0):
                errors.append("%s:%d summary n_truncated invalid: %r" % (where, lineno, e.get("n_truncated")))
            if _int(e.get("n_tool")) and isinstance(e.get("realized"), dict) \
                    and _int(e["realized"].get("n")) \
                    and e["n_tool"] != e["realized"]["n"]:
                errors.append("%s:%d summary n_tool=%r != realized.n=%r"
                              % (where, lineno, e["n_tool"], e["realized"]["n"]))
            if e.get("status") == "completed" and not (_int(e.get("n_final")) and e["n_final"] > 0):
                errors.append("%s:%d summary status=completed requires n_final>=1" % (where, lineno))
            if e.get("status") == "req_error" and not (_int(e.get("n_req_error")) and e["n_req_error"] > 0):
                errors.append("%s:%d summary status=req_error requires n_req_error>=1" % (where, lineno))
            if e.get("status") == "protocol_errors" and not (
                    _int(e.get("n_protocol_error")) and e["n_protocol_error"] > 0):
                errors.append("%s:%d summary status=protocol_errors requires n_protocol_error>=1"
                              % (where, lineno))
            if e.get("status") == "truncated" and not (
                    _int(e.get("n_truncated")) and e["n_truncated"] > 0):
                errors.append("%s:%d summary status=truncated requires n_truncated>=1"
                              % (where, lineno))
            if e.get("status") == "incomplete" and _int(e.get("n_final")) and e["n_final"] > 0:
                errors.append("%s:%d summary status=incomplete must have n_final=0" % (where, lineno))
            status, ended_by = e.get("status"), e.get("ended_by")
            if status == "completed" and ended_by != "final":
                errors.append("%s:%d summary completed requires ended_by=final (got %r)"
                              % (where, lineno, ended_by))
            if status == "req_error" and ended_by != "req_error":
                errors.append("%s:%d summary req_error requires ended_by=req_error (got %r)"
                              % (where, lineno, ended_by))
            if status == "truncated" and ended_by != "truncated":
                errors.append("%s:%d summary truncated requires ended_by=truncated (got %r)"
                              % (where, lineno, ended_by))
            if status == "protocol_errors" and ended_by not in (
                    "protocol_errors", "max_steps", "incomplete"):
                errors.append("%s:%d summary protocol_errors requires ended_by=protocol_errors (got %r)"
                              % (where, lineno, ended_by))
            if status == "incomplete" and ended_by not in ("max_steps", "incomplete"):
                errors.append("%s:%d summary incomplete requires ended_by=max_steps/incomplete (got %r)"
                              % (where, lineno, ended_by))
            # n_final_early counts rejected early final replies and is
            # independent of n_final (a run can reject several finals before
            # accepting one, or reject them until the step budget runs out).
            for k in ("min_requests", "min_tools"):
                if k in e and e[k] is not None and not (_int(e[k]) and e[k] >= 0):
                    errors.append("%s:%d summary %s invalid: %r" % (where, lineno, k, e[k]))
            # per-run counts are verified at the end when run is known
            ps["summary"] = e
            continue
        if typ == "pause":
            _req(e, "from", lambda v: _num(v), "pause from", errors, lineno, where)
            if e.get("to") is not None:
                _req(e, "to", lambda v: _num(v) and _num(e.get("from")) and v >= e["from"],
                     "pause to>=from", errors, lineno, where)
            if "applied" in e and e.get("applied") is not False:
                errors.append("%s:%d loop pause must be record-only (applied=false)" % (where, lineno))
            if "mode" in e and e.get("mode") not in (None, "record-only"):
                errors.append("%s:%d loop pause mode must be record-only" % (where, lineno))
            if "applied" not in e or "mode" not in e:
                msg = "%s:%d loop pause missing applied=false/mode=record-only" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            continue
        if "t" in e:
            if not _num(e.get("t")):
                errors.append("%s:%d %s t invalid: %r" % (where, lineno, typ, e.get("t")))
            else:
                if ps["prev_t"] is not None and float(e["t"]) + 1e-3 < ps["prev_t"]:
                    errors.append("%s:%d clock moved backwards for pid %s: %.3f < %.3f"
                                  % (where, lineno, pid, float(e["t"]), ps["prev_t"]))
                ps["prev_t"] = float(e["t"])
        if typ in ("req", "tool"):
            if "t" not in e:
                errors.append("%s:%d %s missing t" % (where, lineno, typ))
        if typ == "req":
            _req(e, "step", lambda v: _int(v) and v >= 0, "req step", errors, lineno, where)
            _req(e, "t_start", lambda v: _num(v), "req t_start", errors, lineno, where)
            _req(e, "t_end", lambda v: _num(v), "req t_end", errors, lineno, where)
            if _num(e.get("t_start")) and _num(e.get("t_end")) and e["t_end"] + 1e-6 < e["t_start"]:
                errors.append("%s:%d req t_end < t_start" % (where, lineno))
            _req(e, "dur_s", lambda v: _num(v) and v >= 0, "req dur_s", errors, lineno, where)
            if _num(e.get("t_start")) and _num(e.get("t_end")) and _num(e.get("dur_s")) \
                    and abs(float(e["dur_s"]) - (float(e["t_end"]) - float(e["t_start"]))) > 0.01:
                errors.append("%s:%d req dur_s=%.3f != t_end-t_start=%.3f"
                              % (where, lineno, float(e["dur_s"]),
                                 float(e["t_end"]) - float(e["t_start"])))
            _req(e, "first_token", lambda v: v is None or _num(v), "req first_token", errors, lineno, where)
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                if k in e and e[k] is not None and not (_int(e[k]) and e[k] >= 0):
                    errors.append("%s:%d req %s invalid: %r" % (where, lineno, k, e[k]))
            if "stream" not in e:
                msg = "%s:%d req missing stream bool" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            elif not isinstance(e["stream"], bool):
                errors.append("%s:%d req stream must be bool" % (where, lineno))
            mock_flag = bool(run.get("mock")) if isinstance(run, dict) else None
            streamed = bool(e.get("stream", (not mock_flag) if mock_flag is not None else True))
            if mock_flag is True and streamed:
                errors.append("%s:%d mock req must use stream=false" % (where, lineno))
            if mock_flag is None and "stream" not in e:
                errors.append("%s:%d req stream missing before run event" % (where, lineno))
            ft = e.get("first_token")
            if streamed and mock_flag is False:
                if ft is None:
                    errors.append("%s:%d streaming req has null first_token" % (where, lineno))
                elif _num(e.get("t_start")) and _num(e.get("t_end")) \
                        and not (e["t_start"] - 0.01 <= ft <= e["t_end"] + 0.01):
                    errors.append("%s:%d first_token %.3f outside [t_start, t_end]" % (where, lineno, ft))
                if _num(e.get("t_start")) and _num(ft):
                    ttft = e.get("ttft_s")
                    if not (_num(ttft) and ttft >= 0):
                        errors.append("%s:%d streaming req missing/invalid ttft_s: %r"
                                      % (where, lineno, ttft))
                    elif abs(float(ttft) - (float(ft) - float(e["t_start"]))) > 0.01:
                        errors.append("%s:%d ttft_s=%.3f != first_token-t_start=%.3f"
                                      % (where, lineno, float(ttft),
                                         float(ft) - float(e["t_start"])))
            else:
                if "ttft_s" in e and e.get("ttft_s") is not None:
                    errors.append("%s:%d non-stream/mock req must have ttft_s=null (got %r)"
                                  % (where, lineno, e.get("ttft_s")))
            if not streamed and ft is None:
                if "first_token" not in e:
                    warnings.append("%s:%d non-streaming req missing first_token=null" % (where, lineno))
            elif not streamed and ft is not None:
                errors.append("%s:%d non-streaming req must have first_token=null" % (where, lineno))
            if mock_flag is True and ft is not None:
                errors.append("%s:%d mock req must have first_token=null (got %r)"
                              % (where, lineno, ft))
            src = e.get("first_token_source")
            if src is not None:
                if mock_flag is True and src != "none-mock":
                    errors.append("%s:%d mock req first_token_source must be 'none-mock' (got %r)"
                                  % (where, lineno, src))
                if mock_flag is False and streamed and src != "stream-delta":
                    errors.append("%s:%d streamed req first_token_source must be 'stream-delta'"
                                  % (where, lineno))
                if mock_flag is False and not streamed and src not in (None, "none-nonstream"):
                    errors.append("%s:%d non-streamed real req first_token_source must be 'none-nonstream' (got %r)"
                                  % (where, lineno, src))
                if not streamed and src == "stream-delta":
                    errors.append("%s:%d non-streamed req cannot have stream-delta first_token"
                                  % (where, lineno))
            elif not allow_legacy:
                errors.append("%s:%d req missing first_token_source" % (where, lineno))
            if _int(e.get("prompt_tokens")) and _int(e.get("cached_tokens")) \
                    and e["cached_tokens"] > e["prompt_tokens"]:
                errors.append("%s:%d cached_tokens=%d > prompt_tokens=%d"
                              % (where, lineno, e["cached_tokens"], e["prompt_tokens"]))
            if isinstance(e.get("step"), int):
                if ps["req_steps"] and e["step"] <= ps["req_steps"][-1]:
                    errors.append("%s:%d req step not increasing for pid %s" % (where, lineno, pid))
                ps["req_steps"].append(e["step"])
                ps["req_seen"].add(e["step"])
                ps["req_time"][e["step"]] = (_num(e.get("t_end")) and e["t_end"]) or None
                ps["n_req"] += 1
            continue
        if typ == "tool":
            _req(e, "step", lambda v: _int(v) and v >= 0, "tool step", errors, lineno, where)
            _req(e, "tool", lambda v: isinstance(v, str) and v, "tool tool", errors, lineno, where)
            _req(e, "t_start", lambda v: _num(v), "tool t_start", errors, lineno, where)
            _req(e, "t_end", lambda v: _num(v), "tool t_end", errors, lineno, where)
            if _num(e.get("t_start")) and _num(e.get("t_end")) and e["t_end"] + 1e-6 < e["t_start"]:
                errors.append("%s:%d tool t_end < t_start" % (where, lineno))
            for k in ("dur_model_s", "dur_actual_s"):
                _req(e, k, lambda v: _num(v) and v >= 0, "tool " + k, errors, lineno, where)
            _req(e, "failed", lambda v: isinstance(v, bool), "tool failed", errors, lineno, where)
            if "ctx_tokens" in e and e["ctx_tokens"] is not None and not (_int(e["ctx_tokens"]) and e["ctx_tokens"] >= 0):
                errors.append("%s:%d tool ctx_tokens invalid: %r" % (where, lineno, e["ctx_tokens"]))
            if "args" not in e:
                msg = "%s:%d tool missing args (details not recorded)" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            elif not isinstance(e["args"], dict):
                errors.append("%s:%d tool args must be an object" % (where, lineno))
            if "fake_tool" in e and e["fake_tool"] is not True:
                errors.append("%s:%d tool fake_tool must be true" % (where, lineno))
            elif "fake_tool" not in e:
                msg = "%s:%d tool missing fake_tool marker" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            if "tool_backend" in e and e["tool_backend"] != "fake_catalog":
                errors.append("%s:%d tool_backend must be fake_catalog" % (where, lineno))
            elif "tool_backend" not in e:
                msg = "%s:%d tool missing tool_backend marker" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            if "out_chars" in e and not (_int(e["out_chars"]) and e["out_chars"] >= 0):
                errors.append("%s:%d tool out_chars invalid" % (where, lineno))
            elif "out_chars" not in e:
                msg = "%s:%d tool missing out_chars" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            if "out_sha256" in e and not (isinstance(e["out_sha256"], str) and len(e["out_sha256"]) == 64):
                errors.append("%s:%d tool out_sha256 invalid" % (where, lineno))
            elif "out_sha256" not in e:
                msg = "%s:%d tool missing out_sha256" % (where, lineno)
                (warnings if allow_legacy else errors).append(msg)
            step = e.get("step")
            if _int(step):
                if step not in ps["req_seen"]:
                    errors.append("%s:%d tool without req at pid %s step %d" % (where, lineno, pid, step))
                rt = ps["req_time"].get(step)
                if rt is not None and _num(e.get("t_start")) and e["t_start"] + 0.01 < rt:
                    errors.append("%s:%d tool starts before req end (pid %s step %d)"
                                  % (where, lineno, pid, step))
                if step in ps["tool_steps"]:
                    errors.append("%s:%d duplicate tool step pid %s step %d" % (where, lineno, pid, step))
                ps["tool_steps"].add(step)
                ps["n_tool"] += 1
            if _num(e.get("t_start")) and _num(e.get("t_end")) and _num(e.get("dur_actual_s")) \
                    and abs(float(e["dur_actual_s"]) - (float(e["t_end"]) - float(e["t_start"]))) > 0.01:
                errors.append("%s:%d tool dur_actual_s=%.3f != t_end-t_start=%.3f"
                              % (where, lineno, float(e["dur_actual_s"]),
                                 float(e["t_end"]) - float(e["t_start"])))
            if run is not None and run.get("mock") is False and _num(run.get("time_scale")) \
                    and _num(e.get("dur_model_s")) and _num(e.get("dur_actual_s")):
                expected = float(e["dur_model_s"]) * float(run["time_scale"])
                # Real sleeps overshoot the requested duration by scheduler jitter;
                # at small time_scale a 0.01 s tolerance is below one tick.
                if abs(float(e["dur_actual_s"]) - expected) > 0.05 + 0.05 * expected:
                    errors.append("%s:%d tool dur_actual_s=%.3f != dur_model_s*time_scale %.3f"
                                  % (where, lineno, float(e["dur_actual_s"]), expected))
            continue
        if typ == "req_error":
            _req(e, "step", lambda v: _int(v) and v >= 0, "req_error step", errors, lineno, where)
            _req(e, "attempts", lambda v: _int(v) and v >= 1, "req_error attempts", errors, lineno, where)
            if "err" not in e:
                errors.append("%s:%d req_error missing err" % (where, lineno))
            elif e.get("err") is not None and not (isinstance(e.get("err"), str) and e.get("err")):
                errors.append("%s:%d req_error err invalid: %r" % (where, lineno, e.get("err")))
            if "request_id" in e and not (isinstance(e.get("request_id"), str) and e.get("request_id")):
                errors.append("%s:%d req_error request_id invalid" % (where, lineno))
            _req(e, "t_start", lambda v: _num(v), "req_error t_start", errors, lineno, where)
            _req(e, "t_end", lambda v: _num(v), "req_error t_end", errors, lineno, where)
            if _num(e.get("t_start")) and _num(e.get("t_end")) and e["t_end"] + 1e-6 < e["t_start"]:
                errors.append("%s:%d req_error t_end < t_start" % (where, lineno))
            if _int(e.get("step")):
                ps["n_req_error"] += 1
            continue
        if typ == "protocol_error":
            _req(e, "step", lambda v: _int(v) and v >= 0, "protocol_error step", errors, lineno, where)
            _req(e, "reason", lambda v: isinstance(v, str) and v, "protocol_error reason",
                 errors, lineno, where)
            if "raw" in e and not isinstance(e.get("raw"), str):
                errors.append("%s:%d protocol_error raw must be string" % (where, lineno))
            if "truncated" in e and not isinstance(e.get("truncated"), bool):
                errors.append("%s:%d protocol_error truncated must be bool" % (where, lineno))
            if _int(e.get("step")):
                ps["n_protocol_error"] += 1
                if e.get("truncated") is True:
                    ps["n_truncated"] += 1
            continue
        if typ == "retry":
            _req(e, "step", lambda v: _int(v) and v >= 0, "retry step", errors, lineno, where)
            _req(e, "attempt", lambda v: _int(v) and v >= 1, "retry attempt", errors, lineno, where)
            if "request_id" in e and not (isinstance(e.get("request_id"), str) and e.get("request_id")):
                errors.append("%s:%d retry request_id invalid" % (where, lineno))
            if "delay_s" in e and not (_num(e.get("delay_s")) and e["delay_s"] >= 0):
                errors.append("%s:%d retry delay_s invalid: %r" % (where, lineno, e.get("delay_s")))
            if "err" not in e:
                errors.append("%s:%d retry missing err" % (where, lineno))
            ps["n_retry"] = ps.get("n_retry", 0) + 1
            continue
        if typ == "final":
            _req(e, "step", lambda v: _int(v) and v >= 0, "final step", errors, lineno, where)
            _req(e, "text", lambda v: isinstance(v, str), "final text", errors, lineno, where)
            if _int(e.get("step")):
                ps["n_final"] = ps.get("n_final", 0) + 1
            continue
        if typ == "final_early":
            _req(e, "step", lambda v: _int(v) and v >= 0, "final_early step", errors, lineno, where)
            _req(e, "text", lambda v: isinstance(v, str), "final_early text", errors, lineno, where)
            _req(e, "reason", lambda v: isinstance(v, str) and v, "final_early reason",
                 errors, lineno, where)
            for k in ("n_req_so_far", "n_tool_so_far", "min_requests", "min_tools"):
                _req(e, k, lambda v: _int(v) and v >= 0, "final_early %s" % k,
                     errors, lineno, where)
            if _int(e.get("step")):
                ps["n_final_early"] = ps.get("n_final_early", 0) + 1
            continue
        if typ == "empty_retry":
            _req(e, "step", lambda v: _int(v) and v >= 0, "empty_retry step", errors, lineno, where)
            _req(e, "reason", lambda v: isinstance(v, str) and v, "empty_retry reason",
                 errors, lineno, where)
            continue
        if typ == "args_coerced":
            _req(e, "step", lambda v: _int(v) and v >= 0, "args_coerced step", errors, lineno, where)
            _req(e, "tool", lambda v: isinstance(v, str) and v, "args_coerced tool", errors, lineno, where)
            _req(e, "raw", lambda v: isinstance(v, str), "args_coerced raw", errors, lineno, where)
            continue
        if typ in ("eta_pre", "eta_q"):
            _req(e, "step", lambda v: _int(v) and v >= 0, "%s step" % typ, errors, lineno, where)
            _req(e, "tool", lambda v: isinstance(v, str) and v, "%s tool" % typ, errors, lineno, where)
            for k in ("eta_q10", "eta_q50", "eta_q90", "eta_s"):
                _req(e, k, lambda v: _num(v) and v >= 0, "%s %s" % (typ, k), errors, lineno, where)
            continue
        if typ == "release":
            _req(e, "ok", lambda v: isinstance(v, bool), "release ok", errors, lineno, where)
            if "err" not in e:
                errors.append("%s:%d release missing err" % (where, lineno))
            continue
    # Summary counters per pid / run
    for pid, ps in st.items():
        n_req = ps["n_req"] + ps["n_req_error"]  # req_error also increments harness n_req
        summ = ps.get("summary")
        if summ is not None:
            if _int(summ.get("n_req")) and summ["n_req"] != n_req:
                errors.append("loop: pid %s summary n_req=%r but req+req_error=%d"
                              % (pid, summ.get("n_req"), n_req))
            if _int(summ.get("n_tool")) and summ["n_tool"] != ps["n_tool"]:
                errors.append("loop: pid %s summary n_tool=%r but tool events=%d"
                              % (pid, summ.get("n_tool"), ps["n_tool"]))
            if _int(summ.get("n_req_error")) and summ["n_req_error"] != ps["n_req_error"]:
                errors.append("loop: pid %s summary n_req_error=%r but req_error events=%d"
                              % (pid, summ.get("n_req_error"), ps["n_req_error"]))
            if _int(summ.get("n_protocol_error")) and summ["n_protocol_error"] != ps["n_protocol_error"]:
                errors.append("loop: pid %s summary n_protocol_error=%r but protocol_error events=%d"
                              % (pid, summ.get("n_protocol_error"), ps["n_protocol_error"]))
            if _int(summ.get("n_final")) and summ["n_final"] != ps.get("n_final", 0):
                errors.append("loop: pid %s summary n_final=%r but final events=%d"
                              % (pid, summ["n_final"], ps.get("n_final", 0)))
            if _int(summ.get("n_final_early")) and summ["n_final_early"] != ps.get("n_final_early", 0):
                errors.append("loop: pid %s summary n_final_early=%r but final_early events=%d"
                              % (pid, summ["n_final_early"], ps.get("n_final_early", 0)))
            if summ.get("status") == "completed" and not ps.get("n_final", 0):
                errors.append("loop: pid %s status=completed without final event" % pid)
            if _int(summ.get("n_truncated")):
                if summ["n_truncated"] != ps.get("n_truncated", 0):
                    errors.append("loop: pid %s summary n_truncated=%r but truncated protocol_error events=%d"
                                  % (pid, summ["n_truncated"], ps.get("n_truncated", 0)))
            if _int(summ.get("n_attempts")) and _int(summ.get("n_req")):
                min_attempts = summ["n_req"] + ps.get("n_retry", 0)
                if summ["n_attempts"] < min_attempts:
                    errors.append("loop: pid %s summary n_attempts=%r < n_req+retries=%d"
                                  % (pid, summ["n_attempts"], min_attempts))
            if _int(summ.get("n_req")) and _int(summ.get("n_tool")) and summ["n_tool"] > summ["n_req"]:
                errors.append("loop: pid %s summary n_tool=%d > n_req=%d"
                              % (pid, summ["n_tool"], summ["n_req"]))
            if summ.get("status") == "truncated" and not ps.get("n_truncated", 0):
                errors.append("loop: pid %s status=truncated without truncated protocol_error" % pid)
            if isinstance(run, dict) and _int(run.get("max_steps")) and _int(summ.get("n_req")) \
                    and summ["n_req"] > run["max_steps"]:
                errors.append("loop: pid %s summary n_req=%d > max_steps=%d"
                              % (pid, summ["n_req"], run["max_steps"]))
        elif ps["n_req"] or ps["n_tool"] or ps["n_req_error"] or ps["n_protocol_error"]:
            errors.append("loop: pid %s has no summary event" % pid)
    if run is None:
        errors.append("loop: missing run event")
    return counts


def validate_events(events, source=None, allow_legacy=False):
    """Return {'errors': [...], 'warnings': [...], 'source': ...} for raw events."""
    errors, warnings = [], []
    clean = []
    for i, e in enumerate(events, 1):
        if isinstance(e, dict):
            clean.append(e)
        else:
            errors.append("event %d is not an object" % i)
    events = clean
    if source is None:
        for e in events:
            if isinstance(e, dict) and "kind" in e:
                source = "multi"
                break
            if isinstance(e, dict) and "type" in e:
                source = "loop"
                break
    if source == "multi":
        _validate_multi(events, errors, warnings, allow_legacy=allow_legacy)
    elif source == "loop":
        _loop_counts_and_checks(events, errors, warnings, allow_legacy=allow_legacy)
    else:
        errors.append("cannot detect source schema (no kind/type field)")
    return {"source": source, "errors": errors, "warnings": warnings,
            "events": len(events), "schema": SCHEMA_VERSION}


def load_jsonl(path):
    events, bad = [], []
    try:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except ValueError as e:
                    bad.append("%s:%d bad json: %s" % (path, i, e))
    except (OSError, UnicodeDecodeError) as e:
        bad.append("%s: cannot read: %s" % (path, e))
    return events, bad


def validate_file(path, allow_legacy=False):
    events, bad = load_jsonl(path)
    rep = validate_events(events, source=None, allow_legacy=allow_legacy)
    rep["errors"] = bad + rep["errors"]
    rep["path"] = path
    rep["ok"] = not rep["errors"]
    return rep


def validate_paths(paths, allow_legacy=False):
    files = []
    unmatched = []
    for pat in paths:
        matches = sorted(glob.glob(pat, recursive=True))
        if not matches and os.path.exists(pat):
            matches = [pat]
        matches = [m for m in matches if os.path.isfile(m)]
        if not matches:
            unmatched.append(pat)
        files.extend(matches)
    reports = [validate_file(p, allow_legacy=allow_legacy) for p in files]
    errors, warnings = [], []
    errors.extend("no files match pattern: %s" % p for p in unmatched)
    for r in reports:
        errors.extend("%s: %s" % (r["path"], x) for x in r["errors"])
        warnings.extend("%s: %s" % (r["path"], x) for x in r["warnings"])
    return {"schema": SCHEMA_VERSION, "ok": not errors, "files": reports,
            "errors": errors, "warnings": warnings}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate harness events against schema " + SCHEMA_VERSION)
    ap.add_argument("action", choices=["validate"])
    ap.add_argument("--events", nargs="+", required=True, help="files or globs")
    ap.add_argument("--json", action="store_true", help="print full JSON report")
    ap.add_argument("--allow-legacy-schema", action="store_true",
                    help="accept missing schema/unknown types/missing v3 markers as warnings")
    args = ap.parse_args(argv)
    rep = validate_paths(args.events, allow_legacy=args.allow_legacy_schema)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"schema": rep["schema"], "ok": rep["ok"],
                          "files": len(rep["files"]), "errors": len(rep["errors"]),
                          "warnings": len(rep["warnings"])}, ensure_ascii=False))
        for x in rep["errors"]:
            print("ERROR " + x)
        for x in rep["warnings"][:20]:
            print("WARN  " + x)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
