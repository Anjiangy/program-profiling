"""Human-friendly run summary and per-program review (P2).

    program-profiling report summary logs/benchmark/loop-natural-short
    program-profiling report view logs/benchmark/loop-natural-short --program p0
    program-profiling report view RUN --program p0 --full-text

The default output never prints full prompt/model/tool text; it shows counts,
time categories and abnormal-gap pointers.  ``--full-text`` explicitly opts in
to the stored transcript/tool outputs.
"""
import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter

_TIME_RE = re.compile(r"\bin\s+([0-9]+(?:\.[0-9]+)?)s\b")


def _load_events(path):
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _program_files(run_dir):
    files = {}
    for root, _dirs, names in os.walk(run_dir):
        for n in names:
            if n in ("events.jsonl", "transcript.jsonl", "tool_outputs.jsonl"):
                pid = os.path.basename(root)
                if root == os.path.abspath(run_dir):
                    pid = "_root"
                files.setdefault(pid, {})[n] = os.path.join(root, n)
    # A multi run stores one events.jsonl at run root; treat its per-pid events
    # as separate programs even though they share the file.
    root_ev = files.get("_root", {}).get("events.jsonl")
    if root_ev:
        evs = _load_events(root_ev)
        has_kind = any(("kind" in e) for e in evs)
        if has_kind:
            by_pid = {}
            for e in evs:
                pid = e.get("pid") or e.get("program_id")
                if not pid:
                    # run/summary and other run-level events have no pid;
                    # they must not be attributed to the first program.
                    continue
                pid = str(pid)
                by_pid.setdefault(pid, []).append(e)
            if by_pid:
                return by_pid
    out = {}
    for pid, fs in files.items():
        if "events.jsonl" in fs:
            out[pid] = _load_events(fs["events.jsonl"])
    if not out and root_ev:
        out["_root"] = _load_events(root_ev)
    return out


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _q(vals, p):
    if not vals:
        return None
    xs = sorted(float(v) for v in vals)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    f = k - lo
    return xs[lo] * (1 - f) + xs[hi] * f


def _fmt(v, nd=3):
    if v is None:
        return "—"
    try:
        return ("%." + str(nd) + "g") % float(v)
    except Exception:
        return str(v)


def _program_summary(pid, events, meta=None):
    reqs = [e for e in events if (e.get("kind") or e.get("type")) == "req"
            or (e.get("kind") == "req_end")]
    tools = [e for e in events if (e.get("kind") or e.get("type")) in ("tool", "tool_end")]
    summaries = [e for e in events if (e.get("kind") or e.get("type")) == "summary"]
    ends = [e for e in events if (e.get("kind") or e.get("type")) == "program_end"]
    status = "unknown"
    if summaries:
        status = summaries[-1].get("status") or "unknown"
    elif ends:
        end = ends[-1]
        status = end.get("status")
        if not status:
            reason = end.get("end_reason")
            if reason in (None, "", "final", "completed"):
                status = "completed"
            elif reason in ("req_error", "protocol_errors", "error", "failed"):
                status = str(reason)
            elif reason in ("max_turns", "truncated", "budget", "incomplete", "max_steps"):
                status = "incomplete"
            else:
                status = str(reason)
    # Multi events carry req_start/first_token/req_end triples and tool_start/end.
    if any(e.get("kind") == "req_start" for e in events):
        n_req = sum(1 for e in events if e.get("kind") == "req_start")
        n_tool = sum(1 for e in events if e.get("kind") == "tool_start")
    else:
        n_req = len(reqs)
        n_tool = len(tools)
    simulated = 0.0
    measured = 0.0
    text_s = []
    missing = Counter()
    null_by_design = Counter()
    for t in tools:
        dm = t.get("dur_model_s")
        da = t.get("dur_actual_s")
        if dm is None:
            missing["dur_model_s"] += 1
        else:
            simulated += float(dm)
        if da is None:
            missing["dur_actual_s"] += 1
        else:
            measured += float(da)
        # text-reported seconds in the fake output preview (loop events)
        if "out_preview" in t:
            m = _TIME_RE.search(str(t.get("out_preview") or ""))
            if m:
                text_s.append(float(m.group(1)))
    for r in reqs:
        if "first_token" not in r:
            missing["first_token"] += 1
        elif r.get("first_token") is None:
            null_by_design["first_token"] += 1
        if "ttft_s" not in r:
            missing["ttft_s"] += 1
        elif r.get("ttft_s") is None:
            null_by_design["ttft_s"] += 1
    # abnormal gaps between consecutive requests (or tool/reason boundaries)
    intervals = []
    prev_end = None
    for r in events:
        typ = r.get("kind") or r.get("type")
        if typ in ("req", "req_start"):
            t0 = r.get("t_start", r.get("t"))
            if prev_end is not None and t0 is not None:
                intervals.append((round(float(t0) - float(prev_end), 3),
                                  r.get("step")))
            if typ == "req" and r.get("t_end") is not None:
                prev_end = r.get("t_end")
            elif r.get("t") is not None:
                prev_end = r.get("t")
    return {
        "pid": pid, "status": status, "bucket": _bucket(status),
        "n_req": n_req, "n_tool": n_tool,
        "first_token": (summaries[-1].get("first_token_source")
                        if summaries else None),
        "n_final": (summaries[-1].get("n_final") if summaries else None),
        "min_requests": (summaries[-1].get("min_requests") if summaries else None),
        "min_tools": (summaries[-1].get("min_tools") if summaries else None),
        "simulated_s": round(simulated, 3),
        "measured_s": round(measured, 3),
        "text_s": {"n": len(text_s), "median": _q(text_s, 0.5),
                   "max": max(text_s) if text_s else None},
        "missing": dict(missing),
        "null_by_design": dict(null_by_design),
        "intervals": intervals,
        "meta_returncode": (meta or {}).get("returncode"),
        "meta_status": (meta or {}).get("status"),
    }


def _bucket(status):
    if status == "completed":
        return "completed"
    if status in ("req_error", "protocol_errors", "error", "failed"):
        return "error"
    return "incomplete"


def _abnormal(intervals, factor=3.0, min_gap=1.0):
    vals = [x[0] for x in intervals if x[0] is not None and x[0] >= 0]
    if not vals:
        return [], None
    med = statistics.median(vals)
    thr = max(float(min_gap), float(med) * float(factor))
    return [x for x in intervals if x[0] >= thr], thr


def summary_report(run_dir, gap_factor=3.0, min_gap_s=1.0):
    run_dir = os.path.abspath(run_dir)
    rj = _read_json(os.path.join(run_dir, "run.json"))
    progs_meta = {}
    for p in (rj.get("programs") if isinstance(rj.get("programs"), list) else []) or []:
        if isinstance(p, dict):
            pid = str(p.get("program_id") or p.get("pid") or p.get("program") or "?")
            progs_meta[pid] = p
    events_by_pid = _program_files(run_dir)
    rows = []
    for pid, events in sorted(events_by_pid.items()):
        rows.append(_program_summary(pid, events, progs_meta.get(pid)))
    bucket = Counter(r["bucket"] for r in rows)
    started = int(rj.get("programs_count") or len(rows) or
                  (rj.get("programs") if isinstance(rj.get("programs"), int) else 0))
    # If no run.json count is available, started = number of program event files.
    if not started:
        started = len(rows)
    all_tools = []
    for events in events_by_pid.values():
        for e in events:
            if (e.get("kind") or e.get("type")) in ("tool", "tool_end"):
                if e.get("dur_model_s") is not None:
                    all_tools.append(float(e["dur_model_s"]))
    launch = rj.get("launch_records") if isinstance(rj.get("launch_records"), list) else []
    plan = rj.get("arrival_plan")
    has_plan = isinstance(plan, dict) and plan.get("mode") is not None
    intervals = []
    per_program_arrival = {}
    for pid, events in sorted(events_by_pid.items()):
        reqs = sorted(
            (float(e["t_start"]), float(e["t_end"]))
            for e in events
            if (e.get("kind") or e.get("type")) in ("req", "request")
            and e.get("t_start") is not None and e.get("t_end") is not None
        )
        gaps = [max(0.0, reqs[i + 1][0] - reqs[i][1]) for i in range(len(reqs) - 1)]
        intervals.extend((a, b, pid) for a, b in reqs)
        per_program_arrival[pid] = {
            "requests": len(reqs),
            "first_request_t_start": reqs[0][0] if reqs else None,
            "wait_gap_count": len(gaps),
            "wait_gap_mean_s": round(statistics.mean(gaps), 3) if gaps else None,
            "wait_gap_max_s": round(max(gaps), 3) if gaps else None,
        }
    overlap = 0.0
    for i in range(len(intervals)):
        a, b, pa = intervals[i]
        for j in range(i + 1, len(intervals)):
            c, d, pb = intervals[j]
            if pa == pb:
                continue
            overlap += max(0.0, min(b, d) - max(a, c))
    edges = []
    for a, b, _ in intervals:
        edges.append((a, 1))
        edges.append((b, -1))
    cur = peak = 0
    for _, delta in sorted(edges, key=lambda x: (x[0], x[1])):
        cur += delta
        peak = max(peak, cur)
    first_req = min((v["first_request_t_start"] for v in per_program_arrival.values()
                     if v["first_request_t_start"] is not None), default=None)
    for v in per_program_arrival.values():
        if first_req is not None and v["first_request_t_start"] is not None:
            v["first_request_offset_s"] = round(v["first_request_t_start"] - first_req, 3)
        else:
            v["first_request_offset_s"] = None
    arrival = {
        "plan": plan,
        "launch_records": launch,
        "mean_launch_skew_s": (round(statistics.mean([float(x.get("launch_skew_s", 0.0)) for x in launch]), 3)
                               if (launch and has_plan) else None),
        "max_launch_skew_s": (round(max([abs(float(x.get("launch_skew_s", 0.0))) for x in launch]), 3)
                              if (launch and has_plan) else None),
        "mean_launch_offset_s": (round(statistics.mean([float(x.get("actual_start_s", 0.0)) for x in launch]), 3)
                                 if launch else None),
        "actual_offsets_s": [x.get("actual_start_s") for x in launch],
        "request_overlap_s": round(overlap, 3),
        "max_concurrent_requests": peak,
        "programs": per_program_arrival,
    }
    return {
        "schema": "harness-run-summary/v1",
        "run_dir": run_dir,
        "run_id": rj.get("run_id"),
        "engine": rj.get("engine"),
        "load": rj.get("load"),
        "seed": rj.get("seed"),
        "jobs": rj.get("jobs"),
        "config_fp": rj.get("config_fp"),
        "harness_version": rj.get("harness_version"),
        "returncode": rj.get("returncode"),
        "validation_ok": (rj.get("validation") or {}).get("ok")
        if isinstance(rj.get("validation"), dict) else rj.get("validation_ok"),
        "fidelity_verdict": (rj.get("fidelity") or {}).get("verdict")
        if isinstance(rj.get("fidelity"), dict) else rj.get("fidelity_verdict"),
        "started": started,
        "outcomes": {"completed": bucket.get("completed", 0),
                     "incomplete": bucket.get("incomplete", 0),
                     "error": bucket.get("error", 0)},
        "outcome_sum_matches_started": sum(bucket.values()) == started,
        "programs": rows,
        "tools": {"n": len(all_tools), "p50_s": _q(all_tools, 0.5),
                  "p90_s": _q(all_tools, 0.9)},
        "arrival": arrival,
        "abnormal_gaps": {r["pid"]: _abnormal(r["intervals"], gap_factor, min_gap_s)[0]
                          for r in rows if _abnormal(r["intervals"], gap_factor, min_gap_s)[0]},
        "gap_threshold_s": {r["pid"]: _abnormal(r["intervals"], gap_factor, min_gap_s)[1]
                            for r in rows if r["intervals"]},
    }


def render_summary(rep):
    L = ["# Run summary: %s" % (rep.get("run_id") or "?"), ""]
    L.append("- run_dir: `%s`" % rep["run_dir"])
    L.append("- engine: %s; load: %s; seed: %s; jobs: %s" % (
        rep.get("engine"), rep.get("load"), rep.get("seed"), rep.get("jobs")))
    L.append("- fingerprint: `%s`; harness_version: %s" % (
        rep.get("config_fp"), rep.get("harness_version")))
    L.append("- returncode: %s; validation_ok: %s; fidelity: %s" % (
        rep.get("returncode"), rep.get("validation_ok"), rep.get("fidelity_verdict")))
    L.append("- started: %s; completed: %s; incomplete(truncated): %s; error: %s; sum_ok: %s" % (
        rep["started"], rep["outcomes"]["completed"], rep["outcomes"]["incomplete"],
        rep["outcomes"]["error"], rep["outcome_sum_matches_started"]))
    L.append("- tool duration simulated: n=%s p50=%ss p90=%ss" % (
        rep["tools"]["n"], _fmt(rep["tools"]["p50_s"]), _fmt(rep["tools"]["p90_s"])))
    if rep.get("arrival") and rep["arrival"].get("launch_records"):
        a = rep["arrival"]
        L.append("- arrival: plan=%s; mean launch offset=%ss; mean launch skew=%ss; max launch skew=%ss" % (
            json.dumps(a.get("plan"), ensure_ascii=False),
            _fmt(a.get("mean_launch_offset_s")),
            _fmt(a.get("mean_launch_skew_s")), _fmt(a.get("max_launch_skew_s"))))
        L.append("- arrival overlap: request_overlap=%ss; max_concurrent_requests=%s" % (
            _fmt(a.get("request_overlap_s")), a.get("max_concurrent_requests")))
        for pid, pv in sorted((a.get("programs") or {}).items()):
            L.append("- arrival %s: first_request_offset=%ss; wait_gap_mean=%ss; wait_gap_max=%ss" % (
                pid, _fmt(pv.get("first_request_offset_s")), _fmt(pv.get("wait_gap_mean_s")),
                _fmt(pv.get("wait_gap_max_s"))))
    L.append("")
    L.append("| program | status | req | tool | simulated_s | measured_s | text_s | missing | null_by_design |")
    L.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for r in rep["programs"]:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        r["pid"], r["status"], r["n_req"], r["n_tool"], r["simulated_s"],
        r["measured_s"], (r["text_s"].get("n") if r["text_s"] else 0),
        json.dumps(r["missing"], ensure_ascii=False),
        json.dumps(r.get("null_by_design", {}), ensure_ascii=False)))
    if rep.get("abnormal_gaps"):
        L.append("")
        L.append("## Abnormal gaps")
        for pid, gaps in rep["abnormal_gaps"].items():
            thr = rep["gap_threshold_s"].get(pid)
            L.append("- %s (threshold %ss): %s" % (pid, _fmt(thr), json.dumps(gaps, ensure_ascii=False)))
    L.append("")
    L.append("Time categories: simulated_s = sampled dur_model_s; measured_s = measured dur_actual_s; "
             "text_s = seconds regex-parsed from stored fake tool preview; missing = absent fields; "
             "null_by_design = present but null (e.g. first_token/ttft_s in mock or non-streaming).")
    return "\n".join(L)


def view_report(run_dir, program=None, full_text=False, gap_factor=3.0, min_gap_s=1.0):
    events_by_pid = _program_files(os.path.abspath(run_dir))
    pid = program
    if pid is None:
        pid = sorted(events_by_pid)[0] if events_by_pid else None
    if pid is None or pid not in events_by_pid:
        raise SystemExit("[report] program not found: %s (available: %s)"
                         % (pid, ", ".join(sorted(events_by_pid))))
    events = events_by_pid[pid]
    summary = _program_summary(pid, events)
    gaps, thr = _abnormal(summary["intervals"], gap_factor, min_gap_s)
    rounds = []
    current = {"step": None, "req": None, "tools": [], "final": None, "gap": None}
    step_events = {}
    for e in events:
        typ = e.get("kind") or e.get("type")
        if typ in ("req", "req_start"):
            step_events.setdefault(e.get("step"), []).append(e)
        elif typ in ("tool", "tool_end"):
            step_events.setdefault(e.get("step"), []).append(e)
    gap_by_step = {g[1]: g[0] for g in gaps}
    for step in sorted(step_events, key=lambda x: (x is None, x if x is not None else -1)):
        evs = step_events[step]
        req = next((e for e in evs if (e.get("kind") or e.get("type")) in ("req", "req_start")), {})
        tools = [e for e in evs if (e.get("kind") or e.get("type")) in ("tool", "tool_end")]
        row = {
            "step": step,
            "gap_s": gap_by_step.get(step),
            "req": {"t_start": req.get("t_start", req.get("t")),
                    "t_end": req.get("t_end"), "dur_s": req.get("dur_s"),
                    "first_token": req.get("first_token"),
                    "prompt_tokens": req.get("prompt_tokens")},
            "tools": [{"tool": t.get("tool"), "dur_model_s": t.get("dur_model_s"),
                       "dur_actual_s": t.get("dur_actual_s"), "failed": t.get("failed"),
                       "out_chars": t.get("out_chars"), "phase": t.get("phase")}
                      for t in tools],
        }
        if not full_text:
            row["hidden_text"] = "tool/model text hidden; use --full-text to reveal"
        rounds.append(row)
    if full_text:
        tr = []
        tr_path = os.path.join(os.path.abspath(run_dir), pid, "transcript.jsonl")
        if not os.path.isfile(tr_path) and pid == "_root":
            tr_path = os.path.join(os.path.abspath(run_dir), "transcript.jsonl")
        tr = _load_events(tr_path)
        to = []
        to_path = os.path.join(os.path.abspath(run_dir), pid, "tool_outputs.jsonl")
        if os.path.isfile(to_path):
            to = _load_events(to_path)
        for r in rounds:
            for t in r["tools"]:
                matches = [x for x in to if x.get("step") == r["step"] and x.get("tool") == t["tool"]]
                t["output"] = matches[0].get("output") if matches else None
        for x in tr:
            step = x.get("step")
            for r in rounds:
                if r["step"] == step:
                    r["transcript"] = {"request": x.get("request"), "response": x.get("response"),
                                       "raw": x.get("response")}
    return {"schema": "harness-program-view/v1", "program": pid, "summary": summary,
            "gap_threshold_s": thr, "rounds": rounds, "full_text": bool(full_text),
            "hidden_text": not bool(full_text)}


def render_view(rep):
    s = rep["summary"]
    L = ["# Program %s" % rep["program"], ""]
    L.append("- status: %s; req=%s tool=%s" % (s["status"], s["n_req"], s["n_tool"]))
    L.append("- simulated_s=%s measured_s=%s text_s=%s missing=%s" % (
        s["simulated_s"], s["measured_s"], json.dumps(s["text_s"], ensure_ascii=False),
        json.dumps(s["missing"], ensure_ascii=False)))
    L.append("- gap threshold=%ss; full_text=%s" % (_fmt(rep["gap_threshold_s"]), rep["full_text"]))
    L.append("")
    for r in rep["rounds"]:
        req = r.get("req") or {}
        L.append("## step %s%s" % (r["step"], (" — abnormal gap %ss" % r["gap_s"]) if r.get("gap_s") else ""))
        L.append("- request: start=%s end=%s dur=%s first_token=%s prompt_tokens=%s" % (
            req.get("t_start"), req.get("t_end"), req.get("dur_s"),
            req.get("first_token"), req.get("prompt_tokens")))
        for t in r.get("tools", []):
            L.append("- tool %s: simulated=%ss measured=%ss failed=%s chars=%s phase=%s" % (
                t.get("tool"), t.get("dur_model_s"), t.get("dur_actual_s"),
                t.get("failed"), t.get("out_chars"), t.get("phase")))
            if rep["full_text"] and t.get("output") is not None:
                L.append("```text\n%s\n```" % str(t.get("output"))[:20000])
        if rep["full_text"] and r.get("transcript"):
            tr = r["transcript"]
            L.append("- transcript request: %s" % json.dumps(tr.get("request"), ensure_ascii=False)[:20000])
            L.append("- transcript response: %s" % str(tr.get("response"))[:20000])
        elif rep["hidden_text"]:
            L.append("- _%s_" % r.get("hidden_text"))
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("run_dir")
    s.add_argument("--json", action="store_true")
    s.add_argument("--out", default=None)
    s.add_argument("--gap-factor", type=float, default=3.0)
    s.add_argument("--min-gap-s", type=float, default=1.0)
    v = sub.add_parser("view")
    v.add_argument("run_dir")
    v.add_argument("--program", default=None)
    v.add_argument("--full-text", action="store_true")
    v.add_argument("--json", action="store_true")
    v.add_argument("--gap-factor", type=float, default=3.0)
    v.add_argument("--min-gap-s", type=float, default=1.0)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.run_dir):
        print("[report] run dir not found: %s" % a.run_dir, file=sys.stderr)
        return 2
    if a.cmd == "summary":
        rep = summary_report(a.run_dir, a.gap_factor, a.min_gap_s)
        text = json.dumps(rep, ensure_ascii=False, indent=2) if a.json else render_summary(rep)
    else:
        rep = view_report(a.run_dir, a.program, a.full_text, a.gap_factor, a.min_gap_s)
        text = json.dumps(rep, ensure_ascii=False, indent=2) if a.json else render_view(rep)
    if getattr(a, "out", None):
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
