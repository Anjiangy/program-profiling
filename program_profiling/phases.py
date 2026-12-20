"""Phase/replay-graph export (XPerf-inspired).

XPerf represents an LLM workload as an execution graph of phases and replays
it against a scheduler.  Our harness logs the same lifecycle at a coarser
level; this module turns ``events.jsonl`` into a session-level phase table so
the life flow can be replayed, diffed and drawn as a timeline:

    prefill  -> decode -> (tool[pause overlay]) -> ... -> decode

Both schemas are supported: ``multi.py`` (``kind`` events, relative seconds)
and ``loop.py`` (``type`` events, epoch seconds).  Output is JSONL, one
session per line::

    {"session_id": "short:p0", "schema": "multi",
     "phases": [{"kind": "prefill", "t0": 0.0, "t1": 0.9, "dur_s": 0.9,
                 "model_s": 5.4, "tokens": 8000, "rate_tok_s": 8888.9},
                ...],
     "edges": [[0, 1], [1, 2], ...],
     "summary": {"span_s": 41.2, "infer_s": 6.0, "tool_s": 30.1,
                 "pause_s": 4.0, "busy_s": 36.1}}

``model_s`` is the un-scaled modeled duration when the log carries it (multi:
``after_s``/``inf_s``); for real runs ``dur_s`` is the honest number.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _iter(paths):
    for pat in paths:
        for p in glob.glob(pat, recursive=True):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                yield p, json.loads(line)
                            except ValueError:
                                continue
            except OSError:
                continue


def _summary(phases):
    span = 0.0
    if phases:
        span = max(p["t1"] for p in phases) - min(p["t0"] for p in phases)
    agg = {"span_s": round(span, 3), "infer_s": 0.0, "tool_s": 0.0, "pause_s": 0.0, "busy_s": 0.0}
    for p in phases:
        k = p["kind"]
        if k in ("prefill", "decode"):
            agg["infer_s"] += p["dur_s"]
        elif k == "tool":
            agg["tool_s"] += p["dur_s"]
        elif k == "pause":
            agg["pause_s"] += p["dur_s"]
    agg["busy_s"] = round(agg["infer_s"] + agg["tool_s"], 3)
    for k in ("infer_s", "tool_s", "pause_s"):
        agg[k] = round(agg[k], 3)
    return agg


def _chain(phases):
    return [[i, i + 1] for i in range(len(phases) - 1)]


def build_multi(records, schema="multi"):
    """records: list of (path, event); returns {session_id: phases,edges,summary}."""
    ses = {}
    for path, e in records:
        k = e.get("kind")
        pid = str(e.get("pid") or "_")
        if k not in ("req_start", "req_end", "first_token", "tool_start", "tool_end", "pause"):
            continue
        key = "%s:%s" % (Path(path).parent.name, pid)
        s = ses.setdefault(key, {"events": [], "schema": schema, "pid": pid})
        s["events"].append(e)

    out = {}
    for pid, s in ses.items():
        evs = sorted(s["events"], key=lambda x: (_f(x.get("t")) if _f(x.get("t")) is not None else 0.0))
        reqs = {}
        tools = {}
        phases = []
        pauses = []
        for e in evs:
            k = e.get("kind")
            step = e.get("step")
            if k == "pause":
                p0, p1 = _f(e.get("from")), _f(e.get("to"))
                if p0 is not None and p1 is not None:
                    pauses.append({"kind": "pause", "t0": p0, "t1": p1, "dur_s": round(p1 - p0, 3),
                                   "model_s": None, "tokens": None, "rate_tok_s": None,
                                   "pause_reason": e.get("reason")})
                continue
            t = _f(e.get("t"))
            if t is None:
                continue
            if k == "req_start":
                reqs.setdefault(step, {})["start"] = t
                reqs[step]["ctx"] = e.get("ctx")
                reqs[step]["inf_s"] = _f(e.get("inf_s"))
            elif k == "first_token":
                reqs.setdefault(step, {})["first"] = t
                reqs[step]["after_s"] = _f(e.get("after_s"))
            elif k == "req_end":
                reqs.setdefault(step, {})["end"] = t
                reqs[step]["wall_s"] = _f(e.get("wall_s"))
            elif k == "tool_start":
                tools.setdefault(step, {})["start"] = t
                tools[step]["tool"] = e.get("tool")
            elif k == "tool_end":
                tools.setdefault(step, {})["end"] = t
                tools[step]["model_s"] = _f(e.get("dur_model_s"))

        for step in sorted(reqs, key=lambda x: (x is None, x)):
            r = reqs[step]
            st, en = r.get("start"), r.get("end")
            if st is None or en is None or en < st:
                continue
            ft = r.get("first") if r.get("first") is not None else st
            pre = {"kind": "prefill", "t0": st, "t1": ft, "dur_s": round(ft - st, 3),
                   "model_s": r.get("after_s"), "tokens": r.get("ctx"), "rate_tok_s": None}
            inf = _f(r.get("inf_s"))
            after = r.get("after_s")
            dec_model = round(inf - after, 3) if inf is not None and after is not None else None
            dec = {"kind": "decode", "t0": ft, "t1": en, "dur_s": round(en - ft, 3),
                   "model_s": dec_model,
                   "tokens": None, "rate_tok_s": None}
            if pre["tokens"] and pre["dur_s"] > 0:
                pre["rate_tok_s"] = round(pre["tokens"] / pre["dur_s"], 1)
            phases += [pre, dec]
            tl = tools.get(step)
            if tl and tl.get("start") is not None and tl.get("end") is not None:
                phases.append({"kind": "tool", "t0": tl["start"], "t1": tl["end"],
                               "dur_s": round(tl["end"] - tl["start"], 3),
                               "model_s": tl.get("model_s"), "tokens": None, "rate_tok_s": None,
                               "tool": tl.get("tool")})
        phases = [p for p in phases if p["t1"] >= p["t0"]]
        # pause overlays are kept as their own phases but not inserted into the
        # inference chain; a consumer can treat them as resource-occupancy
        # windows.
        phases += pauses
        phases.sort(key=lambda p: p["t0"])
        out[pid] = {"session_id": pid, "pid": s.get("pid"), "schema": "multi", "phases": phases,
                    "edges": _chain(phases), "summary": _summary(phases)}
    return out


def build_loop(records):
    ses = {}
    for path, e in records:
        sid = str(e.get("program_id") or Path(path).parent.name)
        key = "%s:%s" % (Path(path).parent.name, sid)
        ses.setdefault(key, {"events": [], "schema": "loop", "sid": sid})["events"].append(e)

    out = {}
    for sid, s in ses.items():
        phases = []
        for e in sorted(s["events"], key=lambda x: _f(x.get("t_start")) or 0.0):
            typ = e.get("type")
            if typ == "req":
                st, en = _f(e.get("t_start")), _f(e.get("t_end"))
                ft = _f(e.get("first_token"))
                if st is None or en is None:
                    continue
                ft = ft if ft is not None and st <= ft <= en else st
                pre = {"kind": "prefill", "t0": st, "t1": ft, "dur_s": round(ft - st, 3),
                       "model_s": None, "tokens": e.get("prompt_tokens"), "rate_tok_s": None,
                       "step": e.get("step")}
                dec = {"kind": "decode", "t0": ft, "t1": en, "dur_s": round(en - ft, 3),
                       "model_s": None, "tokens": e.get("completion_tokens"), "rate_tok_s": None,
                       "step": e.get("step")}
                if pre["tokens"] and pre["dur_s"] > 0:
                    pre["rate_tok_s"] = round(pre["tokens"] / pre["dur_s"], 1)
                if dec["tokens"] and dec["dur_s"] > 0:
                    dec["rate_tok_s"] = round(dec["tokens"] / dec["dur_s"], 1)
                phases += [pre, dec]
            elif typ == "tool":
                st, en = _f(e.get("t_start")), _f(e.get("t_end"))
                if st is None or en is None:
                    continue
                phases.append({"kind": "tool", "t0": st, "t1": en, "dur_s": round(en - st, 3),
                               "model_s": _f(e.get("dur_model_s")), "tokens": None, "rate_tok_s": None,
                               "tool": e.get("tool"), "step": e.get("step")})
            elif typ == "pause":
                t0, t1 = _f(e.get("from")), _f(e.get("to"))
                if t0 is not None and t1 is not None:
                    phases.append({"kind": "pause", "t0": t0, "t1": t1, "dur_s": round(t1 - t0, 3),
                                   "model_s": None, "tokens": None, "rate_tok_s": None,
                                   "pause_reason": e.get("reason")})
        phases.sort(key=lambda p: p["t0"])
        out[sid] = {"session_id": sid, "program_id": s.get("sid"), "schema": "loop", "phases": phases,
                    "edges": _chain(phases), "summary": _summary(phases)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export XPerf-inspired phase/replay graphs from harness events")
    ap.add_argument("--events", nargs="+", required=True, help="event file globs (multi or loop schema)")
    ap.add_argument("--out", default="", help="phase JSONL path (default: <first dir>/_audit/phases.jsonl)")
    ap.add_argument("--summary-out", default="", help="aggregate summary JSON path")
    args = ap.parse_args(argv)

    recs = list(_iter(args.events))
    if not recs:
        raise SystemExit("no events matched: %s" % " ".join(args.events))
    # split by schema: files whose first event has kind -> multi; type -> loop
    multi, loop = [], []
    seen = {}
    for path, e in recs:
        schema = seen.get(path)
        if schema is None:
            schema = "multi" if "kind" in e else ("loop" if "type" in e else "multi")
            seen[path] = schema
        (multi if schema == "multi" else loop).append((path, e))
    sessions = {}
    if multi:
        sessions.update(build_multi(multi))
    if loop:
        sessions.update(build_loop(loop))

    out = args.out
    if not out:
        base = Path(recs[0][0]).parent
        out = str(base / "_audit" / "phases.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True) if os.path.dirname(out) else None
    with open(out, "w", encoding="utf-8") as f:
        for sid in sorted(sessions):
            f.write(json.dumps(sessions[sid], ensure_ascii=False) + "\n")

    agg = {"sessions": len(sessions), "phases": sum(len(s["phases"]) for s in sessions.values()),
           "by_kind_s": {}}
    for s in sessions.values():
        for p in s["phases"]:
            agg["by_kind_s"][p["kind"]] = round(agg["by_kind_s"].get(p["kind"], 0.0) + p["dur_s"], 3)
    summary_out = args.summary_out or (os.path.splitext(out)[0] + ".summary.json")
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=1)
    print(json.dumps({"sessions": agg["sessions"], "phases": agg["phases"],
                      "by_kind_s": agg["by_kind_s"], "out": out, "summary": summary_out},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
