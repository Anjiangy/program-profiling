#!/usr/bin/env python3
"""Export harness events.jsonl to two portable trace schemas.

1) LLMServingSim "agentic" JSONL
   {"session_id", "arrival_time_ns", "sub_requests": [{"input_toks", "output_toks",
    "tool_duration_ns"}, ...]}
   One harness program == one session; each LLM turn == one sub_request; the wait
   between two turns is emitted as the preceding sub_request's tool_duration_ns.

2) OTel GenAI span JSONL (open-telemetry/semantic-conventions-genai)
   invoke_agent -> {chat, execute_tool} (tool spans are siblings of chat spans,
   as the spec wants), plus non-standard "pause" spans for harness pause windows.

Both harness schemas are accepted:
  * multi.py : {"kind": "req_start"|"req_end"|"tool_end"|"pause"|"program_end", "t": monotonic-s}
  * loop.py  : {"type": "req"|"tool"|"pause"|"final", "t": unix-s}

Usage:
    python -m program_profiling.export_trace --events 'logs/*/events.jsonl' \
      --out-dir _audit/trace-export --base-name harness
  python -m harness.export_trace --events 'logs/*/*/events.jsonl' --out-dir _audit/trace-export
"""
import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

TOOL_NAME_OTEL = "execute_tool"
CHAT_NAME_OTEL = "chat"


def _sid(seed: str, n: int) -> str:
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:n]


def _trace_id(session_id: str) -> str:
    return _sid("trace:" + session_id, 32)


def _span_id(session_id: str, kind: str, step) -> str:
    return _sid("span:%s:%s:%s" % (session_id, kind, step), 16)


def iter_records(paths):
    for pat in paths:
        for p in sorted(glob.glob(pat, recursive=True)):
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rec["_file"] = p
                    yield rec


def detect_schema(rec):
    if "kind" in rec:
        return "multi"
    if "type" in rec:
        return "loop"
    return None


def _f(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def parse_multi(recs):
    """Return {session_id: {"turns": [...], "pauses": [...], "run": {...}}}."""
    runs, reqs, tools, pauses = {}, {}, {}, {}
    for r in recs:
        k, pid, st = r.get("kind"), r.get("pid"), r.get("step")
        if k == "run":
            runs[pid] = r
        elif k == "req_start":
            reqs[(pid, st)] = {"t_start": _f(r.get("t")), "ctx": int(_f(r.get("ctx"))),
                               "nblk": r.get("nblk")}
        elif k == "req_end":
            reqs.setdefault((pid, st), {})["t_end"] = _f(r.get("t"))
        elif k == "tool_end":
            t_end = _f(r.get("t"))
            dur = _f(r.get("dur_actual_s"), _f(r.get("wall_s")))
            tools[(pid, st)] = {"tool": r.get("tool"), "t_end": t_end,
                                "t_start": t_end - dur, "dur": dur,
                                "out_len": int(_f(r.get("out_len"))),
                                "failed": not bool(r.get("ok", True))}
        elif k == "pause":
            pauses.setdefault(pid, []).append({"from": _f(r.get("from")),
                                               "to": _f(r.get("to")),
                                               "reason": r.get("reason")})
    sessions = {}
    for (pid, st), q in reqs.items():
        t = tools.get((pid, st), {})
        ses = sessions.setdefault(str(pid), {"turns": [], "pauses": [], "run": runs.get(pid, {})})
        out_toks = int(round(int(t.get("out_len") or 0) / 4.0))
        ses["turns"].append({
            "step": st,
            "t_start": q.get("t_start", t.get("t_start")),
            "t_end": q.get("t_end", t.get("t_end")),
            "input": int(q.get("ctx") or 0),
            # multi only records output chars; tokens are estimated (1 token ≈ 4 chars)
            "output": out_toks,
            "output_chars": int(t.get("out_len") or 0),
            "output_est": True,
            "tool": t.get("tool"),
            "tool_start": t.get("t_start"),
            "tool_end": t.get("t_end"),
            "tool_s": t.get("dur"),
            "failed": t.get("failed"),
        })
    for pid, ses in sessions.items():
        ses["turns"].sort(key=lambda x: (x["step"] if x["step"] is not None else 0))
        ses["pauses"].extend(pauses.get(pid, []))
    return sessions


def parse_loop(recs):
    runs, reqs, tools, pauses = {}, {}, {}, {}
    for r in recs:
        k, rid, pid, st = r.get("type"), r.get("run_id"), r.get("pid"), r.get("step")
        sid = "%s:%s" % (rid, pid)
        if k == "run":
            runs[sid] = r
        elif k == "req":
            reqs[(sid, st)] = {"t_start": _f(r.get("t_start")), "t_end": _f(r.get("t_end")),
                               "input": int(_f(r.get("prompt_tokens"))),
                               "output": int(_f(r.get("completion_tokens"))),
                               "cached": int(_f(r.get("cached_tokens"))),
                               "first_token": r.get("first_token")}
        elif k == "tool":
            tools[(sid, st)] = {"tool": r.get("tool"), "t_start": _f(r.get("t_start")),
                                "t_end": _f(r.get("t_end")),
                                "dur": _f(r.get("dur_actual_s")), "failed": r.get("failed")}
        elif k == "pause":
            pauses.setdefault(sid, []).append({"from": _f(r.get("from")),
                                               "to": _f(r.get("to")),
                                               "reason": r.get("reason")})
    sessions = {}
    for (sid, st), q in reqs.items():
        t = tools.get((sid, st), {})
        ses = sessions.setdefault(sid, {"turns": [], "pauses": [], "run": runs.get(sid, {})})
        ses["turns"].append({
            "step": st, "t_start": q["t_start"], "t_end": q["t_end"],
            "input": q["input"], "output": q["output"], "cached": q.get("cached", 0),
            "first_token": q.get("first_token"),
            "tool": t.get("tool"),
            "tool_start": t.get("t_start"), "tool_end": t.get("t_end"),
            "tool_s": t.get("dur"), "failed": t.get("failed"),
        })
    for sid, ses in sessions.items():
        ses["turns"].sort(key=lambda x: (x["step"] if x["step"] is not None else 0))
        ses["pauses"].extend(pauses.get(sid, []))
    return sessions


def build_agentic(session_id, ses, origin_s=0.0):
    turns = [t for t in ses["turns"] if t["t_start"] is not None]
    if not turns:
        return None
    subs = []
    for i, t in enumerate(turns):
        end = t["t_end"] if t["t_end"] is not None else t["t_start"]
        if i + 1 < len(turns):
            nxt = turns[i + 1]["t_start"]
            gap = max(0.0, (nxt - end)) if nxt is not None else 0.0
        else:
            gap = 0.0
        subs.append({"input_toks": int(t["input"] or 0),
                     "output_toks": int(t["output"] or 0),
                     **({"output_toks_estimated": True} if t.get("output_est") else {}),
                     "tool_duration_ns": int(round(gap * 1e9))})
    arrival = min(t["t_start"] for t in turns)
    return {"session_id": session_id,
            "arrival_time_ns": int(round((arrival - origin_s) * 1e9)),
            "sub_requests": subs}


def _ns(t, base):
    if t is None:
        return None
    return int(round((t - base) * 1e9))


def build_otel(session_id, ses, base_s):
    turns = [t for t in ses["turns"] if t["t_start"] is not None]
    if not turns:
        return []
    trace_id = _trace_id(session_id)
    agent_id = _span_id(session_id, "agent", 0)
    run = ses["run"] or {}
    model = run.get("model") or ""
    start = min(t["t_start"] for t in turns)
    end = max((t["t_end"] if t["t_end"] is not None else t["t_start"]) for t in turns)
    tool_ends = [t["tool_end"] for t in turns if t.get("tool_end") is not None]
    if tool_ends:
        end = max(end, max(tool_ends))
    spans = [{
        "trace_id": trace_id, "span_id": agent_id, "parent_span_id": None,
        "name": "invoke_agent harness-agent", "kind": "INTERNAL",
        "start_time_unix_nano": _ns(start, base_s),
        "end_time_unix_nano": _ns(end, base_s),
        "attributes": {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "harness-agent",
            "gen_ai.conversation.id": session_id,
            "harness.run_id": run.get("run_id") or run.get("pid"),
            "harness.program_id": run.get("program_id") or run.get("pid"),
            "harness.model": model,
        },
        "status": {"code": "OK"},
    }]
    if model:
        spans[0]["attributes"]["gen_ai.request.model"] = model
    for t in turns:
        chat_id = _span_id(session_id, "chat", t["step"])
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.conversation.id": session_id,
            "gen_ai.usage.input_tokens": int(t["input"] or 0),
            "gen_ai.usage.output_tokens": int(t["output"] or 0),
            "harness.step": t["step"],
        }
        if model:
            attrs["gen_ai.request.model"] = model
        if t.get("cached"):
            attrs["gen_ai.usage.cache_read.input_tokens"] = int(t["cached"])
        if t.get("output_est"):
            attrs["harness.output_toks_estimated"] = True
            attrs["harness.output_chars"] = int(t.get("output_chars") or 0)
        spans.append({
            "trace_id": trace_id, "span_id": chat_id, "parent_span_id": agent_id,
            "name": "chat %s" % model if model else "chat",
            "kind": "CLIENT",
            "start_time_unix_nano": _ns(t["t_start"], base_s),
            "end_time_unix_nano": _ns(t["t_end"], base_s),
            "attributes": attrs, "status": {"code": "OK"},
        })
        if t.get("tool"):
            tid = _span_id(session_id, "tool", t["step"])
            tstart = t.get("tool_start")
            tend = t.get("tool_end")
            if tstart is None and tend is not None and t.get("tool_s") is not None:
                tstart = tend - t["tool_s"]
            spans.append({
                "trace_id": trace_id, "span_id": tid, "parent_span_id": agent_id,
                "name": "execute_tool %s" % t["tool"], "kind": "INTERNAL",
                "start_time_unix_nano": _ns(tstart, base_s),
                "end_time_unix_nano": _ns(tend, base_s),
                "attributes": {
                    "gen_ai.operation.name": TOOL_NAME_OTEL,
                    "gen_ai.conversation.id": session_id,
                    "gen_ai.tool.name": t["tool"],
                    "gen_ai.tool.call.id": "%s:%s" % (session_id, t["step"]),
                    "harness.tool_duration_s": t.get("tool_s"),
                    "harness.failed": bool(t.get("failed")),
                },
                "status": {"code": "ERROR" if t.get("failed") else "OK"},
            })
    for i, p in enumerate(ses.get("pauses") or []):
        if p.get("from") is None:
            continue
        pid = _span_id(session_id, "pause", i)
        spans.append({
            "trace_id": trace_id, "span_id": pid, "parent_span_id": agent_id,
            "name": "pause", "kind": "INTERNAL",
            "start_time_unix_nano": _ns(p["from"], base_s),
            "end_time_unix_nano": _ns(p["to"], base_s) if p.get("to") is not None else None,
            "attributes": {"gen_ai.operation.name": "harness.pause",
                           "gen_ai.conversation.id": session_id,
                           "harness.pause.reason": p.get("reason"),
                           "harness.pause.from_s": p.get("from"),
                           "harness.pause.to_s": p.get("to")},
            "status": {"code": "OK"},
        })
    return spans


def verify_agentic(path):
    """Validate a generated LLMServingSim agentic JSONL; returns list of errors."""
    errors = []
    n = 0
    seen_sessions = set()
    try:
        f = open(path, encoding="utf-8")
    except OSError as e:
        return ["cannot open %s: %s" % (path, e)]
    with f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            n += 1
            try:
                row = json.loads(line)
            except Exception as e:
                errors.append("agentic line %d: bad json %s" % (ln, e))
                continue
            if not isinstance(row, dict):
                errors.append("agentic line %d: not an object" % ln)
                continue
            sid = row.get("session_id")
            arr = row.get("arrival_time_ns")
            subs = row.get("sub_requests")
            if not isinstance(sid, str) or not sid:
                errors.append("agentic line %d: missing session_id" % ln)
            elif sid in seen_sessions:
                errors.append("agentic line %d: duplicate session_id %s" % (ln, sid))
            else:
                seen_sessions.add(sid)
            if not isinstance(arr, int) or arr < 0:
                errors.append("agentic line %d: arrival_time_ns must be a non-negative int" % ln)
            if not isinstance(subs, list) or not subs:
                errors.append("agentic line %d: sub_requests must be a non-empty list" % ln)
                continue
            for i, s in enumerate(subs):
                if not isinstance(s, dict):
                    errors.append("agentic line %d sub %d: not an object" % (ln, i))
                    continue
                for k in ("input_toks", "output_toks", "tool_duration_ns"):
                    v = s.get(k)
                    if not isinstance(v, int) or v < 0:
                        errors.append("agentic line %d sub %d: %s must be a non-negative int"
                                      % (ln, i, k))
                if i == len(subs) - 1 and isinstance(s.get("tool_duration_ns"), int) \
                        and s["tool_duration_ns"] != 0:
                    errors.append("agentic line %d: last sub_request tool_duration_ns should be 0"
                                  % ln)
    if n == 0:
        errors.append("agentic file has no records")
    return errors


def verify_otel(path):
    """Validate a generated OTel GenAI span JSONL; returns list of errors."""
    errors = []
    spans = []
    hex_re = re.compile(r"^[0-9a-f]+$")
    try:
        f = open(path, encoding="utf-8")
    except OSError as e:
        return ["cannot open %s: %s" % (path, e)]
    with f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                errors.append("otel line %d: bad json %s" % (ln, e))
                continue
            if not isinstance(row, dict):
                errors.append("otel line %d: not an object" % ln)
                continue
            spans.append((ln, row))
    by_trace = {}
    ids = set()
    for ln, s in spans:
        for k, n in (("trace_id", 32), ("span_id", 16)):
            v = s.get(k)
            if not isinstance(v, str) or len(v) != n or not hex_re.match(v):
                errors.append("otel line %d: %s must be %d lowercase hex chars" % (ln, k, n))
        par = s.get("parent_span_id")
        if par is not None and (not isinstance(par, str) or len(par) != 16
                                or not hex_re.match(par)):
            errors.append("otel line %d: parent_span_id must be 16 lowercase hex chars" % ln)
        if isinstance(s.get("span_id"), str):
            if s["span_id"] in ids:
                errors.append("otel line %d: duplicate span_id %s" % (ln, s["span_id"]))
            ids.add(s["span_id"])
        if not isinstance(s.get("name"), str) or not s.get("name"):
            errors.append("otel line %d: missing span name" % ln)
        if s.get("kind") not in ("INTERNAL", "CLIENT", "SERVER", "PRODUCER", "CONSUMER"):
            errors.append("otel line %d: bad kind %r" % (ln, s.get("kind")))
        st, et = s.get("start_time_unix_nano"), s.get("end_time_unix_nano")
        if not isinstance(st, int) or st < 0:
            errors.append("otel line %d: start_time_unix_nano must be a non-negative int" % ln)
        if not isinstance(et, int) or et < 0:
            errors.append("otel line %d: end_time_unix_nano must be a non-negative int" % ln)
        elif isinstance(st, int) and et < st:
            errors.append("otel line %d: end_time_unix_nano must be >= start" % ln)
        trace = s.get("trace_id")
        if isinstance(trace, str):
            by_trace.setdefault(trace, []).append(s)
        if not isinstance(s.get("attributes"), dict):
            errors.append("otel line %d: attributes must be an object" % ln)
        status = s.get("status")
        if not isinstance(status, dict) or status.get("code") not in ("OK", "ERROR", "UNSET"):
            errors.append("otel line %d: status.code must be OK/ERROR/UNSET" % ln)
        attrs = s.get("attributes")
        if isinstance(attrs, dict):
            conv = attrs.get("gen_ai.conversation.id")
            if conv is None:
                errors.append("otel line %d: missing gen_ai.conversation.id" % ln)
            op = attrs.get("gen_ai.operation.name")
            if not isinstance(op, str) or not op:
                errors.append("otel line %d: missing gen_ai.operation.name" % ln)
    for trace, group in by_trace.items():
        parent_ids = {s.get("span_id") for s in group if isinstance(s.get("span_id"), str)}
        if not any(s.get("parent_span_id") is None for s in group):
            errors.append("otel trace %s: has no root span (parent_span_id=null)" % trace)
        for s in group:
            par = s.get("parent_span_id")
            if par is not None and par not in parent_ids:
                errors.append("otel trace %s: dangling parent_span_id %s" % (trace, par))
            if par == s.get("span_id"):
                errors.append("otel trace %s: span is its own parent" % trace)
    if not spans:
        errors.append("otel file has no spans")
    return errors


def verify_cross(agentic_path, otel_path):
    """Check that verify covers the full exported corpus, not just a subset:
    every agentic session must have its OTel spans and matching chat counts."""
    errors = []
    agentic = {}
    try:
        with open(agentic_path, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                sid = row.get("session_id")
                if isinstance(sid, str):
                    if sid in agentic:
                        errors.append("agentic duplicate session_id %s" % sid)
                    agentic[sid] = len(row.get("sub_requests") or [])
    except Exception as e:
        return ["cannot cross-check agentic %s: %s" % (agentic_path, e)]
    otel = {}
    try:
        with open(otel_path, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                attrs = row.get("attributes") or {}
                conv = attrs.get("gen_ai.conversation.id")
                if not isinstance(conv, str):
                    continue
                op = attrs.get("gen_ai.operation.name")
                d = otel.setdefault(conv, {"chat": 0, "tool": 0})
                if op == "chat":
                    d["chat"] += 1
                elif op == TOOL_NAME_OTEL:
                    d["tool"] += 1
    except Exception as e:
        return ["cannot cross-check otel %s: %s" % (otel_path, e)]
    for sid, nsub in sorted(agentic.items()):
        if sid not in otel:
            errors.append("cross: session %s has no OTel spans" % sid)
        elif otel[sid]["chat"] != nsub:
            errors.append("cross: session %s chat spans %d != sub_requests %d"
                          % (sid, otel[sid]["chat"], nsub))
    for sid in sorted(set(otel) - set(agentic)):
        errors.append("cross: OTel conversation %s missing from agentic export" % sid)
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", nargs="+", required=True,
                        help="glob(s) of events.jsonl, e.g. 'logs/*/events.jsonl'")
    ap.add_argument("--out-dir", default="_audit/trace-export")
    ap.add_argument("--base-name", default="harness")
    ap.add_argument("--t0-unix-ns", type=float, default=0.0,
                    help="unix ns offset added to relative (multi) timestamps")
    ap.add_argument("--verify", action="store_true",
                    help="validate the generated agentic/otel files (schema-level interop checks)")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = list(iter_records(args.events))
    if not recs:
        print("no records found for", args.events, file=sys.stderr)
        return 2
    schema = detect_schema(recs[0])
    if schema is None:
        print("cannot detect schema (need 'kind' or 'type')", file=sys.stderr)
        return 2
    base_s = args.t0_unix_ns / 1e9
    # events.jsonl is written one file per program/run; keep files separate so
    # pause windows and sessions never leak across programs.  A batch may mix
    # multi.py (monotonic) and loop.py (epoch) files.
    by_file = {}
    for r in recs:
        by_file.setdefault(r.get("_file"), []).append(r)
    sessions = {}
    schemas = set()
    for rs in by_file.values():
        one_schema = detect_schema(rs[0])
        schemas.add(one_schema)
        one = parse_multi(rs) if one_schema == "multi" else parse_loop(rs)
        file_base = base_s if one_schema == "multi" else 0.0
        for ses in one.values():
            ses["base_s"] = file_base
        for sid, ses in one.items():
            key = sid
            if key in sessions:
                suffix = hashlib.sha1(str(ses.get("run", {}).get("_file")
                                          or rs[0].get("_file") or sid).encode("utf-8")).hexdigest()[:8]
                key = "%s@%s" % (sid, suffix)
                n = 1
                while key in sessions:
                    key = "%s@%s-%d" % (sid, suffix, n)
                    n += 1
            sessions[key] = ses
    if len(schemas) > 1:
        print("cannot mix multi (monotonic) and loop (unix epoch) events without "
              "an explicit clock mapping; export each separately", file=sys.stderr)
        return 2
    schema = schemas.pop() if len(schemas) == 1 else "mixed"

    starts = [min(t["t_start"] for t in ses["turns"] if t.get("t_start") is not None)
              for ses in sessions.values() if any(t.get("t_start") is not None for t in ses["turns"])]
    origin_s = min(starts) if starts else 0.0
    agentic, otel, stats = [], [], {"schema": schema, "sessions": 0, "sub_requests": 0,
                                    "tools": 0, "pauses": 0, "skipped": 0}
    for sid, ses in sorted(sessions.items()):
        a = build_agentic(sid, ses, origin_s)
        if not a or not a["sub_requests"]:
            stats["skipped"] += 1
            continue
        agentic.append(a)
        stats["sessions"] += 1
        stats["sub_requests"] += len(a["sub_requests"])
        stats["tools"] += sum(1 for t in ses["turns"] if t.get("tool"))
        stats["pauses"] += len(ses.get("pauses") or [])
        otel.extend(build_otel(sid, ses, ses["base_s"]))

    a_path = out / (args.base_name + ".agentic.jsonl")
    o_path = out / (args.base_name + ".otel.jsonl")
    with open(a_path, "w", encoding="utf-8") as f:
        for row in agentic:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(o_path, "w", encoding="utf-8") as f:
        for row in otel:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    s_path = out / (args.base_name + ".summary.json")
    verify_errors = []
    if args.verify:
        verify_errors = (verify_agentic(a_path) + verify_otel(o_path)
                         + verify_cross(a_path, o_path))
        stats["verify_ok"] = not verify_errors
        stats["verify_errors"] = verify_errors[:20]
    s_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    print("wrote", a_path)
    print("wrote", o_path)
    print("wrote", s_path)
    if verify_errors:
        for e in verify_errors[:20]:
            print("[verify]", e, file=sys.stderr)
        return 1
    if args.verify:
        print("verify ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
