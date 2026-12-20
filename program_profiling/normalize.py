"""Normalize the two harness event schemas into one analysis schema.

The repository has two event producers:

  multi.py   kind-based, relative monotonic ``t`` (6 event kinds)
  loop.py    type-based, Unix-epoch ``t`` / ``t_start`` / ``t_end`` (12 event types)

Analysis scripts historically handled each schema separately (summarize.py only
understands multi, render_lanes.py sniffs kind/type, ...).  This module maps
both to a single record shape::

  {"schema": "harness-events/v2", "source": "multi"|"loop",
   "path": "...", "event": "req"|"tool"|"pause"|..., "program_id": ..., "step": ...,
   "t_s": relative-or-epoch seconds, "t_end_s": ..., "duration_s": ...,
   "ctx_tokens": ..., "tool": ..., "dur_model_s": ..., "dur_actual_s": ...,
   ... type-specific extras ...}

It never rewrites the raw logs.  Use it from analysis code::

    from normalize import iter_normalized
    for rec in iter_normalized(["logs/**/events.jsonl"]):
        ...

or as a CLI to produce a normalized JSONL file::

    python normalize.py --events "harness/logs/**/events.jsonl" --out _audit/norm.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os

SCHEMA = "harness-events/v2"


def detect_schema(path):
    """Return 'multi' or 'loop' by inspecting the first parseable line."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if "kind" in e:
                    return "multi"
                if "type" in e:
                    return "loop"
    except OSError:
        pass
    return None


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _i(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _base(source, path, event, program_id, step, t_s, t_end=None, **extra):
    rec = {"schema": SCHEMA, "source": source, "path": path, "event": event,
           "program_id": program_id, "step": step, "t_s": _f(t_s),
           "t_end_s": _f(t_end), "duration_s": None}
    if rec["t_s"] is not None and rec["t_end_s"] is not None:
        rec["duration_s"] = round(rec["t_end_s"] - rec["t_s"], 4)
    rec.update({k: v for k, v in extra.items() if v is not None})
    return rec


def normalize_event(e, source, path=""):
    """Map one raw event dict to the normalized schema (source='multi'|'loop')."""
    if source == "multi":
        kind = e.get("kind")
        pid = e.get("pid")
        step = _i(e.get("step"))
        t = _f(e.get("t"))
        t_from, t_to = _f(e.get("from")), _f(e.get("to"))
        if kind == "req_start":
            return _base("multi", path, "req", pid, step, t,
                         ctx_tokens=_i(e.get("ctx")), nblk=_i(e.get("nblk")),
                         infer_s=_f(e.get("inf_s")))
        if kind == "req_end":
            return _base("multi", path, "req_end", pid, step, t, wall_s=_f(e.get("wall_s")))
        if kind == "first_token":
            return _base("multi", path, "first_token", pid, step, t, after_s=_f(e.get("after_s")))
        if kind == "tool_start":
            return _base("multi", path, "tool_start", pid, step, t,
                         tool=e.get("tool"), args=e.get("args"))
        if kind == "tool_end":
            return _base("multi", path, "tool", pid, step, t,
                         tool=e.get("tool"), dur_model_s=_f(e.get("dur_model_s")),
                         dur_actual_s=_f(e.get("wall_s")), wall_s=_f(e.get("wall_s")),
                         ok=e.get("ok"), eta_true=e.get("eta_true"),
                         out_len=_i(e.get("out_len")))
        if kind == "pause":
            return _base("multi", path, "pause", pid, None, t_from, t_to,
                         pause_s=(round(t_to - t_from, 4)
                                  if (t_from is not None and t_to is not None) else None),
                         reason=e.get("reason"))
        if kind == "run":
            return _base("multi", path, "run", None, None, None, run=e)
        if kind == "summary":
            return _base("multi", path, "summary", None, None, None,
                         wall_s=_f(e.get("wall_s")), realized=e.get("realized"),
                         effective=e.get("effective"))
        if kind == "program_end":
            return _base("multi", path, "program_end", pid, None, t, ctx_tokens=_i(e.get("ctx")))
        return _base("multi", path, str(kind), pid, step, t)

    # loop.py: type-based, epoch timestamps
    typ = e.get("type")
    pid = e.get("pid")
    step = _i(e.get("step"))
    if typ == "req":
        ts, te, ft = _f(e.get("t_start")), _f(e.get("t_end")), _f(e.get("first_token"))
        return _base("loop", path, "req", pid, step, ts, te,
                     ttft_s=(round(ft - ts, 4) if (ft is not None and ts is not None and ft >= ts) else None),
                     prompt_tokens=_i(e.get("prompt_tokens")),
                     completion_tokens=_i(e.get("completion_tokens")),
                     cached_tokens=_i(e.get("cached_tokens")),
                     ctx_tokens=_i(e.get("prompt_tokens")),
                     attempts=_i(e.get("attempts")), dur_s=_f(e.get("dur_s")))
    if typ == "tool":
        ts, te = _f(e.get("t_start")), _f(e.get("t_end"))
        return _base("loop", path, "tool", pid, step, ts, te,
                     tool=e.get("tool"), dur_model_s=_f(e.get("dur_model_s")),
                     dur_actual_s=_f(e.get("dur_actual_s")), ctx_tokens=_i(e.get("ctx_tokens")),
                     ok=(None if e.get("failed") is None else (not e.get("failed"))),
                     eta_true=e.get("true_class"), eta=e.get("eta"),
                     pred_s=_f(e.get("pred_s")), n_cmd=_i(e.get("n_cmd")))
    if typ == "pause":
        f0, t0 = _f(e.get("from")), _f(e.get("to"))
        return _base("loop", path, "pause", pid, None, f0, t0,
                     pause_s=(round(t0 - f0, 4) if (f0 is not None and t0 is not None) else None),
                     reason=e.get("reason"))
    if typ == "eta_pre":
        return _base("loop", path, "eta_pre", pid, step, None,
                     tool=e.get("tool"), eta_cls=e.get("eta_cls"),
                     ctx_tokens=_i(e.get("ctx_tokens")),
                     eta_q10=_f(e.get("eta_q10")), eta_q50=_f(e.get("eta_q50")),
                     eta_q90=_f(e.get("eta_q90")),
                     n_cmd=_i(e.get("n_cmd")), hist_med_s=_f(e.get("hist_med_s")))
    if typ == "eta_q":
        return _base("loop", path, "eta_q", pid, step, None, tool=e.get("tool"),
                     eta_q10=_f(e.get("eta_q10")), eta_q50=_f(e.get("eta_q50")),
                     eta_q90=_f(e.get("eta_q90")), eta_s=_f(e.get("eta_s")),
                     eta_src=e.get("eta_src"))
    if typ == "run":
        return _base("loop", path, "run", pid, None, None, run=e)
    if typ == "summary":
        return _base("loop", path, "summary", pid, None, None,
                     n_req=_i(e.get("n_req")), n_tool=_i(e.get("n_tool")),
                     realized=e.get("realized"), effective=e.get("effective"))
    # protocol_error / final / req_error / release / empty_retry / args_coerced
    return _base("loop", path, str(typ), pid, step,
                 _f(e.get("t_start") if e.get("t_start") is not None else e.get("t")),
                 _f(e.get("t_end")))


def iter_raw(paths):
    """Yield (path, raw_event, source) for every event in the given globs/paths."""
    for pat in paths:
        for p in sorted(glob.glob(pat, recursive=True)):
            src = detect_schema(p)
            if src is None:
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            e = json.loads(line)
                        except ValueError:
                            continue
                        yield p, src, e
            except OSError:
                continue


def iter_normalized(paths):
    for p, src, e in iter_raw(paths):
        yield normalize_event(e, src, p)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Normalize harness events (multi kind / loop type) to one schema")
    ap.add_argument("--events", nargs="+", required=True, help="files or globs (recursive)")
    ap.add_argument("--out", default="", help="write normalized JSONL here (default: stdout)")
    args = ap.parse_args(argv)
    n = 0
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for rec in iter_normalized(args.events):
            line = json.dumps(rec, ensure_ascii=False)
            n += 1
            if out:
                out.write(line + "\n")
            elif n <= 3:
                print(line)
    finally:
        if out:
            out.close()
    print(json.dumps({"schema": SCHEMA, "events": n, "out": args.out or None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
