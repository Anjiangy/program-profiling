#!/usr/bin/env python3
"""Lightweight scaled-run stress check for the harness.

Generates a synthetic load with many concurrent programs, runs it through the
unified entry (run.py), validates the produced event schema, and reports
elapsed time / event counts. This is a smoke stress test (no NPU, no real
tools), intended to catch thread/process/schema regressions; it is not a
capacity benchmark of inference servers.

Usage:
    program-profiling run --load multi-hetero --engine multi --programs 100 --out-dir logs --run-id stress
    python program_profiling/stress.py --kind loop-mock --programs 16 --turns 4
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import events_schema  # noqa: E402


def _load(args):
    if args.kind == "multi":
        return {
            "name": "stress-multi",
            "workload": "multi_turn",
            "programs": int(args.programs),
            "turns": int(args.turns),
            "seed": int(args.seed),
            "time_scale": 0.0,
            "tool_time_model": "short",
            "pause_prob": 0.0,
            "tool_mix": [["view_file", 20], ["grep", 20], ["edit_file", 20],
                         ["run_pytest", 20], ["run_build", 10], ["batch_script", 10]],
        }
    return {
        "name": "stress-loop-mock",
        "workload": "multi_turn",
        "programs": int(args.programs),
        "turns": int(args.turns),
        "seed": int(args.seed),
        "max_steps": int(args.turns),
        "min_steps": max(1, int(args.turns) - 1),
        "time_scale": 0.0,
        "task_set": "single",
        "program_profiles": [{
            "name": "p-short",
            "max_steps": int(args.turns),
            "min_steps": max(1, int(args.turns) - 1),
            "max_tokens": 64,
            "tool_time_model": "short",
        }],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["multi", "loop-mock"], default="multi")
    ap.add_argument("--programs", type=int, default=100)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out-dir", default="_audit/stress")
    ap.add_argument("--timeout-s", type=float, default=600.0)
    a = ap.parse_args(argv)

    out_dir = os.path.abspath(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    # Unique run id + fresh run dir so repeated invocations never accumulate
    # events from previous stress runs (F-15).
    run_id = "stress-%d-%d" % (os.getpid(), int(time.time() * 1000) % 1000000)
    run_dir = os.path.join(out_dir, run_id)
    fd, load_path = tempfile.mkstemp(prefix="stress-load-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(_load(a), f, ensure_ascii=False, indent=2)
    engine = "multi" if a.kind == "multi" else "mock"
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--load", load_path,
           "--engine", engine, "--out-dir", out_dir, "--run-id", run_id,
           "--no-fidelity"]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout_s)
        elapsed = time.time() - t0
    except subprocess.TimeoutExpired:
        print(json.dumps({"ok": False, "error": "timeout after %.0fs" % a.timeout_s,
                          "programs": a.programs, "turns": a.turns}, ensure_ascii=False))
        return 1
    finally:
        try:
            os.remove(load_path)
        except OSError:
            pass

    run_dir = os.path.join(out_dir, run_id)
    events = []
    for root, _, files in os.walk(run_dir):
        for fn in files:
            if fn == "events.jsonl":
                p = os.path.join(root, fn)
                with open(p, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                events.append(json.loads(line))
                            except json.JSONDecodeError:
                                pass
    val = events_schema.validate_events(events) if events else {"errors": ["no events"], "warnings": []}
    val_ok = bool(events) and not val.get("errors")
    summary = {
        "ok": proc.returncode == 0 and val_ok,
        "kind": a.kind, "engine": engine, "programs": a.programs, "turns": a.turns,
        "run_id": run_id,
        "elapsed_s": round(elapsed, 3),
        "events": len(events),
        "events_per_s": round(len(events) / elapsed, 1) if elapsed > 0 else None,
        "validation_ok": val_ok,
        "validation_errors": len(val.get("errors") or []),
        "validation_warnings": len(val.get("warnings") or []),
        "returncode": proc.returncode,
        "stderr_tail": (proc.stderr or "")[-400:],
        "out_dir": run_dir,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
