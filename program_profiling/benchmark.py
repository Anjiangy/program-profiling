#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 reproducible benchmark suite for Program Profiling.

Commands::

    list             list the scenarios in a suite
    run              execute scenarios through program_profiling/run.py and record results
    update-baseline  capture current results as the reference baseline
    check            re-inspect results and compare with the baseline (CI gate)

Typical use::

    program-profiling benchmark list
    program-profiling benchmark run --out-dir logs/benchmark
    program-profiling benchmark update-baseline --out-dir logs/benchmark
    program-profiling benchmark check --out-dir logs/benchmark --run

The suite (``program_profiling/benchmarks/suite.json``) contains CPU-reproducible mock
loop and synthetic multi scenarios.  Each scenario result directory contains
``benchmark.json`` with a path/time-independent semantic event digest and
deterministic metrics; ``baseline.json`` stores the reference values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import events_schema as _schema  # noqa: E402
try:
    from program_profiling.version import HARNESS_VERSION, source_sha256  # noqa: E402
    from program_profiling import backend_info as _backend_info  # noqa: E402
except Exception:
    from version import HARNESS_VERSION, source_sha256  # noqa: E402
    import backend_info as _backend_info  # noqa: E402

DEFAULT_SUITE = os.path.join(HERE, "benchmarks", "suite.json")
DEFAULT_BASELINE = os.path.join(HERE, "benchmarks", "baseline.json")
DEFAULT_OUT = os.path.join(REPO_ROOT, "logs", "benchmark")
SUITE_SCHEMA = "harness-benchmark-suite/v2"
SUITE_SCHEMAS_ACCEPTED = (None, "harness-benchmark-suite/v1", SUITE_SCHEMA)
BASELINE_SCHEMA = "harness-benchmark-baseline/v2"
BASELINE_SCHEMAS_ACCEPTED = ("harness-benchmark-baseline/v1", BASELINE_SCHEMA)
DEFAULT_API = "http://127.0.0.1:8110/v1/chat/completions"
DEFAULT_MODEL = "Qwen2.5-14B-Instruct"
_CONTRACT_KEYS = {"metrics", "min", "max", "all_requests_first_token",
                  "all_requests_streamed", "all_tools_fake", "all_programs_completed",
                  "require_model", "require_backend"}
FIDELITY_GATES = ("off", "record", "warn", "fail", "equiv")

# Volatile per-run fields that must not influence the semantic digest.
# first_token is semantic (first-token presence/timing) and stays in the digest.
# pause from/to are wall-clock runtime timestamps (multi pause is record-only and
# its from/to carries ~1 ms scheduler jitter), so they are normalized out of the
# digest; pause presence/reason/mode/applied remain semantic and are hashed.
# first_token timing (after_s) remains in the digest.
_IGNORE_KEYS = {
    "t", "t_start", "t_end", "ts", "time", "started_at", "finished_at",
    "run_id", "api", "load", "argv", "out_dir", "transcript",
    "transcript_file", "tool_outputs_file", "config_fp",
    "wall_clock_s", "wall_s", "replay_source_run", "replayed",
    "from", "to",
}


def _natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_only(values):
    if not values:
        return None
    out = []
    for v in values:
        for part in str(v).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def resolve_suite(path=None, api=None, model=None):
    spath = os.path.abspath(path or DEFAULT_SUITE)
    with open(spath, encoding="utf-8") as f:
        suite = json.load(f)
    if not isinstance(suite, dict):
        raise SystemExit("[benchmark] suite must be a JSON object: %s" % spath)
    if suite.get("schema") not in SUITE_SCHEMAS_ACCEPTED:
        raise SystemExit("[benchmark] unsupported suite schema: %r" % suite.get("schema"))
    base = os.path.dirname(spath)
    real_cfg = suite.get("real") if isinstance(suite.get("real"), dict) else {}
    resolved_api = (api or os.environ.get("PROGRAM_PROFILING_API") or os.environ.get("HARNESS_API") or real_cfg.get("api")
                    or DEFAULT_API)
    resolved_model = (model or os.environ.get("PROGRAM_PROFILING_MODEL") or os.environ.get("HARNESS_MODEL") or real_cfg.get("model")
                      or DEFAULT_MODEL)
    benches = suite.get("benchmarks")
    if not isinstance(benches, list) or not benches:
        raise SystemExit("[benchmark] suite has no benchmarks: %s" % spath)
    seen = set()
    resolved = []
    for i, b in enumerate(benches):
        if not isinstance(b, dict):
            raise SystemExit("[benchmark] benchmark #%d must be an object" % i)
        bid = b.get("id")
        if not bid or not isinstance(bid, str):
            raise SystemExit("[benchmark] benchmark #%d missing id" % i)
        if bid in seen:
            raise SystemExit("[benchmark] duplicate benchmark id: %s" % bid)
        seen.add(bid)
        engine = b.get("engine", "mock")
        if engine not in ("mock", "real", "multi"):
            raise SystemExit("[benchmark] %s: bad engine %r" % (bid, engine))
        policy = b.get("check_policy", "contract" if engine == "real" else "exact")
        if policy not in ("exact", "contract"):
            raise SystemExit("[benchmark] %s: bad check_policy %r" % (bid, policy))
        contract = b.get("contract")
        if policy == "contract":
            if not isinstance(contract, dict) or not contract:
                raise SystemExit("[benchmark] %s: check_policy=contract requires a contract object" % bid)
            extra = set(contract) - _CONTRACT_KEYS
            if extra:
                raise SystemExit("[benchmark] %s: unknown contract key(s): %s"
                                 % (bid, ", ".join(sorted(extra))))
            for sub in ("metrics", "min", "max"):
                if sub in contract and not isinstance(contract[sub], dict):
                    raise SystemExit("[benchmark] %s: contract.%s must be an object" % (bid, sub))
            for key in ("all_requests_first_token", "all_requests_streamed",
                        "all_tools_fake", "all_programs_completed"):
                if key in contract and not isinstance(contract[key], bool):
                    raise SystemExit("[benchmark] %s: contract.%s must be a bool" % (bid, key))
            for key in ("require_model", "require_backend"):
                if key in contract and not isinstance(contract[key], str):
                    raise SystemExit("[benchmark] %s: contract.%s must be a string" % (bid, key))
        elif contract is not None:
            raise SystemExit("[benchmark] %s: contract given but check_policy is not 'contract'" % bid)
        gate = b.get("fidelity_gate", "fail" if engine == "real" else "record")
        if gate not in FIDELITY_GATES:
            raise SystemExit("[benchmark] %s: bad fidelity_gate %r" % (bid, gate))
        load = b.get("load")
        if not load or not isinstance(load, str):
            raise SystemExit("[benchmark] %s: missing load path" % bid)
        candidates = [os.path.abspath(os.path.join(base, load)),
                      os.path.abspath(os.path.join(REPO_ROOT, load))]
        load_abs = next((c for c in candidates if os.path.isfile(c)), None)
        if load_abs is None:
            raise SystemExit("[benchmark] %s: load not found: %s" % (bid, load))
        rb = dict(b)
        rb["engine"] = engine
        rb["check_policy"] = policy
        rb["fidelity_gate"] = gate
        rb["api"] = b.get("api") or resolved_api
        rb["model"] = b.get("model") or resolved_model
        rb["load_abs"] = load_abs
        rb["load_rel"] = os.path.relpath(load_abs, REPO_ROOT).replace("\\", "/")
        resolved.append(rb)
    out = dict(suite)
    out["_path"] = spath
    out["_dir"] = base
    out["_benchmarks"] = resolved
    out["_api"] = resolved_api
    out["_model"] = resolved_model
    out["_harness_version"] = HARNESS_VERSION
    j1 = suite.get("j1")
    if j1:
        out["_j1_declared"] = j1
        out["_j1"] = None
        for base_dir in (base, REPO_ROOT):
            c = os.path.abspath(os.path.join(base_dir, j1))
            if os.path.isfile(c):
                out["_j1"] = c
                break
        if out["_j1"] is None:
            fallback = os.path.join(HERE, "data", os.path.basename(j1))
            if os.path.isfile(fallback):
                out["_j1"] = fallback
            else:
                # keep going: fidelity will report "untested", and fidelity_gate
                # policy decides whether that blocks the benchmark.
                out["_j1_missing"] = j1
    else:
        out["_j1"] = None
    out["_suite_sha256"] = _sha256_file(spath)
    return out


def _event_files(run_dir):
    top = os.path.join(run_dir, "events.jsonl")
    if os.path.isfile(top):
        return [top]
    return sorted([p for p in
                   (os.path.join(run_dir, d, "events.jsonl") for d in os.listdir(run_dir)
                    if os.path.isdir(os.path.join(run_dir, d)))
                   if os.path.isfile(p)], key=_natural_key)


def _read_events(path):
    """Strictly read an events.jsonl file; corrupt lines are an error, not skipped."""
    events = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    e = json.loads(line)
                except Exception as exc:
                    raise ValueError("%s:%d: invalid JSON (%s)" % (path, ln, exc))
                if not isinstance(e, dict):
                    raise ValueError("%s:%d: event is not a JSON object" % (path, ln))
                events.append(e)
    return events


def _canon_event(ev):
    out = {}
    for k, v in ev.items():
        if k in _IGNORE_KEYS:
            continue
        out[k] = v
    return out


def _detect_kind(files):
    for p in files:
        for e in _read_events(p):
            if "kind" in e and "type" not in e:
                return "multi"
            if "type" in e and "kind" not in e:
                return "loop"
    return "unknown"


def semantic_digest(run_dir):
    """Path/time-independent digest of the canonical event stream."""
    files = _event_files(run_dir)
    if not files:
        raise SystemExit("[benchmark] no event files in %s" % run_dir)
    kind = _detect_kind(files)
    streams = []
    if kind == "multi":
        # multi.py is threaded: event append order and wall-clock fields vary
        # between runs. Canonicalize per-program order by step/kind/payload.
        by_pid = {}
        for p in files:
            for e in _read_events(p):
                pid = str(e.get("pid") or "")
                by_pid.setdefault(pid, []).append(_canon_event(e))
        prio = {"run": -2, "req_start": 0, "first_token": 1, "req_end": 2,
                "tool_start": 3, "tool_end": 4, "pause": 5,
                "program_end": 6, "summary": 99}
        for pid in sorted(by_pid, key=_natural_key):
            def _key(ev):
                k = ev.get("kind")
                step = ev.get("step")
                return (prio.get(k, 50), -1 if k == "run" else
                        (999 if k == "summary" else (step if step is not None else 0.5)),
                        json.dumps(ev, ensure_ascii=False, sort_keys=True))
            streams.append((pid, sorted(by_pid[pid], key=_key)))
    else:
        for p in files:
            rel = os.path.relpath(p, run_dir).replace("\\", "/")
            streams.append((rel, [_canon_event(e) for e in _read_events(p)]))
    h = hashlib.sha256()
    for label, evs in sorted(streams, key=lambda x: _natural_key(x[0])):
        h.update(label.encode("utf-8") + b"\n")
        for canon in evs:
            line = json.dumps(canon, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"))
            h.update(line.encode("utf-8") + b"\n")
    return h.hexdigest()


def summarize_run(run_dir):
    """Return deterministic semantic digest + metrics for one run directory."""
    run_dir = os.path.abspath(run_dir)
    files = _event_files(run_dir)
    if not files:
        raise SystemExit("[benchmark] no event files in %s" % run_dir)
    kind = _detect_kind(files)
    events = []
    for p in files:
        events.extend(_read_events(p))
    metrics = {"engine_kind": kind, "events": len(events)}
    if kind == "loop":
        req = [e for e in events if e.get("type") == "req"]
        tool = [e for e in events if e.get("type") == "tool"]
        pause = [e for e in events if e.get("type") == "pause"]
        proto = [e for e in events if e.get("type") == "protocol_error"]
        reqerr = [e for e in events if e.get("type") == "req_error"]
        fams = {}
        for e in tool:
            name = str(e.get("tool") or "?")
            fams[name] = fams.get(name, 0) + 1
        pause_s = 0.0
        for e in pause:
            if isinstance(e.get("duration_s"), (int, float)):
                pause_s += float(e["duration_s"])
            elif isinstance(e.get("to"), (int, float)) and isinstance(e.get("from"), (int, float)):
                pause_s += float(e["to"]) - float(e["from"])
        summaries = [e for e in events if e.get("type") == "summary"]
        completed = sum(1 for e in summaries if e.get("status") == "completed")
        incomplete = sum(1 for e in summaries if e.get("status") == "incomplete")
        error_programs = sum(1 for e in summaries
                             if e.get("status") in ("req_error", "protocol_errors",
                                                    "error", "failed"))
        outcome_sum = completed + incomplete + error_programs
        retry_events = [e for e in events if e.get("type") == "retry"]
        attempt_total = sum(int(e.get("attempts") or 0) for e in (req + reqerr))
        metrics.update({
            "programs": len(files),
            "req": len(req), "tool": len(tool), "pause": len(pause),
            "protocol_errors": len(proto), "req_errors": len(reqerr),
            "retries": len(retry_events), "attempts": attempt_total,
            "final_events": sum(1 for e in events if e.get("type") == "final"),
            "summaries": len(summaries),
            "completed_programs": completed,
            "incomplete_programs": incomplete,
            "error_programs": error_programs,
            "outcome_programs_sum": outcome_sum,
            "outcome_sum_matches_started": outcome_sum == len(files),
            "tool_model_s_sum": round(sum(float(e.get("dur_model_s") or 0) for e in tool), 6),
            "tool_actual_s_sum": round(sum(float(e.get("dur_actual_s") or 0) for e in tool), 6),
            "tool_failed": sum(1 for e in tool if e.get("failed") or e.get("ok") is False),
            "tool_long30": sum(1 for e in tool if float(e.get("dur_model_s") or 0) >= 30.0),
            "prompt_tokens_sum": sum(int(e.get("prompt_tokens") or 0) for e in req),
            "completion_tokens_sum": sum(int(e.get("completion_tokens") or 0) for e in req),
            "cached_tokens_sum": sum(int(e.get("cached_tokens") or 0) for e in req),
            "first_token_non_null": sum(1 for e in req if e.get("first_token") is not None),
            "streamed_req": sum(1 for e in req if e.get("stream") is True),
            "fake_tool_events": sum(1 for e in tool if e.get("fake_tool") is True),
            "pause_s_sum": round(pause_s, 6),
            "tool_families": dict(sorted(fams.items())),
        })
    elif kind == "multi":
        def k(name):
            return [e for e in events if e.get("kind") == name]
        rs, rq, re_ = k("req_start"), k("req_end"), None
        te, ts = k("tool_end"), k("tool_start")
        pause = k("pause")
        programs = sorted({str(e.get("pid") or "") for e in events if e.get("pid")})
        fams = {}
        for e in te:
            name = str(e.get("tool") or "?")
            fams[name] = fams.get(name, 0) + 1
        metrics.update({
            "programs": len(programs),
            "req": len(rs), "req_end": len(k("req_end")),
            "first_token": len(k("first_token")),
            "first_token_non_null": len(k("first_token")),
            "tool": len(te), "tool_start": len(ts),
            "program_end": len(k("program_end")),
            "completed_programs": len(k("program_end")),
            "incomplete_programs": 0,
            "error_programs": 0,
            "outcome_programs_sum": len(k("program_end")),
            "outcome_sum_matches_started": len(k("program_end")) == len(programs),
            "pause": len(pause),
            "tool_model_s_sum": round(sum(float(e.get("dur_model_s") or 0) for e in te), 6),
            "tool_failed": sum(1 for e in te if e.get("ok") is False),
            "tool_long30": sum(1 for e in te if float(e.get("dur_model_s") or 0) >= 30.0),
            "ctx_max": max([int(e.get("ctx") or 0) for e in rs] or [0]),
            "inf_model_s_sum": round(sum(float(e.get("inf_s") or 0) for e in rs), 6),
            "prompt_tokens_sum": 0, "completion_tokens_sum": 0, "cached_tokens_sum": 0,
            "tool_families": dict(sorted(fams.items())),
            "fake_tool_events": len(te),
        })
    else:
        raise SystemExit("[benchmark] cannot detect event schema in %s" % run_dir)
    return {"engine_kind": kind, "digest": semantic_digest(run_dir),
            "metrics": metrics,
            "event_files": [os.path.relpath(p, run_dir).replace("\\", "/") for p in files]}


def _load_json(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


_PROBE_CACHE = {}


def probe_backend(api, model=None, timeout=5.0):
    key = (str(api or ""), str(model or ""))
    if key not in _PROBE_CACHE:
        _PROBE_CACHE[key] = _backend_info.probe(api, model, timeout=timeout)
    return _PROBE_CACHE[key]


def eval_contract(contract, metrics, run_json=None, backend_info=None):
    """Check a real-backend contract; returns list of error strings (empty = pass)."""
    errors = []
    metrics = metrics or {}
    run_json = run_json or {}
    for k, v in (contract.get("metrics") or {}).items():
        if metrics.get(k) != v:
            errors.append("contract metric %s: expected %r, actual %r"
                          % (k, v, metrics.get(k)))
    for k, v in (contract.get("min") or {}).items():
        actual = metrics.get(k)
        if not isinstance(actual, (int, float)) or actual < v:
            errors.append("contract min %s: expected >= %r, actual %r" % (k, v, actual))
    for k, v in (contract.get("max") or {}).items():
        actual = metrics.get(k)
        if not isinstance(actual, (int, float)) or actual > v:
            errors.append("contract max %s: expected <= %r, actual %r" % (k, v, actual))
    req = metrics.get("req", 0)
    if contract.get("all_requests_first_token"):
        if req <= 0 or metrics.get("first_token_non_null") != req:
            errors.append("contract all_requests_first_token: %s of %s requests had non-null first_token"
                          % (metrics.get("first_token_non_null"), req))
    if contract.get("all_requests_streamed"):
        if req <= 0 or metrics.get("streamed_req") != req:
            errors.append("contract all_requests_streamed: %s of %s requests were streamed"
                          % (metrics.get("streamed_req"), req))
    if contract.get("all_tools_fake"):
        tool = metrics.get("tool", 0)
        if tool <= 0 or metrics.get("fake_tool_events") != tool:
            errors.append("contract all_tools_fake: %s of %s tool events carry fake_tool=true"
                          % (metrics.get("fake_tool_events"), tool))
    if contract.get("all_programs_completed"):
        programs = metrics.get("programs", 0)
        completed = metrics.get("completed_programs", 0)
        if programs <= 0 or completed != programs:
            errors.append("contract all_programs_completed: %s of %s programs completed"
                          % (completed, programs))
    want_model = contract.get("require_model")
    if want_model:
        info = backend_info or {}
        if not info.get("ok"):
            errors.append("contract require_model: backend probe not ok: %s"
                          % ("; ".join(info.get("errors") or []) or "probe failed"))
        got = info.get("requested_model")
        if got != want_model:
            errors.append("contract require_model: expected %r, requested %r"
                          % (want_model, got))
        sel = (info.get("selected_model") or {}).get("id")
        if sel != want_model:
            errors.append("contract require_model: served model %r != %r" % (sel, want_model))
    want_backend = contract.get("require_backend")
    if want_backend and run_json.get("backend") != want_backend:
        errors.append("contract require_backend: expected %r, run.json backend=%r"
                      % (want_backend, run_json.get("backend")))
    if contract.get("require_backend") == "real" and not run_json.get("request"):
        errors.append("contract require_backend=real but run.json has no request block")
    return errors


def _run_one(suite, b, out_root, no_fidelity=False, j1=None):
    run_dir = os.path.join(os.path.abspath(out_root), b["id"])
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    elif os.path.exists(run_dir):
        os.remove(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "run.py"),
           "--load", b["load_abs"], "--engine", b["engine"],
           "--out-dir", os.path.abspath(out_root), "--run-id", b["id"], "--overwrite"]
    if b["engine"] == "real":
        cmd += ["--api", b["api"], "--model", b["model"]]
    if no_fidelity:
        cmd.append("--no-fidelity")
    elif j1:
        cmd += ["--j1", j1]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    result = {
        "benchmark": b["id"], "engine": b["engine"],
        "check_policy": b.get("check_policy", "exact"),
        "load": b["load_rel"], "load_sha256": _sha256_file(b["load_abs"]),
        "returncode": proc.returncode,
        "run_dir": run_dir,
        "run_cmd": cmd[1:],
    }
    if proc.stdout.strip():
        result["run_stdout"] = proc.stdout.strip()[-4000:]
    if proc.stderr.strip():
        result["run_stderr"] = proc.stderr.strip()[-4000:]
    run_json = _load_json(os.path.join(run_dir, "run.json")) or {}
    val_json = _load_json(os.path.join(run_dir, "validation.json")) or {}
    fid_json = _load_json(os.path.join(run_dir, "fidelity.json")) or {}
    rval = run_json.get("validation") or {}
    val_ok = bool(rval.get("ok")) and bool(val_json.get("ok")) \
        if val_json else bool(rval.get("ok"))
    val_errors = rval.get("errors")
    if val_errors is None:
        val_errors = len(val_json.get("errors") or [])
    result["validation_ok"] = val_ok
    result["validation_errors"] = int(val_errors or 0)
    result["validation_warnings"] = int(rval.get("warnings", 0) or 0)
    result["harness_version"] = run_json.get("harness_version")
    result["config_fp"] = run_json.get("config_fp")
    result["run_returncode"] = run_json.get("returncode", proc.returncode)
    if b["engine"] == "real":
        result["backend_info"] = run_json.get("backend_info") or probe_backend(b["api"], b["model"])
        result["request"] = run_json.get("request")
    fsumm = run_json.get("fidelity") or {}
    fsum = fid_json.get("summary") or {}
    fref = fid_json.get("reference") or {}
    result["fidelity"] = {
        "verdict": fsumm.get("verdict") or fsum.get("verdict"),
        "warnings": fsumm.get("warnings", fsum.get("n_warn", 0)),
        "failures": fsumm.get("failures", fsum.get("n_fail", 0)),
        "reference_ok": fsumm.get("reference_ok", fsum.get("reference_ok")),
        "j1_exists": fsumm.get("j1_exists", fref.get("exists")),
        "j1_sha256": fsumm.get("j1_sha256", fref.get("sha256")),
        "report_present": bool(fid_json),
        "error": fsumm.get("error"),
        "equivalence": fsumm.get("equivalence") or (fid_json.get("summary") or {}).get("equivalence"),
    }
    problems = []
    allowed_rcs = list(b.get("allow_returncodes") or [0])
    if result["returncode"] not in allowed_rcs:
        problems.append("run rc=%s" % result["returncode"])
    if result.get("run_returncode") not in (allowed_rcs + [None]):
        problems.append("run.json returncode=%s" % result.get("run_returncode"))
    if not result["validation_ok"]:
        problems.append("validation not ok")
    if result["validation_errors"]:
        problems.append("validation errors=%s" % result["validation_errors"])
    if not result["harness_version"]:
        problems.append("run.json missing harness_version")
    elif result["harness_version"] != HARNESS_VERSION:
        problems.append("run harness_version %r != current %r"
                        % (result["harness_version"], HARNESS_VERSION))
    if not result.get("config_fp"):
        problems.append("run.json missing config_fp")
    if not problems:
        problems.extend(_fidelity_problems(result, b.get("fidelity_gate", "record"), b["id"]))
    try:
        info = summarize_run(run_dir)
    except Exception as exc:
        info = {"digest": None, "metrics": None, "event_files": []}
        problems.append("cannot summarize: %s" % exc)
    if not problems and b.get("check_policy", "exact") == "contract":
        cerr = eval_contract(b.get("contract") or {}, info.get("metrics") or {},
                             run_json, result.get("backend_info"))
        result["contract_errors"] = cerr
        problems.extend(cerr)
    if problems:
        result["error"] = "; ".join(problems)
    if not result.get("error"):
        result["digest"] = info["digest"]
        result["metrics"] = info["metrics"]
        result["event_files"] = info["event_files"]
    with open(os.path.join(run_dir, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
    return result


def cmd_list(suite):
    rows = []
    for b in suite["_benchmarks"]:
        load = _load_json(b["load_abs"]) or {}
        rows.append({"id": b["id"], "engine": b["engine"],
                     "load": b["load_rel"],
                     "programs": load.get("programs"),
                     "turns": load.get("turns"),
                     "description": b.get("description", "")})
    print(json.dumps({"suite": suite.get("name"), "path": suite["_path"],
                      "n_benchmarks": len(rows), "benchmarks": rows},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_run(suite, out_root, only=None, no_fidelity=False, j1=None, fail_fast=False,
            require_real=False):
    benches = suite["_benchmarks"]
    if only:
        wanted = set(only)
        unknown = [x for x in wanted if x not in {b["id"] for b in benches}]
        if unknown:
            raise SystemExit("[benchmark] unknown benchmark id(s): %s" % ", ".join(sorted(unknown)))
        benches = [b for b in benches if b["id"] in wanted]
    os.makedirs(os.path.abspath(out_root), exist_ok=True)
    results = []
    failed = []
    skipped = {}
    for b in benches:
        print("[benchmark] run %s (%s) ..." % (b["id"], b["engine"]), flush=True)
        if b["engine"] == "real":
            info = probe_backend(b["api"], b["model"])
            if not info.get("ok"):
                reason = "real API unavailable at %s: %s" % (
                    b["api"], "; ".join(info.get("errors") or []) or "probe failed")
                if require_real:
                    r = {"benchmark": b["id"], "engine": "real", "error": reason,
                         "returncode": None, "validation_ok": False}
                    results.append(r)
                    failed.append(b["id"])
                    print("[benchmark] %-22s FAIL %s" % (b["id"], reason), flush=True)
                    if fail_fast:
                        break
                    continue
                skipped[b["id"]] = reason
                results.append({"benchmark": b["id"], "engine": "real",
                                "skipped": True, "reason": reason})
                print("[benchmark] %-22s SKIP %s" % (b["id"], reason), flush=True)
                continue
        r = _run_one(suite, b, out_root, no_fidelity=no_fidelity,
                     j1=(j1 or suite.get("_j1")))
        results.append(r)
        status = "ok" if r.get("digest") else "FAIL"
        print("[benchmark] %-22s %s digest=%s" % (b["id"], status, (r.get("digest") or "")[:16]),
              flush=True)
        if status != "ok":
            failed.append(b["id"])
            if fail_fast:
                break
    skip_path = os.path.join(os.path.abspath(out_root), "_skipped.json")
    try:
        with open(skip_path, "w", encoding="utf-8") as f:
            json.dump({"skipped": skipped}, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    summary = {"suite": suite.get("name"), "out_dir": os.path.abspath(out_root),
               "ran": len(results), "failed": failed, "skipped": skipped,
               "results": [{k: r.get(k) for k in
                            ("benchmark", "engine", "digest", "returncode",
                             "validation_ok", "fidelity", "metrics", "error",
                             "skipped", "reason")}
                           for r in results]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failed else 0


def _skipped_ids(out_root):
    data = _load_json(os.path.join(os.path.abspath(out_root), "_skipped.json")) or {}
    return data.get("skipped") if isinstance(data.get("skipped"), dict) else {}


def _inspect_existing(suite, b, out_root):
    run_dir = os.path.join(os.path.abspath(out_root), b["id"])
    run_json = _load_json(os.path.join(run_dir, "run.json"))
    if not os.path.isdir(run_dir) or not _event_files(run_dir):
        return {"benchmark": b["id"], "error": "result dir missing or has no events: %s" % run_dir}
    if not run_json:
        return {"benchmark": b["id"], "error": "run.json missing (cannot verify returncode/validation/version)"}
    ev_files = _event_files(run_dir)
    # Refresh the schema validation from the actual files instead of trusting
    # a validation.json/run.json written earlier by a possibly different code path.
    fresh_val = _schema.validate_paths(ev_files)
    if not fresh_val.get("ok"):
        return {"benchmark": b["id"],
                "error": "fresh schema validation failed: %d error(s): %s"
                         % (len(fresh_val.get("errors") or []),
                            "; ".join(str(x) for x in (fresh_val.get("errors") or [])[:3]))}
    # Verify events.jsonl against the local manifest when one exists.
    for ev_file in ev_files:
        mf = os.path.join(os.path.dirname(ev_file), "manifest.json")
        if os.path.isfile(mf):
            man = _load_json(mf) or {}
            want = man.get("events_sha256")
            got = _sha256_file(ev_file)
            if want and want != got:
                return {"benchmark": b["id"],
                        "error": "events.jsonl sha256 %s != manifest %s"
                                 % (got[:12], str(want)[:12])}
    info = {
        "returncode": run_json.get("returncode"),
        "validation_ok": bool((run_json.get("validation") or {}).get("ok")),
        "validation_errors": int((run_json.get("validation") or {}).get("errors", 0) or 0),
        "validation_warnings": int((run_json.get("validation") or {}).get("warnings", 0) or 0),
        "harness_version": run_json.get("harness_version"),
        "source_sha256": run_json.get("source_sha256"),
        "config_fp": run_json.get("config_fp"),
        "run_load_sha256": run_json.get("load_sha256"),
        "backend": run_json.get("backend"),
        "request": run_json.get("request"),
        "backend_info": run_json.get("backend_info"),
    }
    problems = []
    allowed_rcs = list(b.get("allow_returncodes") or [0])
    if info["returncode"] not in (allowed_rcs + [None]):
        problems.append("run.json returncode=%r" % info["returncode"])
    if not info["validation_ok"]:
        problems.append("validation not ok")
    if info["validation_errors"]:
        problems.append("validation errors=%d" % info["validation_errors"])
    if info["harness_version"] != HARNESS_VERSION:
        problems.append("run harness_version %r != current %r"
                        % (info["harness_version"], HARNESS_VERSION))
    if not info.get("config_fp"):
        problems.append("run.json missing config_fp")
    # A benchmark result is only meaningful for the exact generator source that
    # produced it.  Reject stale/old artifacts whose source fingerprint is
    # missing or differs from the current harness files.
    current_src = source_sha256()
    got_src = run_json.get("source_sha256")
    if not isinstance(got_src, dict):
        problems.append("run.json missing source_sha256 (stale artifact; rerun benchmark)")
    else:
        changed = sorted(k for k, v in current_src.items() if got_src.get(k) != v)
        if changed:
            problems.append("run.json source_sha256 differs from current source: %s"
                            % ", ".join(changed))
    load_sha = _sha256_file(b["load_abs"])
    info["load_sha256"] = load_sha
    if info.get("run_load_sha256") and info["run_load_sha256"] != load_sha:
        problems.append("run load_sha256 differs from current load file")
    if problems:
        return {"benchmark": b["id"], "error": "; ".join(problems)}
    rj_fid = run_json.get("fidelity") or {}
    fid_json = _load_json(os.path.join(run_dir, "fidelity.json")) or {}
    fsum = fid_json.get("summary") or {}
    fref = fid_json.get("reference") or {}
    info["fidelity"] = {
        "verdict": rj_fid.get("verdict") or fsum.get("verdict"),
        "warnings": rj_fid.get("warnings", fsum.get("n_warn", 0)),
        "failures": rj_fid.get("failures", fsum.get("n_fail", 0)),
        "reference_ok": rj_fid.get("reference_ok", fsum.get("reference_ok")),
        "j1_exists": rj_fid.get("j1_exists", fref.get("exists")),
        "j1_sha256": rj_fid.get("j1_sha256", fref.get("sha256")),
        "report_present": bool(fid_json),
        "equivalence": rj_fid.get("equivalence", fsum.get("equivalence")),
    }
    try:
        s = summarize_run(run_dir)
    except Exception as exc:
        return {"benchmark": b["id"], "error": "cannot summarize: %s" % exc}
    info.update({"benchmark": b["id"], "engine": b["engine"], "load": b["load_rel"],
                 "digest": s["digest"], "metrics": s["metrics"],
                 "event_files": s["event_files"]})
    return info


def _fidelity_problems(info, gate, bench_id):
    """Return error strings for the scenario's explicit fidelity_gate policy."""
    gate = gate or "record"
    if gate == "off":
        return []
    fid = info.get("fidelity") or {}
    if not fid.get("report_present"):
        return ["%s: fidelity report missing" % bench_id]
    verdict = fid.get("verdict")
    if gate == "record":
        return []
    if gate == "fail":
        if verdict != "pass":
            return ["%s: fidelity_gate=fail but verdict=%r (warnings=%s failures=%s)"
                    % (bench_id, verdict, fid.get("warnings"), fid.get("failures"))]
        return []
    if gate == "warn":
        if verdict in ("fail", "untested", "skipped", None):
            return ["%s: fidelity_gate=warn but verdict=%r (warnings=%s failures=%s)"
                    % (bench_id, verdict, fid.get("warnings"), fid.get("failures"))]
        return []
    if gate == "equiv":
        eq = fid.get("equivalence") or {}
        eqv = eq.get("verdict")
        if eqv != "equivalent":
            return ["%s: fidelity_gate=equiv but equivalence verdict=%r (%s)"
                    % (bench_id, eqv, eq.get("verdict_reason"))]
        return []
    return ["%s: unknown fidelity_gate %r" % (bench_id, gate)]


def cmd_update_baseline(suite, out_root, baseline_path, only=None, keep_skipped=False,
                        drop_skipped=False):
    benches = suite["_benchmarks"]
    if only:
        wanted = set(only)
        unknown = [x for x in wanted if x not in {b["id"] for b in benches}]
        if unknown:
            raise SystemExit("[benchmark] unknown benchmark id(s) for --only: %s"
                             % ", ".join(sorted(unknown)))
        benches = [b for b in benches if b["id"] in wanted]
    existing = _load_json(baseline_path) or {}
    existing_entries = {}
    if existing.get("schema") in BASELINE_SCHEMAS_ACCEPTED and existing.get("suite") == suite.get("name"):
        existing_entries = dict(existing.get("benchmarks") or {})
    elif existing and existing.get("suite") != suite.get("name"):
        print("[benchmark] baseline suite changed (%r -> %r); rebuilding entries"
              % (existing.get("suite"), suite.get("name")), file=sys.stderr)
    entries = dict(existing_entries)
    errors = []
    dropped_skipped = []
    skipped = _skipped_ids(out_root)
    for b in benches:
        if b["id"] in skipped:
            if keep_skipped and b["id"] in existing_entries:
                print("[benchmark] baseline: preserving existing entry for skipped %s (%s) "
                      "[--keep-skipped]" % (b["id"], skipped[b["id"]]), file=sys.stderr)
                continue
            if drop_skipped:
                if b["id"] in entries:
                    print("[benchmark] baseline: dropping stale/skipped entry for %s (%s) "
                          "[--drop-skipped]" % (b["id"], skipped[b["id"]]), file=sys.stderr)
                    entries.pop(b["id"], None)
                dropped_skipped.append(b["id"])
                continue
            errors.append("%s: skipped, refusing to silently keep/omit baseline entry (%s); "
                          "run it or pass --keep-skipped/--drop-skipped explicitly"
                          % (b["id"], skipped[b["id"]]))
            continue
        info = _inspect_existing(suite, b, out_root)
        if info.get("error"):
            errors.append("%s: %s" % (b["id"], info["error"]))
            continue
        fprob = _fidelity_problems(info, b.get("fidelity_gate", "record"), b["id"])
        if fprob:
            errors.extend(fprob)
            continue
        entry = {
            "engine": b["engine"], "load": b["load_rel"],
            "check_policy": b.get("check_policy", "exact"),
            "fidelity_gate": b.get("fidelity_gate", "record"),
            "allow_returncodes": list(b.get("allow_returncodes") or [0]),
            "load_sha256": info["load_sha256"],
            "digest": info["digest"], "metrics": info["metrics"],
            "harness_version": info.get("harness_version"),
            "source_sha256": info.get("source_sha256"),
            "events_schema": _schema.SCHEMA_VERSION,
            "config_fp": info.get("config_fp"),
            "validation": {"ok": info.get("validation_ok"),
                           "errors": info.get("validation_errors", 0),
                           "warnings": info.get("validation_warnings", 0)},
            "fidelity": info.get("fidelity"),
        }
        if b["engine"] in ("real", "mock", "multi"):
            entry["backend"] = info.get("backend")
        if b.get("check_policy") == "contract":
            entry["contract"] = b.get("contract")
            run_dir = os.path.join(os.path.abspath(out_root), b["id"])
            bj = _load_json(os.path.join(run_dir, "benchmark.json")) or {}
            rj = _load_json(os.path.join(run_dir, "run.json")) or {}
            if b["engine"] == "real":
                entry["backend_info"] = (bj.get("backend_info") or rj.get("backend_info")
                                         or probe_backend(b["api"], b["model"]))
                entry["request"] = bj.get("request") or rj.get("request")
            cerr = eval_contract(entry["contract"], info["metrics"], rj,
                                 entry.get("backend_info"))
            if cerr:
                errors.extend("%s: baseline contract failed: %s" % (b["id"], x)
                              for x in cerr)
                continue
        entries[b["id"]] = entry
    if errors:
        print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2),
              file=sys.stderr)
        return 1
    baseline = {
        "schema": BASELINE_SCHEMA,
        "harness_version": HARNESS_VERSION,
        "suite": suite.get("name"),
        "suite_schema": SUITE_SCHEMA,
        "suite_sha256": suite.get("_suite_sha256"),
        "events_schema": _schema.SCHEMA_VERSION,
        "source_sha256": source_sha256(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "notes": [
        "digest and metrics are path/time-independent; generated by program_profiling/benchmark.py",
            "check_policy=exact compares digest+metrics exactly; check_policy=contract checks structural contract and records reference digest/metrics",
            "suite defines %d scenarios; fidelity_gate counts: %s"
            % (len(suite["_benchmarks"]), ", ".join(
                "%s=%d" % (g, sum(1 for x in suite["_benchmarks"]
                                  if x.get("fidelity_gate", "record") == g))
                for g in FIDELITY_GATES)),
            "fidelity_gate is an explicit per-scenario policy (off|record|warn|fail|equiv); record only requires a fidelity report to exist and does NOT block check (ok=true is a generator-contract result, not a fidelity pass); equiv blocks check unless the sample-gated equivalence verdict is 'equivalent'",
            "entries and baseline include harness_version/events_schema/source_sha256/config_fp; check rejects stale results whose source or config disagrees",
            "update baseline intentionally with: program-profiling benchmark update-baseline --out-dir logs/benchmark",
        ] + (["explicitly dropped skipped scenarios (not verified in this baseline): %s"
              % ", ".join(sorted(dropped_skipped))] if dropped_skipped else []),
        "benchmarks": dict(sorted(entries.items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(baseline_path)), exist_ok=True)
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps({"ok": True, "baseline": os.path.abspath(baseline_path),
                      "benchmarks": sorted(entries)}, ensure_ascii=False, indent=2))
    return 0


def cmd_check(suite, out_root, baseline_path, only=None, do_run=False,
              no_fidelity=False, j1=None, require_real=False, allow_skip=False):
    skipped = {}
    if do_run:
        rc = cmd_run(suite, out_root, only=only, no_fidelity=no_fidelity, j1=j1,
                     require_real=require_real)
        if rc != 0:
            print("[benchmark] check aborted: run failed", file=sys.stderr)
            return 1
        skipped = _skipped_ids(out_root)
    else:
        # A previous `run`/`check --run` records explicitly skipped scenarios
        # (for example an unavailable real endpoint) in _skipped.json.  Honor
        # that record on a plain inspect-only check as well, subject to
        # --allow-skip, so CPU-only CI artifacts remain checkable without --run.
        skipped = _skipped_ids(out_root)
    baseline = _load_json(baseline_path)
    if not baseline or baseline.get("schema") not in BASELINE_SCHEMAS_ACCEPTED:
        print("[benchmark] missing or invalid baseline: %s" % baseline_path, file=sys.stderr)
        return 1
    benches = suite["_benchmarks"]
    if only:
        wanted = set(only)
        benches = [b for b in benches if b["id"] in wanted]
    errors = []
    rows = []
    skipped_rows = {}
    if baseline.get("suite") != suite.get("name"):
        errors.append("baseline suite %r != current suite %r" %
                      (baseline.get("suite"), suite.get("name")))
    if not baseline.get("harness_version"):
        errors.append("baseline missing harness_version (regenerate baseline)")
    elif baseline.get("harness_version") != HARNESS_VERSION:
        errors.append("baseline harness_version %r != current %r"
                      % (baseline.get("harness_version"), HARNESS_VERSION))
    if not baseline.get("events_schema"):
        errors.append("baseline missing events_schema (regenerate baseline)")
    elif baseline.get("events_schema") != _schema.SCHEMA_VERSION:
        errors.append("baseline events_schema %r != current %r"
                      % (baseline.get("events_schema"), _schema.SCHEMA_VERSION))
    base_suite_sha = baseline.get("suite_sha256")
    if not base_suite_sha:
        errors.append("baseline missing suite_sha256 (regenerate baseline)")
    elif base_suite_sha != suite.get("_suite_sha256"):
        errors.append("suite file changed since baseline (sha256 differs); update baseline intentionally")
    if not isinstance(baseline.get("source_sha256"), dict):
        errors.append("baseline missing source_sha256 (regenerate baseline)")
    else:
        current_src = source_sha256()
        changed = sorted(k for k, v in current_src.items()
                         if baseline["source_sha256"].get(k) != v)
        if changed:
            errors.append("baseline source changed since generation: %s; "
                          "rerun/update baseline intentionally" % ", ".join(changed))
    for b in benches:
        if b["id"] in skipped:
            msg = "%s: skipped during run: %s" % (b["id"], skipped[b["id"]])
            if require_real or not allow_skip:
                errors.append(msg + (" (use --allow-skip to explicitly accept skipped scenarios)"
                                     if not require_real else ""))
                rows.append({"id": b["id"], "ok": False, "skipped": True,
                             "error": msg})
            else:
                skipped_rows[b["id"]] = skipped[b["id"]]
                rows.append({"id": b["id"], "ok": True, "skipped": True,
                             "reason": skipped[b["id"]]})
            continue
        base = (baseline.get("benchmarks") or {}).get(b["id"])
        if not base:
            errors.append("%s: missing in baseline" % b["id"])
            rows.append({"id": b["id"], "ok": False, "error": "missing in baseline"})
            continue
        info = _inspect_existing(suite, b, out_root)
        if info.get("error"):
            errors.append("%s: %s" % (b["id"], info["error"]))
            rows.append({"id": b["id"], "ok": False, "error": info["error"]})
            continue
        policy = b.get("check_policy") or base.get("check_policy") or "exact"
        gate = b.get("fidelity_gate", "record")
        fib = info.get("fidelity") or {}
        row = {"id": b["id"], "ok": True, "engine": b["engine"],
               "check_policy": policy, "digest": info["digest"],
               "fidelity": info.get("fidelity"),
               "fidelity_gate": gate, "fidelity_verdict": fib.get("verdict"),
               "fidelity_blocking": gate in ("warn", "fail", "equiv")}
        if not info.get("validation_ok"):
            row["ok"] = False
            errors.append("%s: validation not ok" % b["id"])
        for fp in _fidelity_problems(info, gate, b["id"]):
            row["ok"] = False
            errors.append(fp)
        if info["load_sha256"] != base.get("load_sha256"):
            row["ok"] = False
            errors.append("%s: load file changed (sha256 differs from baseline)" % b["id"])
        if base.get("config_fp") and info.get("config_fp") != base.get("config_fp"):
            row["ok"] = False
            errors.append("%s: run config_fp differs from baseline (code/config changed?)"
                          % b["id"])
        if base.get("fidelity_gate") and base.get("fidelity_gate") != gate:
            row["ok"] = False
            errors.append("%s: fidelity_gate changed since baseline (%s -> %s)"
                          % (b["id"], base.get("fidelity_gate"), gate))
        if policy == "exact":
            if info["digest"] != base.get("digest"):
                row["ok"] = False
                errors.append("%s: semantic digest differs from baseline" % b["id"])
            bmetrics = base.get("metrics") or {}
            m = info["metrics"]
            keys = sorted(set(bmetrics) | set(m))
            diffs = []
            for k in keys:
                if bmetrics.get(k) != m.get(k):
                    diffs.append({"key": k, "baseline": bmetrics.get(k), "actual": m.get(k)})
            if diffs:
                row["ok"] = False
                row["metric_diffs"] = diffs
                errors.append("%s: %d metric(s) differ from baseline: %s" %
                              (b["id"], len(diffs), ", ".join(d["key"] for d in diffs[:8])))
        else:
            contract = b.get("contract")
            base_contract = base.get("contract")
            if not isinstance(contract, dict) or not contract:
                row["ok"] = False
                errors.append("%s: check_policy=contract requires contract in suite" % b["id"])
                contract = {}
            if not isinstance(base_contract, dict) or not base_contract:
                row["ok"] = False
                errors.append("%s: baseline missing contract (regenerate baseline)" % b["id"])
            elif base_contract != contract:
                row["ok"] = False
                errors.append("%s: contract changed since baseline" % b["id"])
            if base.get("check_policy") and base.get("check_policy") != policy:
                row["ok"] = False
                errors.append("%s: check_policy changed since baseline (%s -> %s)"
                              % (b["id"], base.get("check_policy"), policy))
            run_dir = os.path.join(os.path.abspath(out_root), b["id"])
            run_json = _load_json(os.path.join(run_dir, "run.json")) or {}
            binfo = run_json.get("backend_info") or {}
            if not binfo:
                bj = _load_json(os.path.join(run_dir, "benchmark.json")) or {}
                binfo = bj.get("backend_info") or {}
            cerr = eval_contract(contract, info["metrics"], run_json, binfo)
            row["contract_errors"] = cerr
            if cerr:
                row["ok"] = False
                errors.extend("%s: %s" % (b["id"], x) for x in cerr)
            row["digest_differs_from_baseline"] = info["digest"] != base.get("digest")
            row["backend_info"] = {"api": (binfo or {}).get("api"),
                                   "ok": (binfo or {}).get("ok"),
                                   "requested_model": (binfo or {}).get("requested_model"),
                                   "selected_model": ((binfo or {}).get("selected_model") or {}).get("id"),
                                   "server_version": (binfo or {}).get("server_version")}
        rows.append(row)
    fid_gates = sorted({r.get("fidelity_gate") for r in rows if r.get("fidelity_gate")})
    fid_verdicts = {}
    eq_verdicts = {}
    for r in rows:
        v = r.get("fidelity_verdict")
        if v is not None:
            fid_verdicts[v] = fid_verdicts.get(v, 0) + 1
        eqv = ((r.get("fidelity") or {}).get("equivalence") or {}).get("verdict")
        if eqv is not None:
            eq_verdicts[eqv] = eq_verdicts.get(eqv, 0) + 1
    fidelity_summary = {
        "gates": fid_gates,
        "verdict_counts": fid_verdicts,
        "blocking_gates": [g for g in fid_gates if g in ("warn", "fail", "equiv")],
        "equivalence_verdicts": eq_verdicts,
        "note": ("fidelity_gate=record only requires a fidelity report to exist; "
                 "the fidelity verdict is recorded but does NOT block check. "
                 "ok=true/all-passed is a generator-contract result, not a fidelity pass."
                 if fid_gates and all(g in ("record", "off") for g in fid_gates) else
                 "fidelity gates are explicit per scenario; check rows include "
                 "fidelity_gate/fidelity_verdict/fidelity_blocking. gate=equiv requires the "
                 "sample-gated equivalence verdict 'equivalent' (not just a record)."),
    }
    summary = {"ok": not errors, "complete": not skipped_rows,
               "baseline": os.path.abspath(baseline_path),
               "out_dir": os.path.abspath(out_root), "checked": len(rows),
               "skipped": skipped_rows, "fidelity": fidelity_summary,
               "errors": errors, "rows": rows}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="list suite scenarios")
    p.add_argument("--suite", default=DEFAULT_SUITE)
    p = sub.add_parser("run", help="run suite scenarios through program_profiling/run.py")
    p.add_argument("--suite", default=DEFAULT_SUITE)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--api", default=None, help="override real backend API (suite real.api by default)")
    p.add_argument("--model", default=None, help="override real backend model (suite real.model by default)")
    p.add_argument("--require-real", action="store_true",
                   help="fail (instead of skip) if a real backend scenario cannot reach the API")
    p.add_argument("--only", action="append", default=None)
    p.add_argument("--no-fidelity", action="store_true")
    p.add_argument("--j1", default=None)
    p.add_argument("--fail-fast", action="store_true")
    p = sub.add_parser("update-baseline", help="save current results as baseline")
    p.add_argument("--suite", default=DEFAULT_SUITE)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--baseline", default=DEFAULT_BASELINE)
    p.add_argument("--only", action="append", default=None)
    p.add_argument("--keep-skipped", action="store_true",
                   help="explicitly keep old baseline entries for scenarios skipped in this run")
    p.add_argument("--drop-skipped", action="store_true",
                   help="explicitly drop stale baseline entries for scenarios skipped in this run")
    p = sub.add_parser("check", help="compare results against baseline (CI gate)")
    p.add_argument("--suite", default=DEFAULT_SUITE)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--baseline", default=DEFAULT_BASELINE)
    p.add_argument("--api", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--require-real", action="store_true")
    p.add_argument("--allow-skip", action="store_true",
                   help="treat skipped scenarios (e.g. unavailable real API) as non-fatal unless --require-real")
    p.add_argument("--only", action="append", default=None)
    p.add_argument("--run", action="store_true", help="run scenarios before checking")
    p.add_argument("--no-fidelity", action="store_true")
    p.add_argument("--j1", default=None)
    a = ap.parse_args(argv)

    suite = resolve_suite(a.suite, api=getattr(a, "api", None),
                          model=getattr(a, "model", None))
    only = _parse_only(getattr(a, "only", None))
    if a.cmd == "list":
        return cmd_list(suite)
    if a.cmd == "run":
        return cmd_run(suite, a.out_dir, only=only, no_fidelity=a.no_fidelity,
                       j1=a.j1, fail_fast=a.fail_fast, require_real=a.require_real)
    if a.cmd == "update-baseline":
        if a.keep_skipped and a.drop_skipped:
            print("[benchmark] --keep-skipped and --drop-skipped are mutually exclusive",
                  file=sys.stderr)
            return 2
        return cmd_update_baseline(suite, a.out_dir, a.baseline, only=only,
                                   keep_skipped=a.keep_skipped,
                                   drop_skipped=a.drop_skipped)
    if a.cmd == "check":
        return cmd_check(suite, a.out_dir, a.baseline, only=only, do_run=a.run,
                         no_fidelity=a.no_fidelity, j1=a.j1, require_real=a.require_real,
                         allow_skip=a.allow_skip)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
