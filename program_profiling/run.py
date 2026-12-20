# -*- coding: utf-8 -*-
"""Unified Program Profiling runner for the CPU/mock and real-LLM main paths.

One entry point resolves a load file (``program_profiling/loads/*.json``), applies its
base fields and per-program ``program_profiles``, fans out to ``loop.py``
(mock or real streaming backend, fake tools) or ``multi.py`` (fully synthetic
threaded runner), writes a top-level reproducibility manifest, and validates
the emitted events against ``events_schema``.

Layout (``--out-dir OUT --run-id RUN``):

    loop engine:   OUT/RUN/p0/events.jsonl, p1/...
                   OUT/RUN/p0/manifest.json, transcript.jsonl, tool_outputs.jsonl
    multi engine:  OUT/RUN/events.jsonl, manifest.json
    always:        OUT/RUN/run.json, OUT/RUN/validation.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import events_schema as _schema  # noqa: E402
import fidelity as _fidelity  # noqa: E402
try:
    from program_profiling.version import HARNESS_VERSION, source_sha256  # noqa: E402
    from program_profiling import backend_info as _backend_info  # noqa: E402
    from program_profiling import arrival as _arrival  # noqa: E402
    from program_profiling.tasks import (  # noqa: E402
        TASKS as _TASKS, materialize as _materialize_task, pick as _pick_task)
except Exception:
    from version import HARNESS_VERSION, source_sha256  # noqa: E402
    import backend_info as _backend_info  # noqa: E402
    import arrival as _arrival  # noqa: E402
    from tasks import (  # noqa: E402
        TASKS as _TASKS, materialize as _materialize_task, pick as _pick_task)


# Keys the real-inference loop path accepts for load compatibility but does
# not consume (it has no synthetic arrivals/pauses/inference model).
_LOOP_IGNORED_KEYS = {
    "l0", "growth", "growth_sigma", "inf_s", "inf_ctx_us", "dur_jitter",
    "fail_scale", "tool_mix", "arrival_model", "arrival_rate", "arrival_shape",
    "pause_model", "pause_prob", "pause_median", "pause_lo", "pause_hi",
    "pause_sigma", "pause_cap", "shared_prefix", "out_dir",
    "trajectory_model", "min_turns", "length_model", "max_tools_per_turn",
}
_MULTI_KNOWN_KEYS = {
    "name", "desc", "workload", "scenario", "programs", "turns", "seed",
    "dur_jitter", "l0", "growth", "growth_sigma", "inf_s", "inf_ctx_us",
    "time_scale", "max_tool_s", "p_fail", "fail_scale", "out_dir",
    "pause_port", "arrival_model", "arrival_rate", "arrival_shape",
    "pause_model", "pause_prob", "pause_median", "pause_lo", "pause_hi",
    "pause_sigma", "pause_cap", "tool_mix", "shared_prefix", "tool_time",
    "tool_time_model", "tool_time_scale", "long_tool_prob",
    "long_tool_threshold", "long_tool_median", "long_tool_sigma",
    "tool_time_config", "program_profiles", "profiles", "pause_samples",
    "pause_empirical", "trajectory_model", "min_turns", "length_model",
    "max_tools_per_turn", "pairing", "repeats",
}
_MULTI_PROFILE_KEYS = {
    "name", "tool_time_model", "tool_time_scale", "long_tool_prob",
    "long_tool_threshold", "long_tool_median", "long_tool_sigma",
    "tool_time_config", "inf_s", "inf_ctx_us", "growth", "growth_sigma",
    "l0", "max_tool_s", "turns", "dur_jitter", "p_fail", "fail_scale",
}
_LOOP_PROFILE_KEYS = {
    "name", "turns", "max_steps", "tool_time_model", "tool_time_scale",
    "long_tool_prob", "long_tool_threshold", "long_tool_median",
    "long_tool_sigma", "tool_time_config", "time_scale", "max_tool_s",
    "p_fail", "task_set", "task", "max_tokens", "min_steps",
    "min_requests", "min_tools", "growth_words", "ctx_prefix", "joint_outcome",
}
_LOOP_KNOWN_KEYS = {
    "name", "desc", "workload", "scenario", "programs", "seed", "turns",
    "max_steps", "min_steps", "min_requests", "min_tools", "growth_words",
    "ctx_prefix", "max_tokens", "max_tool_s", "p_fail", "time_scale",
    "tool_time_model", "tool_time_scale", "long_tool_prob",
    "long_tool_threshold", "long_tool_median", "long_tool_sigma",
    "tool_time_config", "tool_time", "program_profiles", "profiles", "api",
    "model", "task", "task_set", "task_ids", "profile", "arrival_offsets_s",
    "arrival_offsets", "profiles", "joint_outcome",
    "pairing", "repeats",
} | _LOOP_IGNORED_KEYS
_PLAN_EFFECTIVE_KEYS = (
    "workload", "task", "task_set", "task_ids", "turns", "max_steps", "min_steps",
    "min_requests", "min_tools", "time_scale", "inf_s", "inf_ctx_us", "l0",
    "growth", "growth_sigma", "max_tool_s", "p_fail", "fail_scale",
    "tool_time_model", "tool_time_scale", "tool_time_config", "tool_mix",
    "long_tool_prob", "long_tool_threshold", "long_tool_median",
    "long_tool_sigma", "max_tokens", "growth_words", "ctx_prefix",
    "arrival_model", "arrival_rate", "arrival_shape", "pause_model",
    "pause_prob", "pause_median", "pause_lo", "pause_hi", "pause_sigma",
    "pause_cap", "shared_prefix", "trajectory_model", "min_turns",
    "length_model", "max_tools_per_turn",
)


def _program_profiles(raw):
    ps = raw.get("program_profiles")
    if ps is None:
        ps = raw.get("profiles")
    if isinstance(ps, list) and all(isinstance(p, dict) for p in ps) and ps:
        return ps
    return []


def _merged_effective(raw, profile):
    eff = {k: v for k, v in raw.items() if k in _PLAN_EFFECTIVE_KEYS}
    for k, v in (profile or {}).items():
        if k in _PLAN_EFFECTIVE_KEYS:
            eff[k] = v
    return eff


def _parse_offsets(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        txt = str(value).strip()
        if not txt:
            return None
        try:
            items = json.loads(txt)
            if not isinstance(items, list):
                items = [x for x in txt.split(",") if x.strip() != ""]
        except Exception:
            items = [x for x in txt.split(",") if x.strip() != ""]
    out = []
    for x in items:
        if isinstance(x, bool):
            raise SystemExit("[run] arrival offsets must be numbers, got %r" % (x,))
        try:
            v = float(x)
        except (TypeError, ValueError):
            raise SystemExit("[run] arrival offsets must be numbers, got %r" % (x,))
        if v < 0:
            raise SystemExit("[run] arrival offsets must be >= 0, got %r" % (x,))
        out.append(round(v, 3))
    return out


def _sha256(path):
    if not path:
        return None
    p = os.path.abspath(path)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, cwd=HERE).stdout.strip()
    except Exception:
        return ""


def _load_spec(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise SystemExit("[run] load file must be a JSON object: %s" % path)
    try:
        from program_profiling import workload as _workload
    except Exception:
        import workload as _workload
    return raw, _workload.normalize(raw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load", required=True, help="load JSON or built-in name (e.g. heterogeneous-flow)")
    ap.add_argument("--engine", choices=["mock", "real", "multi"], default="mock",
                    help="mock = loop.py --mock, real = loop.py streaming real LLM, multi = synthetic multi.py")
    ap.add_argument("--out-dir", default="logs")
    ap.add_argument("--run-id", default="run")
    ap.add_argument("--seed", type=int, default=None, help="override seed (default: from load)")
    ap.add_argument("--programs", type=int, default=None, help="override program count")
    ap.add_argument("--jobs", type=int, default=None,
                    help="max loop programs to run concurrently (default: programs for real, 1 for mock)")
    ap.add_argument("--max-steps", type=int, default=None, help="override loop step count")
    ap.add_argument("--api", default=(os.environ.get("PROGRAM_PROFILING_API")
        or os.environ.get("HARNESS_API") or "http://127.0.0.1:8110/v1/chat/completions"))
    ap.add_argument("--model", default=(os.environ.get("PROGRAM_PROFILING_MODEL")
        or os.environ.get("HARNESS_MODEL") or "Qwen2.5-14B-Instruct"))
    ap.add_argument("--request-timeout", type=float,
                    default=float(os.environ.get("PROGRAM_PROFILING_REQUEST_TIMEOUT")
                                  or os.environ.get("HARNESS_REQUEST_TIMEOUT", "600")))
    ap.add_argument("--max-retries", type=int,
                    default=int(os.environ.get("PROGRAM_PROFILING_MAX_RETRIES")
                                or os.environ.get("HARNESS_MAX_RETRIES", "2")))
    ap.add_argument("--retry-backoff", type=float,
                    default=float(os.environ.get("PROGRAM_PROFILING_RETRY_BACKOFF")
                                  or os.environ.get("HARNESS_RETRY_BACKOFF", "1.0")))
    ap.add_argument("--non-stream", action="store_true",
                    help="real engine: request non-streaming chat completions (no TTFT/first_token)")
    ap.add_argument("--transcript", action="store_true",
                    help="loop engine: save full request/response JSONL + full fake tool outputs")
    ap.add_argument("--no-validate", action="store_true", help="skip events_schema validation")
    ap.add_argument("--j1", default=None,
                    help="J1 reference JSONL for fidelity (default: packaged data/j1-real-tools-v3.jsonl)")
    ap.add_argument("--no-fidelity", action="store_true",
                    help="skip fidelity drift report (fidelity.json/fidelity.md)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing run directory (default: keep it and refuse to overwrite)")
    ap.add_argument("--arrival-offsets", default=None,
                    help="real engine: comma-separated program start offsets in seconds (one per program)")
    ap.add_argument("--arrival-model", choices=["sync", "poisson", "bursty"], default=None,
                    help="real engine: generate reproducible start offsets (default: load or sync)")
    ap.add_argument("--arrival-rate", type=float, default=None,
                    help="real engine: arrivals per minute for poisson/bursty")
    ap.add_argument("--arrival-shape", type=float, default=None,
                    help="real engine: gamma shape for bursty arrivals")
    ap.add_argument("--dry-run", action="store_true", help="print resolved commands, run nothing")
    a = ap.parse_args(argv)

    load_path = os.path.abspath(a.load)
    if not os.path.exists(load_path):
        raise SystemExit("[run] load file not found: %s" % load_path)
    if a.engine == "multi" and a.max_steps is not None:
        raise SystemExit("[run] --max-steps is only supported with --engine mock/real")
    if a.engine == "multi" and a.transcript:
        raise SystemExit("[run] --transcript is only supported with --engine mock/real")
    if a.jobs is not None and a.jobs < 1:
        raise SystemExit("[run] --jobs must be >= 1")
    if a.engine != "real" and any(x is not None for x in (
            a.arrival_offsets, a.arrival_model, a.arrival_rate, a.arrival_shape)):
        raise SystemExit("[run] --arrival-* is only supported with --engine real")
    if a.non_stream and a.engine != "real":
        raise SystemExit("[run] --non-stream is only supported with --engine real")
    raw, spec = _load_spec(load_path)
    profiles = _program_profiles(raw)
    pairing = str(raw.get("pairing", "cycle") or "cycle")
    if pairing not in ("cycle", "cross"):
        raise SystemExit("[run] pairing must be 'cycle' or 'cross', got %r" % (pairing,))
    if pairing == "cross" and a.engine not in ("mock", "real"):
        raise SystemExit("[run] pairing=cross is only supported with --engine mock/real")
    cross_tasks = None
    cross_plan = None
    repeats = None
    if pairing == "cross":
        _raw_tids = raw.get("task_ids")
        if _raw_tids:
            _tids = [str(x) for x in _raw_tids if str(x)]
        else:
            _tset = raw.get("task_set") or "all"
            if _tset == "all":
                _tids = [str(t.get("id")) for t in _TASKS]
            elif _tset == "single":
                _tids = ["unit"]
            elif _tset == "e2e":
                _tids = ["pytest_e2e"]
            else:
                raise SystemExit("[run] pairing=cross requires task_ids or task_set all/single/e2e")
        _by_id = {str(t.get("id")): t for t in _TASKS}
        if not _tids:
            raise SystemExit("[run] pairing=cross requires at least one task id")
        _unknown = [x for x in _tids if x not in _by_id]
        if _unknown:
            raise SystemExit("[run] unknown task_ids: %s" % ",".join(_unknown))
        _nprof = len(profiles) or 1
        _cells = len(_tids) * _nprof
        _rep_raw = raw.get("repeats")
        if _rep_raw is None:
            if a.programs is None:
                raise SystemExit("[run] pairing=cross requires repeats (or --programs as a multiple of cells)")
            if a.programs % _cells:
                raise SystemExit("[run] --programs %d is not a multiple of cross cells %d"
                                 % (a.programs, _cells))
            repeats = a.programs // _cells
        else:
            try:
                repeats = int(_rep_raw)
            except (TypeError, ValueError):
                raise SystemExit("[run] repeats must be an integer, got %r" % (_rep_raw,))
        if repeats < 1:
            raise SystemExit("[run] repeats must be >= 1")
        total = _cells * repeats
        if raw.get("programs") is not None:
            try:
                _rp = int(raw.get("programs"))
            except (TypeError, ValueError):
                raise SystemExit("[run] programs must be an integer, got %r" % (raw.get("programs"),))
            if _rp != total:
                raise SystemExit("[run] programs=%d does not match cross matrix %d tasks x %d profiles x %d repeats = %d"
                                 % (_rp, len(_tids), _nprof, repeats, total))
        if a.programs is not None and a.programs != total:
            raise SystemExit("[run] --programs %d does not match cross matrix %d x %d x %d = %d"
                             % (a.programs, len(_tids), _nprof, repeats, total))
        programs = total
        cross_tasks = _tids
        cross_plan = [(tid, pidx, rep) for rep in range(repeats)
                      for tid in _tids for pidx in range(_nprof)]
    else:
        raw_prog = raw.get("programs", raw.get("n_programs", 3))
        if raw_prog is None:
            base_prog = 3
        else:
            try:
                base_prog = int(raw_prog)
            except (TypeError, ValueError):
                raise SystemExit("[run] programs must be an integer, got %r" % (raw_prog,))
        programs = a.programs if a.programs is not None else base_prog
    if programs < 1:
        raise SystemExit("[run] programs must be >= 1")
    jobs = (programs if a.engine == "real" else 1) if a.jobs is None else min(a.jobs, programs)
    seed = a.seed if a.seed is not None else int(raw.get("seed", 0) or 0)
    run_dir = os.path.join(os.path.abspath(a.out_dir), a.run_id)
    log_dir = os.path.join(run_dir, "run.log")
    # Resolve the real-engine arrival plan before building commands so the
    # dry-run plan and the executed manifest are the same object.
    arrival_offsets = [0.0] * programs
    arrival_plan = None
    if a.engine == "real":
        explicit = _parse_offsets(a.arrival_offsets)
        arr_source = "cli"
        if explicit is None:
            explicit = _parse_offsets(raw.get("arrival_offsets_s", raw.get("arrival_offsets")))
            arr_source = "load"
        if explicit is not None:
            if len(explicit) != programs:
                raise SystemExit("[run] arrival offsets count %d != programs %d"
                                 % (len(explicit), programs))
            arrival_offsets = explicit
            arrival_plan = {"mode": "explicit", "source": arr_source,
                            "offsets_s": arrival_offsets}
        else:
            model = a.arrival_model or raw.get("arrival_model") or "sync"
            if model not in ("sync", "poisson", "bursty"):
                raise SystemExit("[run] unknown arrival_model: %r" % (model,))
            rate = float(a.arrival_rate if a.arrival_rate is not None
                         else raw.get("arrival_rate", 2.0))
            shape = float(a.arrival_shape if a.arrival_shape is not None
                          else raw.get("arrival_shape", 2.0))
            if rate <= 0:
                raise SystemExit("[run] --arrival-rate must be > 0")
            if shape <= 0:
                raise SystemExit("[run] --arrival-shape must be > 0")
            arrival_offsets = _arrival.offsets(random.Random(seed), model, programs, rate, shape)
            arrival_plan = {"mode": "generated", "model": model,
                            "rate_per_min": rate, "shape": shape,
                            "rng_seed": seed, "offsets_s": arrival_offsets}
    elif a.engine == "multi":
        arrival_plan = {"mode": "engine-managed", "source": "multi.py load/CLI",
                        "model": raw.get("arrival_model", "sync"),
                        "rate_per_min": raw.get("arrival_rate", 2.0),
                        "shape": raw.get("arrival_shape", 2.0)}

    programs_plan = []
    for i in range(programs):
        if pairing == "cross":
            _tid, _pidx, _rep = cross_plan[i]
            prof = profiles[_pidx] if profiles else {}
            prof_index = _pidx
            seed_i = (seed * 1000 + _rep) if a.engine in ("mock", "real") else seed
        else:
            _tid = _pidx = _rep = None
            prof = profiles[i % len(profiles)] if profiles else {}
            prof_index = (i % len(profiles)) if profiles else i
            seed_i = (seed * 1000 + i) if a.engine in ("mock", "real") else seed
        eff = _merged_effective(raw, prof)
        if a.engine in ("mock", "real"):
            if a.max_steps is not None:
                eff["max_steps"] = a.max_steps
            if "min_requests" not in eff and "min_steps" in eff:
                try:
                    eff["min_requests"] = max(0, int(eff.get("min_steps") or 0))
                except (TypeError, ValueError):
                    pass
            if "min_tools" not in eff:
                eff["min_tools"] = 0
            if "joint_outcome" not in eff:
                eff["joint_outcome"] = True
            prof_keys = _LOOP_PROFILE_KEYS
            ignored = set()
            for k in raw:
                if k not in {"name", "desc", "workload", "scenario"} and (
                        k in _LOOP_IGNORED_KEYS or k not in _LOOP_KNOWN_KEYS):
                    ignored.add(k)
            ignored.update(k for k in prof if k != "name" and k not in prof_keys)
        else:
            prof_keys = _MULTI_PROFILE_KEYS
            ignored = set()
            for k in raw:
                if k not in {"name", "desc", "workload", "scenario"} and k not in _MULTI_KNOWN_KEYS:
                    ignored.add(k)
            ignored.update(k for k in prof if k != "name" and k not in prof_keys)
        task = ((eff.get("task") or _tid) if pairing == "cross" else
                (eff.get("task") or eff.get("task_set") or raw.get("task")
                 or raw.get("task_set") or raw.get("name") or os.path.basename(load_path)))
        entry = {
            "program_id": "p%d" % i,
            "profile_index": prof_index,
            "profile": prof.get("name", "base"),
            "task": task,
            "seed": seed_i,
            "planned_offset_s": arrival_offsets[i] if a.engine == "real" else 0.0,
            "effective": eff,
            "ignored_fields": sorted(ignored),
        }
        if pairing == "cross":
            entry["pairing"] = "cross"
            entry["replicate"] = _rep
        if a.engine in ("mock", "real"):
            if pairing == "cross":
                _base = next(t for t in _TASKS if str(t.get("id")) == _tid)
                _mat = _materialize_task(_base, seed=seed_i, pid_index=0)
            else:
                _ts = eff.get("task_set") or "all"
                _base = _pick_task(_ts, random.Random(seed_i), i, eff.get("task_ids"))
                _mat = _materialize_task(_base, seed=seed_i, pid_index=i)
            _prompt = eff.get("task") or _mat.get("prompt") or _mat.get("text") or ""
            entry.update({
                "task_id": _mat.get("id"),
                "task_repo": _mat.get("repo"),
                "task_issue": _mat.get("issue_id"),
                "task_branch": _mat.get("branch"),
                "task_base_commit": _mat.get("base_commit"),
                "task_variant": _mat.get("variant"),
                "prompt_sha256": hashlib.sha256(_prompt.encode("utf-8")).hexdigest(),
            })
        programs_plan.append(entry)
    consumed_raw = (_LOOP_KNOWN_KEYS - _LOOP_IGNORED_KEYS) if a.engine in ("mock", "real") \
        else _MULTI_KNOWN_KEYS
    meta_keys = {"name", "desc", "workload", "scenario", "program_profiles", "profiles"}
    unused_load_fields = sorted(k for k in raw if k not in consumed_raw and k not in meta_keys)
    unused_profile_fields = sorted(set(
        k for prof in profiles for k in prof if k != "name"
        and k not in (_LOOP_PROFILE_KEYS if a.engine in ("mock", "real") else _MULTI_PROFILE_KEYS)
    ))

    cmds = []
    if a.engine in ("mock", "real"):
        loop_py = os.path.join(HERE, "loop.py")
        for i in range(programs):
            if pairing == "cross":
                _tid, _pidx, _rep = cross_plan[i]
                _seed_arg = seed * 1000 + _rep
            else:
                _tid = None
                _pidx = i
                _seed_arg = seed * 1000 + i
            cmd = [sys.executable, loop_py, "--programs", "1",
                   "--program-id", "p%d" % i,
                   "--out-dir", os.path.abspath(a.out_dir),
                   "--run-id", a.run_id,
                   "--load", load_path,
                   "--profile-index", str(_pidx),
                   "--seed", str(_seed_arg)]
            if _tid:
                cmd += ["--task-id", _tid]
            if a.max_steps is not None:
                cmd += ["--max-steps", str(a.max_steps)]
            if a.engine == "mock":
                cmd += ["--mock"]
            else:
                cmd += ["--api", a.api, "--model", a.model]
                cmd += ["--request-timeout", str(a.request_timeout),
                        "--max-retries", str(a.max_retries),
                        "--retry-backoff", str(a.retry_backoff)]
                if a.non_stream:
                    cmd += ["--non-stream"]
            if a.transcript:
                cmd += ["--transcript"]
            cmds.append(cmd)
    else:
        multi_py = os.path.join(HERE, "multi.py")
        cmd = [sys.executable, multi_py, "--load", load_path,
               "--programs", str(programs), "--seed", str(seed),
               "--out-dir", run_dir]
        cmds.append(cmd)

    existing_dir = os.path.exists(run_dir)
    source_sha = source_sha256()
    _cfg_view = {
        "engine": a.engine,
        "backend": {"mock": "mock", "real": "real", "multi": "synthetic"}[a.engine],
        "fake_tools": True,
        "clock": ("monotonic-relative-t0" if a.engine == "multi" else "unix-epoch"),
        "load_sha256": _sha256(load_path),
        "seed": seed, "harness_version": HARNESS_VERSION,
        "programs": programs, "jobs": jobs,
        "pairing": pairing, "repeats": repeats,
        "source_sha256": source_sha,
        "request": ({"api": a.api, "model": a.model,
                     "request_timeout": a.request_timeout,
                     "max_retries": a.max_retries, "retry_backoff": a.retry_backoff,
                     "non_stream": bool(a.non_stream)}
                    if a.engine == "real" else None),
        "plan": programs_plan,
        "unused_load_fields": unused_load_fields,
        "unused_profile_fields": unused_profile_fields,
        "arrival_plan": arrival_plan,
    }
    config_fp = hashlib.sha256(
        json.dumps(_cfg_view, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if a.dry_run:
        print(json.dumps({
            "load": load_path, "engine": a.engine, "programs": programs,
            "jobs": jobs, "seed": seed, "run_dir": run_dir,
            "pairing": pairing, "repeats": repeats,
            "config_fp": config_fp,
            "profiles": len(profiles),
            "plan": programs_plan,
            "unused_load_fields": unused_load_fields,
            "unused_profile_fields": unused_profile_fields,
            "arrival_plan": arrival_plan,
            "commands": cmds,
            "existing_dir": existing_dir,
            "overwrite": bool(a.overwrite),
        }, ensure_ascii=False, indent=2))
        return 0

    # A run directory is kept by default: refuse to mix a new run with old
    # transcripts/events unless the user explicitly asks to replace it.
    if existing_dir:
        if not a.overwrite:
            raise SystemExit("[run] output directory already exists: %s "
                             "(use --overwrite to replace it)" % run_dir)
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)
        else:
            os.remove(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    rc = 0
    started = time.time()
    started_at_epoch = started
    sub_rcs = []

    def _run_loop_cmd(item):
        # Capture each command's output separately so concurrent programs do
        # not interleave inside run.log; the caller writes it in command order.
        cmd, delay = item if isinstance(item, tuple) else (item, 0.0)
        dispatch_start = time.time() - started
        queue_wait = max(0.0, dispatch_start - delay)
        wait_s = delay - dispatch_start
        if wait_s > 0:
            time.sleep(wait_s)
        actual_start = time.time() - started
        proc = subprocess.run(cmd, cwd=os.path.dirname(HERE), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)
        actual_end = time.time() - started
        return (proc.returncode, proc.stdout, round(actual_start, 3),
                round(actual_end, 3), round(dispatch_start, 3),
                round(queue_wait, 3), round(max(0.0, wait_s), 3))

    launch_items = []
    for i, cmd in enumerate(cmds):
        delay = arrival_offsets[i] if (a.engine == "real" and i < len(arrival_offsets)) else 0.0
        launch_items.append((cmd, delay))

    with open(log_dir, "w", encoding="utf-8") as lf:
        if jobs > 1 and len(cmds) > 1:
            # R01: real loop programs are launched concurrently so their engine
            # requests genuinely overlap. Each program still owns its pN/ dir
            # and seed, so per-program output remains deterministic.
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(jobs, len(cmds))) as pool:
                results = list(pool.map(_run_loop_cmd, launch_items))
        else:
            results = [_run_loop_cmd(item) for item in launch_items]
        for cmd, (code, output, _st, _en, _dp, _qw, _sw) in zip(cmds, results):
            lf.write("$ " + " ".join(cmd) + "\n")
            if output:
                lf.write(output)
                if not output.endswith("\n"):
                    lf.write("\n")
            sub_rcs.append(code)
            lf.write("[exit %s]\n" % code)
            lf.flush()
            if code != 0 and rc == 0:
                rc = code
    duration_s = round(time.time() - started, 3)

    def _first_request_info(event_path):
        """Return (first_req_time, by_pid) from loop or multi event files."""
        by_pid = {}
        try:
            with open(event_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(e, dict):
                        continue
                    kind = e.get("kind") or e.get("type")
                    if kind in ("req", "req_start"):
                        t = (e.get("t_start") if kind == "req"
                             and e.get("t_start") is not None else e.get("t"))
                        pid = e.get("pid")
                        if isinstance(t, (int, float)) and isinstance(pid, str):
                            prev = by_pid.get(pid)
                            if prev is None or t < prev:
                                by_pid[pid] = t
        except OSError:
            pass
        return by_pid

    launch_records = []
    for i, (cmd, (code, output, actual_start, actual_end, dispatch_start,
                   queue_wait, schedule_wait)) in enumerate(zip(cmds, results)):
        planned = (arrival_offsets[i] if (a.engine == "real" and i < len(arrival_offsets))
                   else 0.0)
        ev_path = (os.path.join(run_dir, "p%d" % i, "events.jsonl")
                   if a.engine in ("mock", "real") else os.path.join(run_dir, "events.jsonl"))
        first_by_pid = _first_request_info(ev_path) if os.path.exists(ev_path) else {}
        if a.engine in ("mock", "real"):
            pid_key = "p%d" % i
            first_t = first_by_pid.get(pid_key)
            if first_t is None and len(first_by_pid) == 1:
                first_t = next(iter(first_by_pid.values()))
            process_startup = (round(first_t - (started_at_epoch + actual_start), 3)
                               if isinstance(first_t, (int, float)) else None)
        else:
            first_t = None
            process_startup = None
        first_by_pid_rel = None
        if a.engine == "multi" and first_by_pid:
            # multi's clock is monotonic-relative-t0; add the subprocess launch
            # offset to approximate the parent's wall-clock first request.
            first_by_pid_rel = {k: round(actual_start + float(v), 3)
                                for k, v in sorted(first_by_pid.items())}
        launch_records.append({
            "program_id": ("p%d" % i) if a.engine in ("mock", "real") else None,
            "planned_start_s": planned,
            "dispatch_start_s": dispatch_start,
            "queue_wait_s": round(queue_wait, 3),
            "schedule_wait_s": round(schedule_wait, 3),
            "process_start_s": actual_start,
            "actual_start_s": actual_start,
            "launch_skew_s": round(actual_start - planned, 3),
            "duration_s": round(actual_end - actual_start, 3),
            "ended_s": actual_end,
            "first_request_time": first_t,
            "process_startup_s": process_startup,
            "first_request_by_program": first_by_pid_rel,
            "returncode": code,
        })

    if a.engine in ("mock", "real"):
        expected_event_files = [os.path.join(run_dir, "p%d" % i, "events.jsonl")
                                for i in range(programs)]
    else:
        expected_event_files = [os.path.join(run_dir, "events.jsonl")]
    event_files = [p for p in expected_event_files if os.path.exists(p)]
    missing_event_files = [p for p in expected_event_files if not os.path.exists(p)]

    validation = {"schema": _schema.SCHEMA_VERSION, "ok": None, "files": [],
                  "errors": [], "warnings": []}
    if not a.no_validate:
        if event_files:
            validation = _schema.validate_paths(event_files)
        for p in missing_event_files:
            validation["errors"].append("missing events.jsonl: %s"
                                        % os.path.relpath(p, run_dir))
        if missing_event_files or not event_files:
            validation["ok"] = False
            if not event_files:
                validation["errors"].append("no events.jsonl produced")
        if validation.get("errors"):
            rc = rc or 1
        with open(os.path.join(run_dir, "validation.json"), "w", encoding="utf-8") as f:
            json.dump(validation, f, ensure_ascii=False, indent=2)

    fidelity_summary = {"verdict": "skipped", "reason": "--no-fidelity"} if a.no_fidelity else None
    if not a.no_fidelity and event_files:
        try:
            frep = _fidelity.build_report(run_dir, a.j1)
            with open(os.path.join(run_dir, "fidelity.json"), "w", encoding="utf-8") as f:
                json.dump(frep, f, ensure_ascii=False, indent=2)
            with open(os.path.join(run_dir, "fidelity.md"), "w", encoding="utf-8") as f:
                f.write(_fidelity.render_markdown(frep))
            fs = frep.get("summary") or {}
            fidelity_summary = {
                "report": "fidelity.json", "markdown": "fidelity.md",
                "verdict": fs.get("verdict"),
                "verdict_reason": fs.get("verdict_reason"),
                "reference_ok": fs.get("reference_ok"),
                "j1_path": (frep.get("reference") or {}).get("path"),
                "j1_exists": (frep.get("reference") or {}).get("exists"),
                "j1_rows": (frep.get("reference") or {}).get("rows"),
                "j1_sha256": (frep.get("reference") or {}).get("sha256"),
                "warnings": fs.get("n_warn", fs.get("warnings", 0)),
                "failures": fs.get("n_fail", fs.get("failures", 0)),
                "equivalence": fs.get("equivalence"),
            }
        except Exception as exc:  # fidelity must never hide the run result
            fidelity_summary = {"error": "%s: %s" % (type(exc).__name__, exc)}
            print("[run] warning: fidelity report failed: %s" % exc, file=sys.stderr)

    run_manifest = {
        "schema": _schema.SCHEMA_VERSION, "kind": "run/v1",
        "harness_version": HARNESS_VERSION,
        "engine": a.engine, "backend": {"mock": "mock", "real": "real", "multi": "synthetic"}[a.engine],
        "fake_tools": True, "clock": ("monotonic-relative-t0" if a.engine == "multi" else "unix-epoch"),
        "load": load_path, "load_sha256": _sha256(load_path),
        "seed": seed, "programs": programs,
        "jobs": jobs, "pairing": pairing, "repeats": repeats,
        "started_at": round(started_at_epoch, 3),
        "ended_at": round(time.time(), 3),
        "run_id": a.run_id, "out_dir": run_dir,
        "argv": sys.argv[1:] if argv is None else list(argv),
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "duration_s": duration_s,
        "source_sha256": source_sha,
        "subprocess_returncodes": sub_rcs,
        "backend_info": ({"kind": {"mock": "mock", "multi": "synthetic"}.get(a.engine, "real")}
                         if a.engine != "real" else
                         _backend_info.probe(a.api, a.model, timeout=3.0)),
        "request": {"api": a.api, "model": a.model,
                    "request_timeout": a.request_timeout,
                    "max_retries": a.max_retries, "retry_backoff": a.retry_backoff,
                    "non_stream": bool(a.non_stream)}
        if a.engine == "real" else None,
        "event_files": [os.path.relpath(p, run_dir) for p in event_files],
        "event_files_count": len(event_files),
        "validation_error_count": len(validation.get("errors") or []),
        "validation_warning_count": len(validation.get("warnings") or []),
        "commands": cmds,
        "plan": programs_plan,
        "unused_load_fields": unused_load_fields,
        "unused_profile_fields": unused_profile_fields,
        "arrival_plan": arrival_plan,
        "launch_records": launch_records,
        "validation": {"ok": validation.get("ok"), "errors": len(validation.get("errors") or []),
                       "warnings": len(validation.get("warnings") or []),
                       "report": "validation.json" if not a.no_validate else None},
        "fidelity": fidelity_summary,
        "returncode": rc,
    }
    run_manifest["config_fp"] = config_fp
    with open(os.path.join(run_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps({"run_dir": run_dir, "engine": a.engine, "programs": programs,
                      "seed": seed, "events": len(event_files), "returncode": rc,
                      "validation_ok": validation.get("ok"),
                      "validation_errors": len(validation.get("errors") or []),
                      "fidelity_verdict": (fidelity_summary or {}).get("verdict")},
                     ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
