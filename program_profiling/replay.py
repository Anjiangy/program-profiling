#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trace-replay freeze for recorded harness runs.

P1-3: turn an archived run (events + optional transcript/tool outputs) into a
stable, validated, self-contained *trace replay* that can be fed to any
downstream analyzer or simulator without re-running the model.  This is an
offline trace replay: recorded timestamps, request/response transcripts and
fake-tool results are preserved, while every event is re-emitted under the
current harness event schema with replay provenance.

Supported sources::

    logs/real-accept/            -> p0/{events,transcript,manifest}.jsonl...
    logs/realqwen1/              -> legacy loop program dirs (schema is added)
    multi run dir/events.jsonl   -> top-level synthetic multi trace

Usage::

    program-profiling replay --source logs/real-accept --out-dir logs/replay --run-id real-accept-replay
    program-profiling replay --source logs/realqwen1 --out-dir logs/replay --run-id old-replay --no-transcript
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import events_schema as _schema  # noqa: E402

REPLAY_SCHEMA = "harness-replay/v1"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _natural_key(path):
    import re
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _read_jsonl(path):
    events, bad = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except Exception as exc:
                bad.append({"line": i, "error": str(exc)})
                continue
            if isinstance(e, dict):
                events.append(e)
            else:
                bad.append({"line": i, "error": "event is not an object"})
    return events, bad


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def _transcript_usage(path):
    """Return {step: usage} and stats from a transcript JSONL (best effort)."""
    usage = {}
    n = 0
    if not path or not os.path.isfile(path):
        return usage, {"n": 0}
    total_prompt = total_completion = total_cached = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            n += 1
            u = r.get("usage")
            if isinstance(u, dict):
                total_prompt += int(u.get("prompt_tokens") or 0)
                total_completion += int(u.get("completion_tokens") or 0)
                total_cached += int(u.get("cached_tokens") or 0)
            if r.get("step") is not None and isinstance(u, dict):
                usage[r["step"]] = u
    return usage, {"n": n, "prompt_tokens": total_prompt,
                   "completion_tokens": total_completion, "cached_tokens": total_cached}


def _source_info(source):
    src = os.path.abspath(source)
    if not os.path.isdir(src):
        raise SystemExit("[replay] source run dir not found: %s" % src)
    if os.path.isfile(os.path.join(src, "events.jsonl")):
        return {"kind": "multi", "program_dirs": [], "top_events": os.path.join(src, "events.jsonl"),
                "src": src}
    pdirs = sorted([d for d in glob.glob(os.path.join(src, "p*")) if os.path.isdir(d)
                    and os.path.isfile(os.path.join(d, "events.jsonl"))], key=_natural_key)
    if not pdirs:
        raise SystemExit("[replay] no events.jsonl found in %s or its p*/ dirs" % src)
    # detect engine from first event
    first = None
    with open(os.path.join(pdirs[0], "events.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                first = json.loads(line)
                break
    kind = "multi" if isinstance(first, dict) and "kind" in first and "type" not in first else "loop"
    return {"kind": kind, "program_dirs": pdirs, "top_events": None, "src": src}


def _source_run_id(src, default):
    run_json = os.path.join(src, "run.json")
    if os.path.isfile(run_json):
        try:
            with open(run_json, encoding="utf-8") as f:
                j = json.load(f)
            if isinstance(j, dict) and j.get("run_id"):
                return str(j["run_id"])
        except Exception:
            pass
    for efile in ([os.path.join(src, "events.jsonl")] +
                  sorted(glob.glob(os.path.join(src, "p*", "events.jsonl")))):
        if os.path.isfile(efile):
            try:
                with open(efile, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        e = json.loads(line)
                        if isinstance(e, dict) and e.get("run_id"):
                            return str(e["run_id"])
                        if isinstance(e, dict) and (e.get("type") == "run" or e.get("kind") == "run"):
                            break
            except Exception:
                pass
            break
    return default


def _normalize_event(ev, schema, clock, source_id, transcript_usage=None):
    """Return a replay-safe copy of one event (schema v3 + provenance)."""
    e = dict(ev)
    e["schema"] = schema
    if clock:
        e.setdefault("clock", clock)
    e["replayed"] = True
    e["replay_source_run"] = source_id
    typ = e.get("type")
    kind = e.get("kind")
    if kind == "run" or typ == "run":
        e.setdefault("replay_mode", "trace")
        e.setdefault("fake_tools", True)
    if typ == "req":
        ft = e.get("first_token")
        if "stream" not in e:
            e["stream"] = ft is not None
        if isinstance(transcript_usage, dict) and e.get("step") in transcript_usage:
            u = transcript_usage[e["step"]]
            if e.get("prompt_tokens") is None and u.get("prompt_tokens") is not None:
                e["prompt_tokens"] = u.get("prompt_tokens")
            if e.get("completion_tokens") is None and u.get("completion_tokens") is not None:
                e["completion_tokens"] = u.get("completion_tokens")
            if e.get("cached_tokens") is None and u.get("cached_tokens") is not None:
                e["cached_tokens"] = u.get("cached_tokens")
        if e.get("usage_source") is None and e.get("prompt_tokens") is not None:
            e["usage_source"] = "replay-transcript"
        if e.get("first_token_source") is None:
            e["first_token_source"] = "replay-recorded" if ft is not None else None
    if typ == "tool":
        e.setdefault("fake_tool", True)
        e.setdefault("tool_backend", "fake_catalog")
        if "failed" not in e and "ok" in e:
            e["failed"] = not bool(e.get("ok"))
        if "ok" not in e and "failed" in e:
            e["ok"] = not bool(e.get("failed"))
    if kind == "tool_end":
        if "ok" not in e and "failed" in e:
            e["ok"] = not bool(e.get("failed"))
    if typ == "summary" or kind == "summary":
        e.setdefault("replay_mode", "trace")
    return e


def _derive_manifest(src_manifest_path, program_id, run_id, schema, clock, source_id):
    m = {}
    if src_manifest_path and os.path.isfile(src_manifest_path):
        try:
            with open(src_manifest_path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                m = dict(loaded)
        except Exception:
            m = {}
    m["schema"] = schema
    m.setdefault("kind", "manifest/v1")
    m.setdefault("clock", clock or "unix-epoch")
    m.setdefault("run_id", run_id)
    m.setdefault("program_id", program_id)
    m["replayed"] = True
    m["replay_mode"] = "trace"
    m["replay_source_run"] = source_id
    return m


def replay(source, out_dir, run_id=None, copy_transcripts=True, validate=True, force=False):
    info = _source_info(source)
    src = info["src"]
    src_run_id = _source_run_id(src, os.path.basename(src.rstrip("/\\")))
    rid = run_id or ("replay-" + src_run_id)
    run_dir = os.path.join(os.path.abspath(out_dir), rid)
    if os.path.exists(run_dir):
        if not force:
            raise SystemExit("[replay] output exists (use --force): %s" % run_dir)
        # replace only our own output dir
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)

    source_files = []
    out_files = []
    programs_meta = []
    total_req = total_tool = total_events = 0
    total_transcript_records = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0
    parse_warnings = []

    if info["kind"] == "multi":
        ef = info["top_events"]
        events, bad = _read_jsonl(ef)
        if bad:
            parse_warnings.append({"file": ef, "bad_lines": bad})
        source_files.append({"path": "events.jsonl", "sha256": _sha256_file(ef)})
        # determine source_id per event run_id fallback
        sid = src_run_id
        run_ev = next((e for e in events if e.get("kind") == "run"), {})
        clock = run_ev.get("clock") or "monotonic-relative-t0"
        out_events = [_normalize_event(e, _schema.SCHEMA_VERSION, clock, sid) for e in events]
        out_ef = os.path.join(run_dir, "events.jsonl")
        _write_jsonl(out_ef, out_events)
        out_files.append(out_ef)
        total_events = len(out_events)
        total_req = sum(1 for e in out_events if e.get("kind") == "req_start")
        total_tool = sum(1 for e in out_events if e.get("kind") == "tool_end")
        programs = sorted({str(e.get("pid") or "") for e in out_events if e.get("pid")})
        run_events = [e for e in out_events if e.get("kind") == "run"]
        pid_events = {}
        for e in out_events:
            pid = e.get("pid")
            if isinstance(pid, str) and pid:
                pid_events.setdefault(pid, []).append(e)
        program_files = []
        for pid in sorted(pid_events):
            pdir = os.path.join(run_dir, "programs", pid)
            os.makedirs(pdir, exist_ok=True)
            # preserve each program's boundary in its own file; copy the run
            # header so the split file validates on its own, and synthesize a
            # per-program summary so strict v3 schema validation succeeds.
            p_req = sum(1 for e in pid_events[pid] if e.get("kind") == "req_start")
            p_tool = sum(1 for e in pid_events[pid] if e.get("kind") == "tool_end")
            p_out = []
            if run_events:
                p_run = dict(run_events[0])
                orig_profiles = p_run.get("profiles")
                p_prof = None
                p_turns = None
                if isinstance(orig_profiles, list):
                    for pr in orig_profiles:
                        if isinstance(pr, dict) and pr.get("pid") == pid:
                            p_prof = dict(pr)
                            if isinstance(pr.get("turns"), int) and not isinstance(pr.get("turns"), bool):
                                p_turns = int(pr["turns"])
                            break
                if p_turns is None:
                    p_turns = p_req
                p_run["programs"] = 1
                p_run["turns"] = p_turns
                if isinstance(orig_profiles, list):
                    p_run["profiles"] = [p_prof] if p_prof is not None else []
                else:
                    p_run["profiles"] = [{"pid": pid, "turns": p_turns}]
                p_out.append(_normalize_event(p_run, _schema.SCHEMA_VERSION, clock, sid))
            p_out.extend(pid_events[pid])
            orig_summary = next((e for e in out_events
                                 if e.get("kind") == "summary"), {})
            p_summary = {
                "schema": _schema.SCHEMA_VERSION, "clock": clock, "kind": "summary",
                "wall_s": orig_summary.get("wall_s", 0.0),
                "programs": 1, "turns": p_turns if run_events else p_req,
                "realized": {"n": p_tool},
                "split_of_replay": sid,
            }
            p_out.append(_normalize_event(p_summary, _schema.SCHEMA_VERSION, clock, sid))
            p_ef = os.path.join(pdir, "events.jsonl")
            _write_jsonl(p_ef, p_out)
            out_files.append(p_ef)
            program_files.append({"program": pid, "out_dir": "programs/" + pid,
                                  "events": "programs/%s/events.jsonl" % pid})
            programs_meta.append({"program": pid, "engine": "multi",
                                  "req": p_req, "tool": p_tool,
                                  "out_dir": "programs/" + pid})
            if os.path.isfile(os.path.join(src, "manifest.json")):
                m = _derive_manifest(os.path.join(src, "manifest.json"), pid, rid,
                                     _schema.SCHEMA_VERSION, clock, sid)
                with open(os.path.join(pdir, "manifest.json"), "w", encoding="utf-8") as f:
                    json.dump(m, f, ensure_ascii=False, indent=2, sort_keys=True)
        if programs_meta:
            programs_meta.insert(0, {"program": "all", "engine": "multi",
                                     "req": total_req, "tool": total_tool,
                                     "programs": programs,
                                     "out_dir": "."})
        # copy manifest if present
        mp = os.path.join(src, "manifest.json")
        if os.path.isfile(mp):
            source_files.append({"path": "manifest.json", "sha256": _sha256_file(mp)})
            m = _derive_manifest(mp, "all", rid, _schema.SCHEMA_VERSION, clock, sid)
            with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(m, f, ensure_ascii=False, indent=2, sort_keys=True)
        # copy transcript if present at top level (unusual for multi)
        tp = os.path.join(src, "transcript.jsonl")
        if copy_transcripts and os.path.isfile(tp):
            source_files.append({"path": "transcript.jsonl", "sha256": _sha256_file(tp)})
            shutil.copyfile(tp, os.path.join(run_dir, "transcript.jsonl"))
            _, tstat = _transcript_usage(tp)
            total_transcript_records += tstat.get("n", 0)
    else:
        for idx, pdir in enumerate(info["program_dirs"]):
            ef = os.path.join(pdir, "events.jsonl")
            events, bad = _read_jsonl(ef)
            if bad:
                parse_warnings.append({"file": ef, "bad_lines": bad})
            rel_pdir = "p%d" % idx
            orig_pdir = os.path.basename(os.path.normpath(pdir))
            pname = orig_pdir
            # loop schema/clock
            run_ev = next((e for e in events if e.get("type") == "run"), {})
            pname = run_ev.get("program_id") or orig_pdir
            sid = str(run_ev.get("run_id") or src_run_id)
            clock = run_ev.get("clock") or "unix-epoch"
            tp = os.path.join(pdir, "transcript.jsonl")
            tusage, tstat = _transcript_usage(tp) if copy_transcripts else ({}, {"n": 0})
            if copy_transcripts and os.path.isfile(tp):
                source_files.append({"path": "%s/transcript.jsonl" % orig_pdir,
                                     "sha256": _sha256_file(tp)})
            out_events = [_normalize_event(e, _schema.SCHEMA_VERSION, clock, sid, tusage)
                          for e in events]
            # ensure run/manifest run_id matches replay output run id? keep source run_id
            # for provenance; output path is rid.
            out_ef = os.path.join(run_dir, rel_pdir, "events.jsonl")
            _write_jsonl(out_ef, out_events)
            out_files.append(out_ef)
            n_req = sum(1 for e in out_events if e.get("type") == "req")
            n_tool = sum(1 for e in out_events if e.get("type") == "tool")
            total_events += len(out_events)
            total_req += n_req
            total_tool += n_tool
            source_files.append({"path": "%s/events.jsonl" % orig_pdir, "sha256": _sha256_file(ef)})
            tr_out = None
            if copy_transcripts and os.path.isfile(tp):
                tr_out = os.path.join(run_dir, rel_pdir, "transcript.jsonl")
                os.makedirs(os.path.dirname(tr_out), exist_ok=True)
                shutil.copyfile(tp, tr_out)
                total_transcript_records += tstat.get("n", 0)
                total_prompt_tokens += tstat.get("prompt_tokens", 0)
                total_completion_tokens += tstat.get("completion_tokens", 0)
                total_cached_tokens += tstat.get("cached_tokens", 0)
            top_out = os.path.join(run_dir, rel_pdir, "tool_outputs.jsonl")
            top_src = os.path.join(pdir, "tool_outputs.jsonl")
            if copy_transcripts and os.path.isfile(top_src):
                source_files.append({"path": "%s/tool_outputs.jsonl" % orig_pdir,
                                     "sha256": _sha256_file(top_src)})
                shutil.copyfile(top_src, top_out)
            mp = os.path.join(pdir, "manifest.json")
            if os.path.isfile(mp):
                source_files.append({"path": "%s/manifest.json" % orig_pdir,
                                     "sha256": _sha256_file(mp)})
                m = _derive_manifest(mp, pname, rid, _schema.SCHEMA_VERSION, clock, sid)
                with open(os.path.join(run_dir, rel_pdir, "manifest.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(m, f, ensure_ascii=False, indent=2, sort_keys=True)
            programs_meta.append({
                "program": pname, "source_dir": orig_pdir, "out_dir": rel_pdir,
                "engine": "loop", "req": n_req, "tool": n_tool,
                "transcript_records": tstat.get("n", 0),
                "transcript_copied": bool(tr_out),
            })

    # deterministic event digest over relpath + canonical event lines
    h = hashlib.sha256()
    for p in sorted(out_files, key=lambda x: os.path.relpath(x, run_dir)):
        rel = os.path.relpath(p, run_dir).replace("\\", "/")
        with open(p, "rb") as f:
            h.update(rel.encode("utf-8") + b"\n")
            h.update(f.read())
    event_digest = h.hexdigest()
    th = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(run_dir, "**", "transcript.jsonl"), recursive=True)):
        rel = os.path.relpath(p, run_dir).replace("\\", "/")
        with open(p, "rb") as f:
            th.update(rel.encode("utf-8") + b"\n")
            th.update(f.read())
    transcript_digest = th.hexdigest() if total_transcript_records else None

    validation = {"schema": _schema.SCHEMA_VERSION, "ok": None, "files": [],
                  "errors": [], "warnings": []}
    if validate:
        validation = _schema.validate_paths(list(out_files))
    replay_manifest = {
        "schema": REPLAY_SCHEMA,
        "mode": "trace",
        "deterministic": True,
        "source": {"run_id": src_run_id, "kind": info["kind"],
                   "root_basename": os.path.basename(src.rstrip("/\\"))},
        "replay_run_id": rid,
        "source_files": sorted(source_files, key=lambda x: x["path"]),
        "programs": programs_meta,
        **({"program_files": program_files} if info["kind"] == "multi" else {}),
        "counts": {"events": total_events, "req": total_req, "tool": total_tool,
                   "transcript_records": total_transcript_records},
        "transcript_tokens": {"prompt_tokens": total_prompt_tokens,
                              "completion_tokens": total_completion_tokens,
                              "cached_tokens": total_cached_tokens},
        "event_digest": event_digest,
        "transcript_digest": transcript_digest,
        "event_files": [os.path.relpath(p, run_dir).replace("\\", "/") for p in out_files],
        "parse_warnings": parse_warnings,
        "notes": [
            "offline trace replay: recorded timestamps/tokens/tool durations are preserved",
            "requests/responses are available in copied transcript.jsonl files when present",
            "all events carry replayed=true and replay_source_run for provenance",
            "multi runs additionally preserve per-program boundaries under programs/<pid>/",
        ],
    }
    with open(os.path.join(run_dir, "replay.json"), "w", encoding="utf-8") as f:
        json.dump(replay_manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
    if validate:
        with open(os.path.join(run_dir, "validation.json"), "w", encoding="utf-8") as f:
            json.dump(validation, f, ensure_ascii=False, indent=2, sort_keys=True)
    if validate and not validation.get("ok", False):
        return 1, run_dir, replay_manifest, validation
    return 0, run_dir, replay_manifest, validation


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="source run dir (loop p*/ or multi events.jsonl)")
    ap.add_argument("--out-dir", default="logs", help="output root; creates <out-dir>/<run-id>")
    ap.add_argument("--run-id", default=None, help="replay run id directory (default replay-<source run id>)")
    ap.add_argument("--no-transcript", action="store_true", help="do not copy transcript/tool_outputs files")
    ap.add_argument("--no-validate", action="store_true", help="skip events_schema validation")
    ap.add_argument("--force", action="store_true", help="replace an existing replay output dir")
    a = ap.parse_args(argv)
    rc, run_dir, manifest, validation = replay(
        a.source, a.out_dir, run_id=a.run_id,
        copy_transcripts=not a.no_transcript,
        validate=not a.no_validate, force=a.force)
    print(json.dumps({
        "replay_dir": run_dir, "mode": manifest.get("mode"),
        "programs": len(manifest.get("programs", [])),
        "counts": manifest.get("counts"), "event_digest": manifest.get("event_digest"),
        "transcript_digest": manifest.get("transcript_digest"),
        "validation_ok": validation.get("ok"),
        "validation_errors": len(validation.get("errors") or []),
        "validation_warnings": len(validation.get("warnings") or []),
    }, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
