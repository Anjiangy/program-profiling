#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Program Profiling fidelity report: compare generated event distributions with the J1 reference.

The report answers a simple question for a run directory: *how far is the
harness's generated workload from the real J1 trace?*  It deliberately uses only
the Python standard library (no NumPy/SciPy) so it can run on any CPU host.

Compared dimensions (when available on both sides):

* tool duration per family: n, median, p90, two-sample KS, median/p90 ratios;
* tool failure rate per family and overall;
* tool call mix (family shares);
* inference latency / TTFT (only for real-streaming loop runs; mock and synthetic
  multi runs are marked non-comparable);
* prompt/context level and per-step context growth;
* pause windows and request concurrency (descriptive; J1 has no equivalent).

Usage::

    program-profiling fidelity --run logs/real-accept --out-json fidelity.json --out-md fidelity.md
    program-profiling fidelity --run logs/real-accept --summary
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_J1 = os.path.join(HERE, "data", "j1-real-tools-v3.jsonl")
DEFAULT_THRESHOLDS = {
    "ks_warn": 0.40,
    "ks_fail": 0.65,
    "median_ratio_warn": 2.0,
    "median_ratio_fail": 4.0,
    "p90_ratio_warn": 2.5,
    "p90_ratio_fail": 5.0,
    "fail_rate_diff_warn": 0.15,
    "mix_diff_warn": 0.30,
    "mix_min_calls": 20,
    "growth_ratio_warn": 2.0,
    "latency_ratio_warn": 3.0,
    "latency_ratio_fail": 8.0,
    "min_ks_n": 3,
    "min_j1_n": 5,
    "min_fail_n": 5,
    # Equivalence / deviation test (pre-registered margins, sample-size gate).
    # The 95% bootstrap CI of each statistic must lie completely inside the
    # equivalence margin to call the family "equivalent"; a CI completely
    # outside the margin (or a point estimate beyond the deviation bound) is
    # evidence of non-equivalence.  Families below the sample-size gate are
    # reported as insufficient_n instead of being called equivalent.
    "equiv_min_n_harness": 20,
    "equiv_min_n_j1": 30,
    "equiv_median_ratio": 2.0,
    "equiv_p90_ratio": 2.5,
    "equiv_ks": 0.40,
    "equiv_fail_rate_diff": 0.15,
    "equiv_n_boot": 1000,
}


# ---------------------------------------------------------------------------
# helper statistics


def quantile(values, q):
    """Linear-interpolation quantile; returns None for an empty sequence."""
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def ks_2samp(a, b):
    """Two-sample KS statistic D (two-sided) without SciPy."""
    sa = sorted(float(x) for x in a if x is not None)
    sb = sorted(float(x) for x in b if x is not None)
    if not sa or not sb:
        return None
    na, nb = len(sa), len(sb)
    i = j = 0
    d = 0.0
    while i < na or j < nb:
        if i < na and j < nb:
            x = min(sa[i], sb[j])
        elif i < na:
            x = sa[i]
        else:
            x = sb[j]
        # advance both ECDFs past x: equal values in both samples must be
        # consumed together, otherwise the intermediate step inflates D
        while i < na and sa[i] <= x:
            i += 1
        while j < nb and sb[j] <= x:
            j += 1
        d = max(d, abs(i / na - j / nb))
    return d


def _bootstrap_ratio_ci(hs, js, fn, n_boot=1000, seed=0):
    """Deterministic percentile bootstrap CI for a two-sample statistic.

    The inputs are sorted before resampling so the interval does not depend on
    event/row iteration order.  This is a descriptive interval: it is not a
    hypothesis/equivalence test and is not used to compute the verdict.
    """
    if not hs or not js:
        return None
    hs = sorted(float(x) for x in hs)
    js = sorted(float(x) for x in js)
    rnd = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        hb = [hs[rnd.randrange(len(hs))] for _ in range(len(hs))]
        jb = [js[rnd.randrange(len(js))] for _ in range(len(js))]
        v = fn(hb, jb)
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < max(5, n_boot // 4):
        return None
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return [round(lo, 4), round(hi, 4)]


def _equivalence_block(n_harness, n_j1, point_median, ci_median,
                       point_p90, ci_p90, ks, ci_ks, thresholds,
                       extra=None):
    """Classify one distribution comparison as equivalence/evidence.

    A TOST-style equivalence decision from percentile bootstrap CIs:

    * ``equivalent``: n meets the sample-size gate AND every 95% CI is wholly
      inside its pre-registered equivalence margin;
    * ``deviates``: n meets the gate AND at least one CI is wholly outside its
      equivalence margin (or a point estimate crosses the deviation bound);
    * ``inconclusive``: n meets the gate but a CI straddles a margin boundary;
    * ``insufficient_n``: n_harness/n_j1 below the pre-registered gate;
    * ``no_reference``: no J1 rows for this family.

    The margins are the pre-registered warning margins (ratio bounds and
    KS max); the deviation bound is the pre-registered fail threshold.  The
    sample-size gate is separate from the old min_ks_n/min_j1_n alert gate.
    """
    th = thresholds or DEFAULT_THRESHOLDS
    min_h = int(th["equiv_min_n_harness"])
    min_j = int(th["equiv_min_n_j1"])
    margins = {
        "median_ratio": [round(1.0 / float(th["equiv_median_ratio"]), 4),
                         round(float(th["equiv_median_ratio"]), 4)],
        "p90_ratio": [round(1.0 / float(th["equiv_p90_ratio"]), 4),
                      round(float(th["equiv_p90_ratio"]), 4)],
        "ks": [0.0, round(float(th["equiv_ks"]), 4)],
    }
    block = {
        "method": "TOST-style 95% percentile bootstrap CI vs fixed equivalence margins",
        "status": None,
        "n_harness": int(n_harness),
        "n_j1": int(n_j1),
        "sample_size_gate": {"min_n_harness": min_h, "min_n_j1": min_j},
        "margins": margins,
        "metrics": {},
        "reason": None,
    }
    if extra:
        block.update(extra)
    if not n_j1:
        block["status"] = "no_reference"
        block["reason"] = "no J1 reference rows for this family"
        return block
    if n_harness < min_h or n_j1 < min_j:
        block["status"] = "insufficient_n"
        block["reason"] = ("sample-size gate not met (harness %d < %d or J1 %d < %d); "
                           "equivalence not tested"
                           % (n_harness, min_h, n_j1, min_j))
        return block

    def ratio_status(point, ci, margin, fail_bound):
        lo_m, hi_m = 1.0 / margin, margin
        if ci is None:
            return "inconclusive", "bootstrap CI unavailable"
        lo, hi = float(ci[0]), float(ci[1])
        if lo >= lo_m and hi <= hi_m:
            return "equivalent", "95%% CI [%.4g, %.4g] within [%.4g, %.4g]" % (lo, hi, lo_m, hi_m)
        if hi < lo_m or lo > hi_m:
            return "deviates", "95%% CI [%.4g, %.4g] outside [%.4g, %.4g]" % (lo, hi, lo_m, hi_m)
        if point is not None and (point >= fail_bound or point <= 1.0 / fail_bound):
            return "deviates", "point estimate %.4g beyond deviation bound [%.4g, %.4g]" % (
                point, 1.0 / fail_bound, fail_bound)
        return "inconclusive", "95%% CI [%.4g, %.4g] crosses margin [%.4g, %.4g]" % (
            lo, hi, lo_m, hi_m)

    def ks_status(point, ci, margin, fail_bound):
        if ci is None:
            return "inconclusive", "bootstrap CI unavailable"
        lo, hi = float(ci[0]), float(ci[1])
        if hi <= margin:
            return "equivalent", "95%% CI [%.4g, %.4g] <= %.4g" % (lo, hi, margin)
        if lo > margin:
            return "deviates", "95%% CI [%.4g, %.4g] entirely above %.4g" % (lo, hi, margin)
        if point is not None and point >= fail_bound:
            return "deviates", "KS %.4g >= deviation bound %.4g" % (point, fail_bound)
        return "inconclusive", "95%% CI [%.4g, %.4g] straddles %.4g" % (lo, hi, margin)

    tests = {
        "median_ratio": {
            "point": _r(point_median),
            "ci95": ci_median,
            "margin": margins["median_ratio"],
        },
        "p90_ratio": {
            "point": _r(point_p90),
            "ci95": ci_p90,
            "margin": margins["p90_ratio"],
        },
        "ks": {
            "point": _r(ks),
            "ci95": ci_ks,
            "margin": margins["ks"],
        },
    }
    statuses = []
    reasons = []
    s, why = ratio_status(point_median, ci_median, float(th["equiv_median_ratio"]),
                          float(th["median_ratio_fail"]))
    tests["median_ratio"]["status"] = s
    statuses.append(s)
    reasons.append("median ratio %s (%s)" % (s, why))
    s, why = ratio_status(point_p90, ci_p90, float(th["equiv_p90_ratio"]),
                          float(th["p90_ratio_fail"]))
    tests["p90_ratio"]["status"] = s
    statuses.append(s)
    reasons.append("p90 ratio %s (%s)" % (s, why))
    s, why = ks_status(ks, ci_ks, float(th["equiv_ks"]), float(th["ks_fail"]))
    tests["ks"]["status"] = s
    statuses.append(s)
    reasons.append("KS %s (%s)" % (s, why))
    block["metrics"] = tests
    if "deviates" in statuses:
        block["status"] = "deviates"
    elif all(x == "equivalent" for x in statuses):
        block["status"] = "equivalent"
    else:
        block["status"] = "inconclusive"
    block["reason"] = "; ".join(reasons)
    return block


def _r(x, nd=4):
    if x is None:
        return None
    try:
        if not math.isfinite(float(x)):
            return None
        return round(float(x), nd)
    except Exception:
        return None


def _qstats(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return {
        "n": len(vals),
        "median": _r(quantile(vals, 0.5)),
        "p90": _r(quantile(vals, 0.9)),
        "p95": _r(quantile(vals, 0.95)),
        "min": _r(min(vals)) if vals else None,
        "max": _r(max(vals)) if vals else None,
    }


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# loading events and J1


def _natural_key(path):
    import re
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def find_event_files(run_path):
    """Return (event_files, layout) for a run dir, a program dir, or an events file."""
    p = os.path.abspath(run_path)
    if os.path.isfile(p):
        return [p], "file"
    if not os.path.isdir(p):
        raise SystemExit("[fidelity] run path not found: %s" % p)
    direct = os.path.join(p, "events.jsonl")
    if os.path.isfile(direct):
        return [direct], "single"
    files = sorted(glob.glob(os.path.join(p, "p*", "events.jsonl")), key=_natural_key)
    if files:
        return files, "programs"
    raise SystemExit("[fidelity] no events.jsonl found under %s" % p)


def load_events(run_path):
    files, layout = find_event_files(run_path)
    events = []
    parse_errors = []
    base = os.path.abspath(run_path)
    if os.path.isfile(base):
        base = os.path.dirname(base)
    for f in files:
        parent = os.path.basename(os.path.dirname(f))
        with open(f, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception as exc:
                    parse_errors.append({"file": f, "line": ln, "error": str(exc)})
                    continue
                if not isinstance(ev, dict):
                    parse_errors.append({"file": f, "line": ln, "error": "not an object"})
                    continue
                ev["_file"] = os.path.relpath(f, base)
                if not ev.get("pid") and not ev.get("program_id"):
                    ev["_pid"] = parent
                events.append(ev)
    return events, files, layout, parse_errors


def _is_multi_event(e):
    return "kind" in e and "type" not in e


def parse_events(events):
    """Turn raw loop/multi events into comparable structured records."""
    engine = "multi" if any(_is_multi_event(e) for e in events) else "loop"
    run_info = {}
    reqs = []
    tools = []
    pauses = []
    programs = set()
    parse_notes = []

    if engine == "loop":
        pending_req = {}
        for e in events:
            typ = e.get("type")
            pid = str(e.get("pid") or e.get("program_id") or e.get("_pid") or "p0")
            programs.add(pid)
            if typ == "run":
                run_info = {k: v for k, v in e.items() if k not in ("_file",)}
            elif typ == "req":
                step = e.get("step")
                ft = e.get("first_token")
                ts = e.get("t_start")
                te = e.get("t_end")
                dur = e.get("dur_s")
                if dur is None and isinstance(ts, (int, float)) and isinstance(te, (int, float)):
                    dur = te - ts
                ttft = None
                if isinstance(ft, (int, float)) and isinstance(ts, (int, float)):
                    ttft = ft - ts
                decode = None
                if isinstance(ft, (int, float)) and isinstance(te, (int, float)):
                    decode = te - ft
                rec = {
                    "program": pid, "step": step, "profile": e.get("profile"),
                    "dur_s": dur, "ttft_s": ttft, "decode_s": decode,
                    "prompt_tokens": e.get("prompt_tokens"),
                    "completion_tokens": e.get("completion_tokens"),
                    "cached_tokens": e.get("cached_tokens"),
                    "first_token_present": ft is not None,
                    "stream": e.get("stream"),
                    "usage_source": e.get("usage_source"),
                    "first_token_source": e.get("first_token_source"),
                    "t_start": ts, "t_end": te,
                }
                reqs.append(rec)
                pending_req[(pid, step)] = rec
            elif typ == "tool":
                tools.append({
                    "program": pid, "step": e.get("step"), "profile": e.get("profile"),
                    "tool": e.get("tool"), "duration_s": e.get("dur_model_s"),
                    "wall_s": e.get("dur_actual_s"),
                    "failed": bool(e.get("failed")) if "failed" in e else
                              (not bool(e.get("ok")) if "ok" in e else None),
                    "args": e.get("args"),
                })
            elif typ == "pause":
                pauses.append({"program": pid, "from": e.get("from"), "to": e.get("to")})
            elif typ == "summary":
                run_info.setdefault("_summary", e)
    else:
        started = {}
        first_tok = {}
        for e in events:
            kind = e.get("kind")
            pid = str(e.get("pid") or "p0")
            programs.add(pid)
            if kind == "run":
                run_info = {k: v for k, v in e.items() if k not in ("_file",)}
            elif kind == "req_start":
                step = e.get("step")
                started[(pid, step)] = {
                    "program": pid, "step": step, "profile": e.get("profile"),
                    "t": e.get("t"), "inf_s": e.get("inf_s"), "ctx": e.get("ctx"),
                }
            elif kind == "first_token":
                first_tok[(pid, e.get("step"))] = e.get("after_s")
            elif kind == "req_end":
                key = (pid, e.get("step"))
                st = started.get(key, {})
                ft = first_tok.get(key)
                inf_s = st.get("inf_s")
                ttft = ft if isinstance(ft, (int, float)) else None
                decode = None
                if isinstance(inf_s, (int, float)) and ttft is not None:
                    decode = max(0.0, inf_s - ttft)
                reqs.append({
                    "program": pid, "step": e.get("step"), "profile": st.get("profile"),
                    "dur_s": inf_s, "ttft_s": ttft, "decode_s": decode,
                    "prompt_tokens": st.get("ctx"), "completion_tokens": None,
                    "cached_tokens": None, "first_token_present": ttft is not None,
                    "stream": None, "usage_source": "synthetic-model",
                    "first_token_source": "model",
                    "t_start": st.get("t"), "t_end": e.get("t"),
                })
            elif kind == "tool_end":
                ok = e.get("ok")
                tools.append({
                    "program": pid, "step": e.get("step"), "profile": e.get("profile"),
                    "tool": e.get("tool"), "duration_s": e.get("dur_model_s"),
                    "wall_s": e.get("wall_s"),
                    "failed": (not bool(ok)) if ok is not None else None,
                    "args": None,
                })
            elif kind == "pause":
                pauses.append({"program": pid, "from": e.get("from"), "to": e.get("to")})

    # context growth per program (sorted by step, stable)
    by_prog = {}
    for r in reqs:
        if isinstance(r.get("prompt_tokens"), (int, float)):
            by_prog.setdefault(r["program"], []).append(r)
    growth = []
    for pid, rs in by_prog.items():
        rs = sorted(rs, key=lambda x: (x.get("step") if isinstance(x.get("step"), (int, float)) else 0))
        for a, b in zip(rs, rs[1:]):
            d = float(b["prompt_tokens"]) - float(a["prompt_tokens"])
            growth.append(d)
    return {
        "engine": engine, "run_info": run_info, "requests": reqs, "tools": tools,
        "pauses": pauses, "programs": sorted(programs), "context_growth_raw": growth,
        "clock": run_info.get("clock"), "schema": run_info.get("schema"),
    }


def load_j1(path=None):
    path = os.path.abspath(path) if path else DEFAULT_J1
    rows = []
    if not os.path.exists(path):
        return None, {"path": path, "exists": False, "rows": 0}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if isinstance(r, dict):
                rows.append(r)
    meta = {"path": path, "exists": True, "rows": len(rows),
            "sha256": _sha256_file(path)}
    if not rows:
        meta["note"] = "reference file exists but has no JSONL rows"
    return rows, meta


# ---------------------------------------------------------------------------
# report construction


def _ratio(a, b):
    if a is None or b in (None, 0):
        return None
    try:
        return float(a) / float(b)
    except Exception:
        return None


def _add_alert(alerts, level, metric, key, value, threshold, message):
    alerts.append({"level": level, "metric": metric, "key": key, "value": _r(value, 5),
                   "threshold": threshold, "message": message})


def build_report(run_path, j1_path=None, thresholds=None, parsed=None, j1_rows=None):
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    if parsed is None:
        events, files, layout, parse_errors = load_events(run_path)
    else:
        events, files, layout, parse_errors = [], [], "provided", []
    parsed = parsed or parse_events(events)
    if j1_rows is None:
        j1_rows, j1_meta = load_j1(j1_path)
    else:
        rows_for_meta = list(j1_rows or [])
        j1_meta = {"path": os.path.abspath(j1_path) if j1_path else DEFAULT_J1,
                   "exists": True, "rows": len(rows_for_meta)}
        if j1_path and os.path.isfile(j1_path):
            j1_meta["sha256"] = _sha256_file(j1_path)
    reference_ok = bool(j1_rows) and bool(j1_meta.get("exists", False)) \
        and int(j1_meta.get("rows", 0) or 0) > 0
    alerts = []
    notes = []
    insufficient_families = []
    no_j1_families = []
    evaluated_families = []

    # --- reference distributions
    j1_dur_by_family = {}
    j1_fail_by_family = {}
    for r in (j1_rows or []):
        fam = r.get("tool_family")
        dur = r.get("dur")
        if fam is not None and isinstance(dur, (int, float)) and dur > 0:
            j1_dur_by_family.setdefault(fam, []).append(float(dur))
        rc = r.get("rc")
        if fam is not None and rc is not None:
            j1_fail_by_family.setdefault(fam, []).append(0 if str(rc) in ("0", "0.0", "None", "") or rc == 0 else 1)
    j1_all_dur = [float(r["dur"]) for r in (j1_rows or [])
                  if isinstance(r.get("dur"), (int, float)) and r.get("dur") > 0]

    # --- harness tools
    h_dur_by_family = {}
    h_fail_by_family = {}
    h_tool_counts = Counter()
    for t in parsed["tools"]:
        fam = t.get("tool")
        if fam:
            h_tool_counts[fam] += 1
        if fam and isinstance(t.get("duration_s"), (int, float)) and t["duration_s"] > 0:
            h_dur_by_family.setdefault(fam, []).append(float(t["duration_s"]))
        if fam and t.get("failed") is not None:
            h_fail_by_family.setdefault(fam, []).append(1 if t["failed"] else 0)
    h_all_dur = [d for vals in h_dur_by_family.values() for d in vals]

    families = sorted(set(j1_dur_by_family) | set(h_dur_by_family) | set(h_tool_counts))
    tool_duration = {}
    for fam in families:
        hs = h_dur_by_family.get(fam, [])
        js = j1_dur_by_family.get(fam, [])
        if not js:
            tool_duration[fam] = {
                "n_harness": len(hs), "n_j1": 0, "reference": "no_j1_family",
                "harness": _qstats(hs), "j1": None, "ks": None,
                "median_ratio": None, "p90_ratio": None,
                "ks_warn": None, "ks_fail": None,
                "equivalence": _equivalence_block(
                    len(hs), 0, None, None, None, None, None, None, th),
            }
            if hs:
                no_j1_families.append(fam)
            continue
        qh = _qstats(hs)
        qj = _qstats(js)
        ks = ks_2samp(hs, js) if len(hs) >= 1 and len(js) >= 1 else None
        mr = _ratio(qh["median"], qj["median"])
        pr = _ratio(qh["p90"], qj["p90"])
        entry = {
            "n_harness": len(hs), "n_j1": len(js),
            "harness": qh, "j1": qj,
            "ks": _r(ks), "median_ratio": _r(mr), "p90_ratio": _r(pr),
            "median_diff_s": _r((qh["median"] - qj["median"]) if qh["median"] is not None and qj["median"] is not None else None),
            "p90_diff_s": _r((qh["p90"] - qj["p90"]) if qh["p90"] is not None and qj["p90"] is not None else None),
        }
        enough = len(hs) >= th["min_ks_n"] and len(js) >= th["min_j1_n"]
        enough_eq = (len(hs) >= th["equiv_min_n_harness"]
                     and len(js) >= th["equiv_min_n_j1"])
        boot_ci = None
        if enough or enough_eq:
            boot_ci = {
                "median_ratio": _bootstrap_ratio_ci(
                    hs, js, lambda a, b: _ratio(quantile(a, 0.5), quantile(b, 0.5))),
                "p90_ratio": _bootstrap_ratio_ci(
                    hs, js, lambda a, b: _ratio(quantile(a, 0.9), quantile(b, 0.9))),
                "ks": _bootstrap_ratio_ci(hs, js, ks_2samp, seed=1),
            }
        if not enough:
            insufficient_families.append(fam)
            _add_alert(alerts, "warn", "tool_duration_insufficient_n", fam,
                       len(hs), [th["min_ks_n"], th["min_j1_n"]],
                       "%s duration n_h=%d n_j1=%d below min "
                       "(sample-size warning, not a distribution test)"
                       % (fam, len(hs), len(js)))
        else:
            evaluated_families.append(fam)
            entry["bootstrap_95ci"] = boot_ci
        entry["equivalence"] = _equivalence_block(
            len(hs), len(js),
            mr, (boot_ci or {}).get("median_ratio"),
            pr, (boot_ci or {}).get("p90_ratio"),
            ks, (boot_ci or {}).get("ks"), th)
        ks_warn = bool(enough and ks is not None and ks >= th["ks_warn"])
        ks_fail = bool(enough and ks is not None and ks >= th["ks_fail"])
        entry["ks_warn"] = ks_warn
        entry["ks_fail"] = ks_fail
        tool_duration[fam] = entry
        if enough:
            if ks_fail:
                _add_alert(alerts, "fail", "tool_duration", fam, ks, th["ks_fail"],
                           "%s duration KS=%.3f >= %.2f (n_h=%d, n_j1=%d)"
                           % (fam, ks, th["ks_fail"], len(hs), len(js)))
            elif ks_warn:
                _add_alert(alerts, "warn", "tool_duration", fam, ks, th["ks_warn"],
                           "%s duration KS=%.3f >= %.2f (n_h=%d, n_j1=%d)"
                           % (fam, ks, th["ks_warn"], len(hs), len(js)))
            if mr is not None and (mr >= th["median_ratio_fail"] or mr <= 1.0 / th["median_ratio_fail"]):
                _add_alert(alerts, "fail", "tool_duration_median", fam, mr,
                           [1.0 / th["median_ratio_fail"], th["median_ratio_fail"]],
                           "%s median ratio %.2fx outside fail range" % (fam, mr))
            elif mr is not None and (mr >= th["median_ratio_warn"] or mr <= 1.0 / th["median_ratio_warn"]):
                _add_alert(alerts, "warn", "tool_duration_median", fam, mr,
                           [1.0 / th["median_ratio_warn"], th["median_ratio_warn"]],
                           "%s median ratio %.2fx outside warn range" % (fam, mr))
            if pr is not None and (pr >= th["p90_ratio_fail"] or pr <= 1.0 / th["p90_ratio_fail"]):
                _add_alert(alerts, "fail", "tool_duration_p90", fam, pr,
                           [1.0 / th["p90_ratio_fail"], th["p90_ratio_fail"]],
                           "%s p90 ratio %.2fx outside fail range" % (fam, pr))
            elif pr is not None and (pr >= th["p90_ratio_warn"] or pr <= 1.0 / th["p90_ratio_warn"]):
                _add_alert(alerts, "warn", "tool_duration_p90", fam, pr,
                           [1.0 / th["p90_ratio_warn"], th["p90_ratio_warn"]],
                           "%s p90 ratio %.2fx outside warn range" % (fam, pr))

    # overall tool duration comparison
    ks_all = ks_2samp(h_all_dur, j1_all_dur) if h_all_dur and j1_all_dur else None
    overall_tool = {
        "n_harness": len(h_all_dur), "n_j1": len(j1_all_dur),
        "harness": _qstats(h_all_dur), "j1": _qstats(j1_all_dur),
        "ks": _r(ks_all),
        "median_ratio": _r(_ratio(quantile(h_all_dur, 0.5), quantile(j1_all_dur, 0.5))),
        "p90_ratio": _r(_ratio(quantile(h_all_dur, 0.9), quantile(j1_all_dur, 0.9))),
    }
    if ks_all is not None and len(h_all_dur) >= th["min_ks_n"] and len(j1_all_dur) >= th["min_j1_n"]:
        if ks_all >= th["ks_fail"]:
            _add_alert(alerts, "fail", "tool_duration_overall", "all", ks_all, th["ks_fail"],
                       "overall tool duration KS=%.3f >= %.2f" % (ks_all, th["ks_fail"]))
        elif ks_all >= th["ks_warn"]:
            _add_alert(alerts, "warn", "tool_duration_overall", "all", ks_all, th["ks_warn"],
                       "overall tool duration KS=%.3f >= %.2f" % (ks_all, th["ks_warn"]))
    overall_boot = None
    if (len(h_all_dur) >= th["equiv_min_n_harness"]
            and len(j1_all_dur) >= th["equiv_min_n_j1"]):
        overall_boot = {
            "median_ratio": _bootstrap_ratio_ci(
                h_all_dur, j1_all_dur,
                lambda a, b: _ratio(quantile(a, 0.5), quantile(b, 0.5))),
            "p90_ratio": _bootstrap_ratio_ci(
                h_all_dur, j1_all_dur,
                lambda a, b: _ratio(quantile(a, 0.9), quantile(b, 0.9))),
            "ks": _bootstrap_ratio_ci(h_all_dur, j1_all_dur, ks_2samp, seed=1),
        }
    overall_tool["equivalence"] = _equivalence_block(
        len(h_all_dur), len(j1_all_dur),
        overall_tool.get("median_ratio"),
        (overall_boot or {}).get("median_ratio"),
        overall_tool.get("p90_ratio"),
        (overall_boot or {}).get("p90_ratio"),
        ks_all, (overall_boot or {}).get("ks"), th)

    # --- failure rates (J1 rc is shell exit code; semantic caveat recorded)
    failure = {}
    fail_fams = sorted(set(j1_fail_by_family) | set(h_fail_by_family))
    for fam in fail_fams:
        hv = h_fail_by_family.get(fam, [])
        jv = j1_fail_by_family.get(fam, [])
        hr = (sum(hv) / len(hv)) if hv else None
        jr = (sum(jv) / len(jv)) if jv else None
        entry = {"n_harness": len(hv), "n_j1": len(jv),
                 "harness_rate": _r(hr), "j1_rate": _r(jr),
                 "diff": _r((hr - jr) if hr is not None and jr is not None else None)}
        failure[fam] = entry
        if hr is not None and jr is not None and len(hv) >= th["min_fail_n"] and len(jv) >= th["min_fail_n"]:
            if abs(hr - jr) >= th["fail_rate_diff_warn"]:
                _add_alert(alerts, "warn", "failure_rate", fam, hr - jr,
                           th["fail_rate_diff_warn"],
                           "%s failure rate %.2f vs J1 %.2f (J1 rc!=0)" % (fam, hr, jr))
    h_fail_all = [x for v in h_fail_by_family.values() for x in v]
    j_fail_all = [x for v in j1_fail_by_family.values() for x in v]
    failure_overall = {
        "n_harness": len(h_fail_all), "n_j1": len(j_fail_all),
        "harness_rate": _r(sum(h_fail_all) / len(h_fail_all)) if h_fail_all else None,
        "j1_rate": _r(sum(j_fail_all) / len(j_fail_all)) if j_fail_all else None,
    }
    if h_fail_all and j_fail_all and abs(failure_overall["harness_rate"] - failure_overall["j1_rate"]) >= th["fail_rate_diff_warn"]:
        _add_alert(alerts, "warn", "failure_rate_overall", "all",
                   failure_overall["harness_rate"] - failure_overall["j1_rate"],
                   th["fail_rate_diff_warn"],
                   "overall failure rate %.2f vs J1 %.2f" %
                   (failure_overall["harness_rate"], failure_overall["j1_rate"]))

    # --- tool mix
    h_total = sum(h_tool_counts.values()) or 1
    j_counts = Counter()
    for r in (j1_rows or []):
        fam = r.get("tool_family")
        if fam:
            j_counts[fam] += 1
    j_total = sum(j_counts.values()) or 1
    mix = {
        "harness": {k: {"n": v, "share": _r(v / h_total)} for k, v in sorted(h_tool_counts.items())},
        "j1": {k: {"n": v, "share": _r(v / j_total)} for k, v in sorted(j_counts.items())},
        "max_shared_diff": None,
        "max_any_diff": None,
        "n_harness_calls": sum(h_tool_counts.values()),
        "n_j1_calls": sum(j_counts.values()),
        "min_calls": th.get("mix_min_calls", 20),
    }
    all_families = sorted(set(h_tool_counts) | set(j_counts))
    shared = sorted(set(h_tool_counts) & set(j_counts))
    if shared:
        diffs = {k: abs(h_tool_counts[k] / h_total - j_counts[k] / j_total) for k in shared}
        mix["max_shared_diff"] = _r(max(diffs.values()))
        mix["shared_diffs"] = {k: _r(v) for k, v in sorted(diffs.items())}
    if all_families:
        all_diffs = {k: abs((h_tool_counts.get(k, 0) / h_total)
                            - (j_counts.get(k, 0) / j_total))
                     for k in all_families}
        mix["any_diffs"] = {k: _r(v) for k, v in all_diffs.items()}
        mix["max_any_diff"] = _r(max(all_diffs.values()))
    mix["missing_in_harness"] = sorted(set(j_counts) - set(h_tool_counts))
    mix["missing_in_j1"] = sorted(set(h_tool_counts) - set(j_counts))
    # Sample-size gate is on the number of recorded tool calls, not the
    # number of distinct families (the old check needed 20 families and could
    # therefore never fire with the six harness families).
    mix_gate_ok = (sum(h_tool_counts.values()) >= th.get("mix_min_calls", 20)
                   and sum(j_counts.values()) >= th.get("mix_min_calls", 20))
    mix["gate_ok"] = mix_gate_ok
    if mix_gate_ok and mix["max_any_diff"] is not None and mix["max_any_diff"] >= th["mix_diff_warn"]:
        _add_alert(alerts, "warn", "tool_mix", "all", mix["max_any_diff"],
                   th["mix_diff_warn"],
                   "tool-family share differs by up to %.2f (missing in harness: %s; missing in J1: %s)"
                   % (mix["max_any_diff"], ",".join(mix["missing_in_harness"]) or "-",
                      ",".join(mix["missing_in_j1"]) or "-"))

    # --- inference
    reqs = parsed["requests"]
    harness_mock = bool(parsed["run_info"].get("mock", parsed["engine"] == "multi"))
    real_stream = parsed["engine"] == "loop" and parsed["run_info"].get("mock") is False
    ttfts = [r["ttft_s"] for r in reqs if isinstance(r.get("ttft_s"), (int, float))]
    durs = [r["dur_s"] for r in reqs if isinstance(r.get("dur_s"), (int, float)) and r["dur_s"] > 0]
    decodes = [r["decode_s"] for r in reqs if isinstance(r.get("decode_s"), (int, float)) and r["decode_s"] > 0]
    prompts = [r["prompt_tokens"] for r in reqs if isinstance(r.get("prompt_tokens"), (int, float))]
    completions = [r["completion_tokens"] for r in reqs if isinstance(r.get("completion_tokens"), (int, float))]
    cached = [r["cached_tokens"] for r in reqs if isinstance(r.get("cached_tokens"), (int, float))]
    j1_prefill = [float(r["prefill_s"]) for r in (j1_rows or []) if isinstance(r.get("prefill_s"), (int, float)) and r["prefill_s"] > 0]
    j1_query = [float(r["query_s"]) for r in (j1_rows or []) if isinstance(r.get("query_s"), (int, float)) and r["query_s"] > 0]
    inference = {
        "comparable": real_stream,
        "reason": None if real_stream else
                  ("mock backend: no measured LLM latency / TTFT; first_token is null by contract"
                   if parsed["engine"] == "loop" else
                   "synthetic model timing (multi.py inf_s), not a measured backend latency"),
        "n_requests": len(reqs),
        "first_token_present": sum(1 for r in reqs if r.get("first_token_present")),
        "first_token_null_rate": _r(1.0 - sum(1 for r in reqs if r.get("first_token_present")) / len(reqs)) if reqs else None,
        "request_duration_s": _qstats(durs),
        "ttft_s": _qstats(ttfts),
        "decode_s": _qstats(decodes),
        "prompt_tokens": _qstats(prompts),
        "completion_tokens": _qstats(completions),
        "cached_share": (_r(sum(cached) / sum(prompts)) if cached and prompts and sum(prompts) else None),
        "j1_prefill_s": _qstats(j1_prefill),
        "j1_query_s": _qstats(j1_query),
        "j1_prefill_ratio": _r(_ratio(quantile(ttfts, 0.5), quantile(j1_prefill, 0.5))) if real_stream else None,
        "j1_query_ratio": _r(_ratio(quantile(durs, 0.5), quantile(j1_query, 0.5))) if real_stream else None,
    }
    if real_stream and inference["j1_prefill_ratio"] is not None:
        lr = inference["j1_prefill_ratio"]
        if lr >= th["latency_ratio_fail"] or lr <= 1.0 / th["latency_ratio_fail"]:
            _add_alert(alerts, "fail", "inference_ttft", "median_ratio", lr,
                       [1.0 / th["latency_ratio_fail"], th["latency_ratio_fail"]],
                       "median TTFT %.2fx J1 prefill median" % lr)
        elif lr >= th["latency_ratio_warn"] or lr <= 1.0 / th["latency_ratio_warn"]:
            _add_alert(alerts, "warn", "inference_ttft", "median_ratio", lr,
                       [1.0 / th["latency_ratio_warn"], th["latency_ratio_warn"]],
                       "median TTFT %.2fx J1 prefill median" % lr)

    # --- context / growth
    j1_ctx = [float(r["ctx_tokens_est"]) for r in (j1_rows or [])
              if isinstance(r.get("ctx_tokens_est"), (int, float))]
    j1_growth = []
    # J1 growth: adjacent steps within the same log file instance where possible
    try:
        by_group = {}
        for r in (j1_rows or []):
            if isinstance(r.get("ctx_tokens_est"), (int, float)) and r.get("step") is not None:
                key = (r.get("file"), r.get("instance"))
                by_group.setdefault(key, []).append(r)
        for rows_g in by_group.values():
            rows_g = sorted(rows_g, key=lambda x: (x.get("step") if isinstance(x.get("step"), (int, float)) else 0))
            for a, b in zip(rows_g, rows_g[1:]):
                j1_growth.append(float(b["ctx_tokens_est"]) - float(a["ctx_tokens_est"]))
    except Exception:
        j1_growth = []
    h_growth = parsed["context_growth_raw"]
    growth_stats = {
        "n_harness": len(h_growth),
        "harness": _qstats(h_growth),
        "n_j1": len(j1_growth),
        "j1": _qstats(j1_growth),
        "median_ratio": _r(_ratio(quantile([g for g in h_growth if g >= 0], 0.5),
                                  quantile([g for g in j1_growth if g >= 0], 0.5))),
    }
    gr = growth_stats["median_ratio"]
    if gr is not None and (gr >= th["growth_ratio_warn"] or gr <= 1.0 / th["growth_ratio_warn"]):
        _add_alert(alerts, "warn", "context_growth", "median_ratio", gr,
                   [1.0 / th["growth_ratio_warn"], th["growth_ratio_warn"]],
                   "median per-step context growth ratio %.2fx J1" % gr)
    context = {
        "harness_ctx": _qstats(prompts),
        "j1_ctx_est": _qstats(j1_ctx),
        "ctx_median_ratio": _r(_ratio(quantile(prompts, 0.5), quantile(j1_ctx, 0.5))),
        "growth": growth_stats,
        "j1_ctx_note": "J1 ctx_tokens_est is quantized (mostly 500), max ~9k; treat as coarse reference",
    }

    # --- pauses
    pause_durs = []
    for p in parsed["pauses"]:
        if isinstance(p.get("from"), (int, float)) and isinstance(p.get("to"), (int, float)):
            pause_durs.append(float(p["to"]) - float(p["from"]))
    pauses = {"n": len(parsed["pauses"]), "duration_s": _qstats(pause_durs),
              "note": "loop path records pause events only via control POST; multi can generate pause windows"}

    # --- concurrency (descriptive; based on recorded request intervals)
    intervals = []
    for r in reqs:
        if isinstance(r.get("t_start"), (int, float)) and isinstance(r.get("t_end"), (int, float)):
            if r["t_end"] >= r["t_start"]:
                intervals.append((float(r["t_start"]), float(r["t_end"])))
    peak = 0
    if intervals:
        points = []
        for s, e in intervals:
            points.append((s, 1))
            points.append((e, -1))
        # ends before starts at the same instant
        points.sort(key=lambda x: (x[0], x[1]))
        cur = 0
        for _, d in points:
            cur += d
            peak = max(peak, cur)
    concurrency = {
        "n_programs": len(parsed["programs"]),
        "peak_concurrent_requests": peak,
        "n_request_intervals": len(intervals),
        "note": "derived from recorded request intervals; multi t is scaled synthetic time",
    }

    # --- summary / journal
    n_fail = sum(1 for a in alerts if a["level"] == "fail")
    n_warn = sum(1 for a in alerts if a["level"] == "warn")
    notes.append("failure-rate reference uses shell exit code rc!=0, not harness p_fail semantics")
    notes.append("tool durations compare model times (dur_model_s) against J1 real durations")
    if not reference_ok:
        notes.append("no J1 reference rows available: fidelity verdict is untested, not pass/warn/fail")
    if not parsed["requests"]:
        notes.append("no request events found")
    if not reference_ok:
        verdict = "untested"
        verdict_reason = "j1 reference unavailable or empty"
    elif not evaluated_families and not alerts:
        verdict = "untested"
        verdict_reason = ("no tool-duration family had enough paired samples "
                          "(need n_harness>=%d, n_j1>=%d)"
                          % (th["min_ks_n"], th["min_j1_n"]))
    else:
        verdict = "fail" if n_fail else ("warn" if n_warn else "pass")
        verdict_reason = ("thresholds evaluated against J1 reference; alerts are threshold "
                          "warnings, not an equivalence test"
                          + ("; insufficient_n families: %s" % ",".join(insufficient_families)
                             if insufficient_families else ""))
    eq_families = {}
    for fam, e in sorted(tool_duration.items()):
        eq = e.get("equivalence") or {}
        eq_families[fam] = {
            "status": eq.get("status"),
            "n_harness": e.get("n_harness"),
            "n_j1": e.get("n_j1"),
            "reason": eq.get("reason"),
            "metrics": eq.get("metrics"),
        }
    not_exercised = sorted(f for f, v in eq_families.items()
                           if not (tool_duration.get(f, {}).get("n_harness") or 0))
    eq_statuses = [v.get("status") for f, v in eq_families.items()
                   if f not in not_exercised]
    unreferenced = sorted(f for f, v in eq_families.items()
                          if v.get("status") == "no_reference")
    if not reference_ok:
        eq_verdict = "untested"
        eq_reason = "J1 reference unavailable or empty"
    elif "deviates" in eq_statuses or (overall_tool.get("equivalence") or {}).get("status") == "deviates":
        eq_verdict = "deviates"
        eq_reason = ("at least one family shows a 95% bootstrap CI outside the equivalence "
                     "margin / point estimate beyond deviation bound")
    elif "insufficient_n" in eq_statuses:
        eq_verdict = "insufficient_n"
        eq_reason = ("sample-size gate not met for: %s"
                     % ",".join(sorted(f for f in eq_families
                                       if (eq_families[f].get("status") == "insufficient_n"))))
    elif "inconclusive" in eq_statuses:
        eq_verdict = "inconclusive"
        eq_reason = ("95% bootstrap CI crosses an equivalence margin for: %s"
                     % ",".join(sorted(f for f in eq_families
                                       if eq_families[f].get("status") == "inconclusive")))
    elif unreferenced:
        eq_verdict = "inconclusive"
        eq_reason = ("harness families without a J1 reference (coverage incomplete): %s"
                     % ",".join(unreferenced))
    elif not eq_statuses:
        eq_verdict = "insufficient_n"
        eq_reason = "no tool-duration family could be tested"
    else:
        eq_verdict = "equivalent"
        eq_reason = ("all exercised reference families pass the pre-registered "
                     "equivalence margins and sample gate")
        if not_exercised:
            eq_reason += ("; reference families not exercised by the harness are "
                          "reported separately and do not enter the per-family verdict: %s"
                          % ",".join(not_exercised))
    equivalence = {
        "method": "TOST-style percentile bootstrap equivalence test (pre-registered margins)",
        "verdict": eq_verdict,
        "verdict_reason": eq_reason,
        "margins": {"median_ratio": [round(1.0 / th["equiv_median_ratio"], 4),
                                     round(th["equiv_median_ratio"], 4)],
                    "p90_ratio": [round(1.0 / th["equiv_p90_ratio"], 4),
                                  round(th["equiv_p90_ratio"], 4)],
                    "ks": [0.0, round(th["equiv_ks"], 4)],
                    "failure_rate_diff_note": "descriptive only; J1 failure uses shell rc!=0"},
        "sample_size_gate": {"min_n_harness": th["equiv_min_n_harness"],
                             "min_n_j1": th["equiv_min_n_j1"]},
        "families": eq_families,
        "unreferenced_families": unreferenced,
        "not_exercised_families": not_exercised,
        "coverage_complete": not unreferenced,
        "overall_tool_status": (overall_tool.get("equivalence") or {}).get("status"),
        "definition": ("equivalent = n gate met and all 95% CIs inside margins for every "
                       "reference family exercised by the harness; reference families absent "
                       "from the harness are listed in not_exercised_families (tool_mix metrics "
                       "report coverage) and do not by themselves block the per-family verdict; "
                       "deviates = CI wholly outside a margin or point beyond deviation bound; "
                       "inconclusive = CI straddles margin; insufficient_n = below sample gate; "
                       "no_reference = family absent from J1"),
    }
    report = {
        "schema": "harness-fidelity/v1",
        "run": {
            "path": os.path.abspath(run_path) if run_path else None,
            "layout": layout,
            "event_files": [os.path.abspath(f) for f in files] if files else [],
            "engine": parsed["engine"],
            "programs": parsed["programs"],
            "n_programs": len(parsed["programs"]),
            "n_events": len(events),
            "parse_errors": parse_errors,
            "clock": parsed.get("clock"),
            "event_schema": parsed.get("schema"),
            "run_id": parsed["run_info"].get("run_id"),
        },
        "reference": j1_meta,
        "thresholds": th,
        "metrics": {
            "tool_duration_per_family": tool_duration,
            "tool_duration_overall": overall_tool,
            "failure_rate": failure,
            "failure_rate_overall": failure_overall,
            "tool_mix": mix,
            "tool_mix_note": ("share diff covers the union of families; missing families count as "
                              "share 0; gate requires >= %d calls on each side"
                              % th.get("mix_min_calls", 20)),
            "inference": inference,
            "context": context,
            "pauses": pauses,
            "concurrency": concurrency,
        },
        "alerts": alerts,
        "notes": notes,
        "summary": {"verdict": verdict,
                    "verdict_reason": verdict_reason,
                    "descriptive_only": True,
                    "equivalence_test": True,
                    "verdict_meaning": ("verdict uses threshold-based descriptive alerts against "
                                        "pooled J1 rows; the sample-gated TOST-style equivalence "
                                        "block is the equivalence/deviation test and gate=equiv "
                                        "requires its verdict=='equivalent'"),
                    "equivalence": equivalence,
                    "reference_ok": reference_ok,
                    "n_fail": n_fail, "n_warn": n_warn,
                    "evaluated_families": evaluated_families,
                    "insufficient_families": insufficient_families,
                    "no_j1_families": no_j1_families,
        "bootstrap": "1000-resample percentile CI per evaluated family "
                                "(deterministic seed, sorted inputs, descriptive only)"},
    }
    return report


# ---------------------------------------------------------------------------
# markdown rendering / CLI


def render_markdown(report):
    r = report["metrics"]
    lines = []
    lines.append("# Harness fidelity report")
    lines.append("")
    run = report["run"]
    ref = report["reference"]
    lines.append("- run: `%s` (engine=%s, programs=%s, events=%s)"
                 % (run.get("path"), run.get("engine"), run.get("n_programs"), run.get("n_events")))
    lines.append("- reference: `%s` (rows=%s)" % (ref.get("path"), ref.get("rows")))
    lines.append("- verdict: **%s** (warn=%d, fail=%d; %s)"
                 % (report["summary"]["verdict"], report["summary"]["n_warn"], report["summary"]["n_fail"],
                    report["summary"].get("verdict_reason", "")))
    eq = report["summary"].get("equivalence") or {}
    if eq:
        lines.append("- equivalence verdict: **%s** (%s)" % (eq.get("verdict"), eq.get("verdict_reason")))
        lines.append("- equivalence method: %s; sample gate harness>=%s, J1>=%s; margins median ratio %s, p90 ratio %s, KS %s"
                     % (eq.get("method"), (eq.get("sample_size_gate") or {}).get("min_n_harness"),
                        (eq.get("sample_size_gate") or {}).get("min_n_j1"),
                        (eq.get("margins") or {}).get("median_ratio"),
                        (eq.get("margins") or {}).get("p90_ratio"),
                        (eq.get("margins") or {}).get("ks")))
    lines.append("")
    if eq:
        lines.append("## Equivalence / deviation test")
        lines.append("")
        lines.append("| family | status | n_h | n_j1 | median ratio (95% CI) | p90 ratio (95% CI) | KS (95% CI) |")
        lines.append("|---|---|---:|---:|---|---|---|")
        for fam in sorted(eq.get("families") or {}):
            ef = eq["families"][fam]
            mm = ef.get("metrics") or {}
            def _pm(m):
                if not m:
                    return "—"
                return "%s (%s)" % (_fmt(m.get("point")), m.get("ci95"))
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                fam, ef.get("status"), ef.get("n_harness"), ef.get("n_j1"),
                _pm(mm.get("median_ratio")), _pm(mm.get("p90_ratio")), _pm(mm.get("ks"))))
        lines.append("")
        lines.append("- definition: %s" % eq.get("definition"))
        if eq.get("unreferenced_families"):
            lines.append("- unreferenced harness families: %s"
                         % ", ".join(eq.get("unreferenced_families")))
        lines.append("")
    lines.append("## Tool duration by family")
    lines.append("")
    lines.append("| family | n_h | n_j1 | h med | J1 med | ratio | h p90 | J1 p90 | p90 ratio | KS |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fam, e in sorted(r["tool_duration_per_family"].items()):
        h = e.get("harness") or {}
        j = e.get("j1") or {}
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            fam, e.get("n_harness"), e.get("n_j1"),
            _fmt(h.get("median")), _fmt(j.get("median")), _fmt(e.get("median_ratio")),
            _fmt(h.get("p90")), _fmt(j.get("p90")), _fmt(e.get("p90_ratio")),
            _fmt(e.get("ks"), 3)))
    o = r["tool_duration_overall"]
    oh, oj = o.get("harness") or {}, o.get("j1") or {}
    lines.append("| **all** | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        o.get("n_harness"), o.get("n_j1"), _fmt(oh.get("median")), _fmt(oj.get("median")),
        _fmt(o.get("median_ratio")), _fmt(oh.get("p90")), _fmt(oj.get("p90")),
        _fmt(o.get("p90_ratio")), _fmt(o.get("ks"), 3)))
    lines.append("")
    lines.append("## Failure rate")
    lines.append("")
    lines.append("| family | n_h | n_j1 | harness | J1(rc!=0) | diff |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for fam, e in sorted(r["failure_rate"].items()):
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            fam, e.get("n_harness"), e.get("n_j1"), _fmt(e.get("harness_rate")),
            _fmt(e.get("j1_rate")), _fmt(e.get("diff"))))
    fo = r["failure_rate_overall"]
    lines.append("| **all** | %s | %s | %s | %s | |" % (
        fo.get("n_harness"), fo.get("n_j1"), _fmt(fo.get("harness_rate")), _fmt(fo.get("j1_rate"))))
    lines.append("")
    lines.append("## Tool mix")
    lines.append("")
    mix = r.get("tool_mix") or {}
    lines.append("- harness calls: %s; J1 calls: %s; gate_ok: %s; max share diff: %s"
                 % (mix.get("n_harness_calls"), mix.get("n_j1_calls"),
                    mix.get("gate_ok"), _fmt(mix.get("max_any_diff"))))
    lines.append("- missing in harness: %s; missing in J1: %s"
                 % (", ".join(mix.get("missing_in_harness") or []) or "—",
                    ", ".join(mix.get("missing_in_j1") or []) or "—"))
    for fam in sorted(set(mix.get("harness") or {}) | set(mix.get("j1") or {})):
        h = (mix.get("harness") or {}).get(fam) or {}
        j = (mix.get("j1") or {}).get(fam) or {}
        lines.append("- %s: harness n=%s share=%s; J1 n=%s share=%s"
                     % (fam, h.get("n", 0), _fmt(h.get("share")),
                        j.get("n", 0), _fmt(j.get("share"))))
    lines.append("")
    lines.append("## Inference / context / concurrency")
    lines.append("")
    inf = r["inference"]
    lines.append("- comparable: `%s` — %s" % (inf.get("comparable"), inf.get("reason") or "real streaming loop run"))
    lines.append("- requests: %s, first_token null rate: %s" % (inf.get("n_requests"), _fmt(inf.get("first_token_null_rate"))))
    lines.append("- request dur s: %s; TTFT s: %s; decode s: %s" % (
        _brief(inf.get("request_duration_s")), _brief(inf.get("ttft_s")), _brief(inf.get("decode_s"))))
    lines.append("- prompt tokens: %s; completion tokens: %s; cached share: %s" % (
        _brief(inf.get("prompt_tokens")), _brief(inf.get("completion_tokens")), _fmt(inf.get("cached_share"))))
    lines.append("- J1 prefill s: %s (ratio %s); J1 query s: %s (ratio %s)" % (
        _brief(inf.get("j1_prefill_s")), _fmt(inf.get("j1_prefill_ratio")),
        _brief(inf.get("j1_query_s")), _fmt(inf.get("j1_query_ratio"))))
    ctx = r["context"]
    lines.append("- context harness: %s vs J1 ctx_est: %s (median ratio %s)" % (
        _brief(ctx.get("harness_ctx")), _brief(ctx.get("j1_ctx_est")), _fmt(ctx.get("ctx_median_ratio"))))
    g = ctx["growth"]
    lines.append("- context growth: harness %s vs J1 %s (median ratio %s)" % (
        _brief(g.get("harness")), _brief(g.get("j1")), _fmt(g.get("median_ratio"))))
    lines.append("- pauses: %s; peak concurrent requests: %s" % (
        r["pauses"].get("n"), r["concurrency"].get("peak_concurrent_requests")))
    lines.append("")
    lines.append("## Alerts")
    lines.append("")
    if not report["alerts"]:
        lines.append("_(none)_")
    else:
        for a in report["alerts"]:
            lines.append("- **%s** [%s/%s]: %s" % (a["level"], a["metric"], a["key"], a["message"]))
    if report.get("notes"):
        lines.append("")
        lines.append("## Notes")
        lines.append("")
        for n in report["notes"]:
            lines.append("- " + n)
    lines.append("")
    return "\n".join(lines)


def _fmt(x, nd=3):
    if x is None:
        return "—"
    try:
        return ("%." + str(nd) + "g") % float(x)
    except Exception:
        return str(x)


def _brief(q):
    if not q:
        return "—"
    return "n=%s med=%s p90=%s" % (q.get("n"), _fmt(q.get("median")), _fmt(q.get("p90")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run dir, program dir, or events.jsonl")
    ap.add_argument("--j1", default=DEFAULT_J1, help="J1 reference JSONL")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--summary", action="store_true", help="print one-line JSON summary")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 unless verdict is pass (missing J1 reference is untested = nonzero)")
    ap.add_argument("--strict-equiv", action="store_true",
                    help="exit 1 unless the sample-gated equivalence verdict is 'equivalent'")
    a = ap.parse_args(argv)
    report = build_report(a.run, j1_path=a.j1)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as f:
            f.write(text)
    if a.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_md)), exist_ok=True)
        with open(a.out_md, "w", encoding="utf-8") as f:
            f.write(render_markdown(report))
    if a.summary:
        print(json.dumps({"verdict": report["summary"]["verdict"],
                          "equivalence_verdict": (report["summary"].get("equivalence") or {}).get("verdict"),
                          "warn": report["summary"]["n_warn"],
                          "fail": report["summary"]["n_fail"],
                          "alerts": [a2["message"] for a2 in report["alerts"]]},
                         ensure_ascii=False))
    else:
        print(text)
    if a.strict and report["summary"]["verdict"] != "pass":
        return 1
    if a.strict_equiv and (report["summary"].get("equivalence") or {}).get("verdict") != "equivalent":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
