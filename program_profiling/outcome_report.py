"""Project-held-out outcome comparison report (L7 / P1).

Compares a harness run's tool outcomes with the real J1 reference while keeping
a project-level holdout split.  The report deliberately states which fields are
unavailable in the reference: J1 has no tool output text/length and no true
session termination reason, so those rows are marked unavailable instead of
being fabricated.

    program-profiling outcome-report --run logs/benchmark/loop-natural-short \
        --j1 docs/data/j1-real-tools-v3.jsonl --out-md report.md
"""
import argparse
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict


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


def _read_events(run_dir):
    paths = []
    for root, _dirs, files in os.walk(run_dir):
        if "events.jsonl" in files:
            paths.append(os.path.join(root, "events.jsonl"))
    if not paths and os.path.isfile(run_dir):
        paths = [run_dir]
    events = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    events.append(obj)
    return events


def _harness_stats(events):
    durations = defaultdict(list)
    seqs = defaultdict(list)
    statuses = Counter()
    out_chars = []
    programs = set()
    for e in events:
        kind = e.get("kind") or e.get("type")
        pid = e.get("pid") or e.get("program_id") or "p0"
        if kind in ("run",):
            programs.add(pid)
        if kind in ("tool", "tool_end") and e.get("tool"):
            fam = e.get("tool")
            dur = e.get("dur_model_s", e.get("dur_actual_s"))
            try:
                if dur is not None:
                    durations[fam].append(float(dur))
            except (TypeError, ValueError):
                pass
            seqs[pid].append((e.get("step", len(seqs[pid])), fam))
            if e.get("out_chars") is not None:
                try:
                    out_chars.append(int(e["out_chars"]))
                except (TypeError, ValueError):
                    pass
        if kind == "summary" and e.get("status"):
            statuses[e.get("status") or "unknown"] += 1
        if kind == "program_end":
            # Multi program_end has no status field; a completed program_end is
            # the normal termination marker, so classify it as completed.
            statuses[e.get("status") or "completed"] += 1
    for seq in seqs.values():
        seq.sort(key=lambda x: (x[0] if x[0] is not None else -1))
    return {"durations": dict(durations), "sequences": seqs,
            "statuses": dict(statuses), "output_chars": out_chars,
            "programs": sorted(programs)}


def _j1_load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if isinstance(r, dict) and r.get("tool_family") not in (None, "none"):
                rows.append(r)
    return rows


def _project_key(row):
    """Repository-level project key for SWE-bench style instance ids.

    ``django__django-11087`` and ``django__django-11099`` belong to the same
    repository; splitting on the full instance id leaks repositories across
    fit/holdout (review P1-02).  Fall back to the instance/file string when no
    ``owner__repo-issue`` separator exists.
    """
    inst = str(row.get("instance") or row.get("file") or "?")
    return inst.split("__", 1)[0] if "__" in inst else inst


def _split_projects(rows, seed=0, holdout_fraction=0.5):
    projects = sorted({_project_key(r) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(projects)
    k = max(1, int(round(len(projects) * holdout_fraction))) if len(projects) > 1 else len(projects)
    holdout = set(projects[:k])
    fit = set(projects[k:])
    return projects, fit, holdout


def _j1_stats(rows):
    durations = defaultdict(list)
    seqs = defaultdict(list)
    cmd_chars = []
    for r in rows:
        fam = r.get("tool_family")
        try:
            if r.get("dur") is not None:
                durations[fam].append(float(r["dur"]))
        except (TypeError, ValueError):
            pass
        key = (str(r.get("instance") or r.get("file") or "?"),
               str(r.get("file") or "default"))
        seqs[key].append((r.get("step", 0), fam, r.get("rc")))
        if r.get("cmd"):
            cmd_chars.append(len(str(r["cmd"])))
    for seq in seqs.values():
        seq.sort(key=lambda x: (x[0] if isinstance(x[0], (int, float)) else 0))
    return {"durations": dict(durations), "sequences": seqs,
            "cmd_chars": cmd_chars,
            "instances": sorted({str(r.get("instance") or r.get("file") or "?") for r in rows})}


def _transitions(sequences):
    counts = Counter()
    pairs = 0
    rep = 0
    for seq in sequences.values():
        fams = [x[1] for x in seq]
        for a, b in zip(fams, fams[1:]):
            counts[(a, b)] += 1
            pairs += 1
            if a == b:
                rep += 1
    matrix = [{"from": a, "to": b, "n": n}
              for (a, b), n in sorted(counts.items())]
    return {"matrix": matrix, "n_transitions": pairs,
            "repeat_rate": (rep / pairs if pairs else None)}


def _end_reasons(seqs):
    last_family = Counter()
    last_rc = Counter()
    for seq in seqs.values():
        if not seq:
            continue
        last_family[str(seq[-1][1])] += 1
        if len(seq[-1]) > 2 and seq[-1][2] is not None:
            last_rc[str(seq[-1][2])] += 1
    return {"last_tool_family": dict(last_family), "last_rc": dict(last_rc)}


def _ks(a, b):
    if not a or not b:
        return None
    try:
        import fidelity
        return float(fidelity.ks_2samp(a, b))
    except Exception:
        pass
    xs = sorted(set(a) | set(b))
    ca = cb = 0.0
    best = 0.0
    sa, sb = sorted(a), sorted(b)
    i = j = 0
    while i < len(sa) or j < len(sb):
        v = min(sa[i] if i < len(sa) else float("inf"),
                sb[j] if j < len(sb) else float("inf"))
        while i < len(sa) and sa[i] <= v:
            i += 1
        while j < len(sb) and sb[j] <= v:
            j += 1
        best = max(best, abs(i / len(sa) - j / len(sb)))
    return best


def _family_table(h_durs, j_durs, j_hdurs=None):
    fams = sorted(set(h_durs) | set(j_durs))
    rows = []
    for fam in fams:
        h = h_durs.get(fam) or []
        j = j_durs.get(fam) or []
        jh = (j_hdurs or {}).get(fam) or []
        row = {
            "family": fam,
            "n_harness": len(h), "n_j1_holdout": len(jh), "n_j1_all": len(j),
            "p50_harness": _q(h, 0.5), "p50_j1_holdout": _q(jh, 0.5),
            "p90_harness": _q(h, 0.9), "p90_j1_holdout": _q(jh, 0.9),
            "median_diff_holdout": (None if not h or not jh else _q(h, 0.5) - _q(jh, 0.5)),
            "p90_diff_holdout": (None if not h or not jh else _q(h, 0.9) - _q(jh, 0.9)),
            "ks_holdout": _ks(h, jh),
        }
        rows.append(row)
    return rows


def _boot_ci(groups_a, groups_b, stat, boot=200, seed=0):
    if not groups_a or not groups_b:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(max(10, int(boot))):
        a = [x for g in groups_a for x in g]
        b = [x for g in groups_b for x in g]
        sa = [x for g in (rng.choice(groups_a) for _ in groups_a) for x in g]
        sb = [x for g in (rng.choice(groups_b) for _ in groups_b) for x in g]
        try:
            v = stat(sa, sb)
        except Exception:
            v = None
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return [round(_q(vals, 0.025), 4), round(_q(vals, 0.975), 4)]


def build_report(run_dir, j1_path, seed=0, holdout_fraction=0.5, boot=200):
    events = _read_events(run_dir)
    hev = _harness_stats(events)
    statuses = hev["statuses"]
    completed = statuses.get("completed", 0)
    error = sum(statuses.get(k, 0) for k in
                ("req_error", "protocol_errors", "error", "failed"))
    incomplete = sum(statuses.get(k, 0) for k in statuses
                     if k not in ("completed", "req_error", "protocol_errors",
                                  "error", "failed"))
    started = max(sum(statuses.values()), len(hev["programs"]))
    outcomes = {"completed": completed, "incomplete": incomplete, "error": error}
    rows = _j1_load(j1_path)
    projects, fit, holdout = _split_projects(rows, seed, holdout_fraction)
    train_rows = [r for r in rows if _project_key(r) in fit]
    hold_rows = [r for r in rows if _project_key(r) in holdout]
    jh = _j1_stats(hold_rows)
    ja = _j1_stats(rows)
    h_sequences = {k: v for k, v in hev["sequences"].items()}
    j_sequences_holdout = jh["sequences"]

    # Bootstrap by group: program for harness, instance/project for J1.
    h_by_pid = defaultdict(list)
    for e in events:
        if (e.get("kind") or e.get("type")) in ("tool", "tool_end") and e.get("tool"):
            if e.get("dur_model_s") is not None:
                pid = e.get("pid") or e.get("program_id") or "p0"
                try:
                    h_by_pid[pid].append(float(e["dur_model_s"]))
                except (TypeError, ValueError):
                    pass
    h_groups = [h_by_pid[k] for k in sorted(h_by_pid)]
    j_by_project = defaultdict(list)
    for r in hold_rows:
        if r.get("dur") is not None:
            j_by_project[_project_key(r)].append(float(r["dur"]))
    j_groups = [j_by_project[k] for k in sorted(j_by_project)]
    boot_median_diff = _boot_ci(h_groups, j_groups,
                                lambda a, b: _q(a, 0.5) - _q(b, 0.5), boot, seed)
    h_rep = _repeat_rate(h_sequences)
    j_rep = _transitions(j_sequences_holdout)["repeat_rate"]
    # rate bootstrap over programs/instances
    rep_boot = None
    if h_sequences and j_sequences_holdout:
        rng = random.Random(seed + 1)
        vals = []
        for _ in range(max(10, int(boot))):
            hs = [h_sequences[rng.choice(list(h_sequences))] for _ in list(h_sequences)]
            js = [j_sequences_holdout[rng.choice(list(j_sequences_holdout))]
                  for _ in list(j_sequences_holdout)]
            if not hs or not js:
                continue
            v = _repeat_rate({str(i): s for i, s in enumerate(hs)}) - \
                _repeat_rate({str(i): s for i, s in enumerate(js)})
            if v is not None:
                vals.append(v)
        if vals:
            rep_boot = [round(_q(vals, 0.025), 4), round(_q(vals, 0.975), 4)]

    return {
        "schema": "harness-outcome-report/v1",
        "inputs": {"run": os.path.abspath(run_dir), "j1": os.path.abspath(j1_path)},
        "notes": {
            "output_length": "J1 has no tool-output text/length; output_chars is harness-only (unavailable in J1)",
            "stop_reason": "J1 has step/rc but no true session stop reason; last-step/rc shown separately from harness summary status",
            "uncertainty": "bootstrap by program (harness) and by repository project (J1); intervals are approximate",
            "split": "J1 repository projects (owner__repo prefix) are split into fit/holdout; the harness is not fit to J1, so fit is only a reference subset",
        },
        "split": {"seed": seed, "holdout_fraction": holdout_fraction,
                  "n_projects": len(projects), "n_fit_projects": len(fit),
                  "n_holdout_projects": len(holdout),
                  "fit_projects": sorted(fit), "holdout_projects": sorted(holdout)},
        "harness": {
            "n_events": len(events),
            "programs": hev["programs"],
            "started": started,
            "outcomes": outcomes,
            "outcome_sum_ok": sum(outcomes.values()) == started,
            "durations": {k: {"n": len(v), "p50": _q(v, 0.5), "p90": _q(v, 0.9)}
                          for k, v in sorted(hev["durations"].items())},
            "statuses": hev["statuses"],
            "output_chars": ({"n": len(hev["output_chars"]),
                              "p50": _q(hev["output_chars"], 0.5),
                              "p90": _q(hev["output_chars"], 0.9)}
                             if hev["output_chars"] else {"n": 0, "unavailable": True}),
            "action_transitions": _transitions(h_sequences),
            "repeat_rate": h_rep,
            "end_reasons": _end_reasons(h_sequences),
        },
        "j1": {
            "rows": len(rows), "n_instances": len(ja["instances"]),
            "holdout": {
                "rows": len(hold_rows),
                "durations": {k: {"n": len(v), "p50": _q(v, 0.5), "p90": _q(v, 0.9)}
                              for k, v in sorted(jh["durations"].items())},
                "action_transitions": _transitions(jh["sequences"]),
                "repeat_rate": j_rep,
                "end_reasons": _end_reasons(jh["sequences"]),
                "cmd_chars": ({"n": len(jh["cmd_chars"]),
                               "p50": _q(jh["cmd_chars"], 0.5),
                               "p90": _q(jh["cmd_chars"], 0.9)}
                              if jh["cmd_chars"] else {"n": 0}),
                "train_rows": len(train_rows),
            },
            "all": {"rows": len(rows), "n_instances": len(ja["instances"]),
                    "repeat_rate": _transitions(ja["sequences"])["repeat_rate"]},
        },
        "family_comparison": _family_table(hev["durations"], ja["durations"],
                                           jh["durations"]),
        "uncertainty": {
            "median_diff_holdout_boot95": boot_median_diff,
            "repeat_rate_diff_boot95": rep_boot,
            "method": "percentile bootstrap; see notes",
            "n_program_groups": len(h_groups),
            "n_instance_groups_holdout": len(j_groups),
        },
    }

def _repeat_rate(sequences):
    pairs = same = 0
    for seq in sequences.values():
        fams = [x[1] for x in seq]
        for a, b in zip(fams, fams[1:]):
            pairs += 1
            same += (a == b)
    return (same / pairs) if pairs else None


def render_markdown(rep):
    L = ["# Tool outcome comparison (project-held-out)", ""]
    L.append("- run: `%s`" % rep["inputs"]["run"])
    L.append("- J1: `%s` (%d rows, %d projects; holdout %d, fit %d)" % (
        rep["inputs"]["j1"], rep["j1"]["rows"], rep["split"]["n_projects"],
        rep["split"]["n_holdout_projects"], rep["split"]["n_fit_projects"]))
    L.append("- harness programs: %d; events: %d; statuses: %s" % (
        len(rep["harness"]["programs"]), rep["harness"]["n_events"],
        json.dumps(rep["harness"]["statuses"], ensure_ascii=False)))
    L.append("")
    L.append("## Per-family duration")
    L.append("")
    L.append("| family | n harness | n J1 holdout | p50 h | p50 J1 | p90 h | p90 J1 | KS |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rep["family_comparison"]:
        L.append("| %s | %d | %d | %s | %s | %s | %s | %s |" % (
            r["family"], r["n_harness"], r["n_j1_holdout"],
            _f(r["p50_harness"]), _f(r["p50_j1_holdout"]),
            _f(r["p90_harness"]), _f(r["p90_j1_holdout"]), _f(r["ks_holdout"])))
    L.append("")
    L.append("## Action transitions / repetition / end reasons")
    L.append("")
    L.append("- harness repeat rate: %s; J1 holdout repeat rate: %s" % (
        _f(rep["harness"]["repeat_rate"]), _f(rep["j1"]["holdout"]["repeat_rate"])))
    L.append("- harness statuses (per program): %s" % json.dumps(
        rep["harness"]["statuses"], ensure_ascii=False))
    L.append("- harness end reasons (last observed tool): %s" % json.dumps(
        rep["harness"]["end_reasons"], ensure_ascii=False))
    L.append("- J1 holdout last-step/rc: %s" % json.dumps(
        rep["j1"]["holdout"]["end_reasons"], ensure_ascii=False))
    L.append("- harness transitions: %s" % json.dumps(
        rep["harness"]["action_transitions"]["matrix"], ensure_ascii=False))
    L.append("")
    L.append("## Unavailable / limitations")
    L.append("")
    for k, v in rep["notes"].items():
        L.append("- **%s**: %s" % (k, v))
    L.append("- uncertainty: %s" % json.dumps(rep["uncertainty"], ensure_ascii=False))
    L.append("")
    return "\n".join(L)


def _f(v):
    if v is None:
        return "—"
    try:
        return "%.4g" % float(v)
    except Exception:
        return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="harness run dir or events.jsonl")
    ap.add_argument("--j1", required=True, help="J1 reference jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-fraction", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    a = ap.parse_args(argv)
    if not os.path.exists(a.run):
        print("[outcome_report] run not found: %s" % a.run, file=sys.stderr)
        return 2
    if not os.path.isfile(a.j1):
        print("[outcome_report] J1 not found: %s" % a.j1, file=sys.stderr)
        return 2
    rep = build_report(a.run, a.j1, a.seed, a.holdout_fraction, a.boot)
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as f:
            f.write(text)
    md = render_markdown(rep)
    if a.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_md)), exist_ok=True)
        with open(a.out_md, "w", encoding="utf-8") as f:
            f.write(md)
    if a.out_json or a.out_md:
        print(json.dumps({"schema": rep["schema"], "ok": True,
                          "family_comparison": len(rep["family_comparison"])},
                         ensure_ascii=False))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
