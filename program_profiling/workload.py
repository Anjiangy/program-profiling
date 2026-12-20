"""inference-perf workload vocabulary for load specs.

inference-perf names agentic workloads ``shared_prefix`` / ``multi_turn`` /
``tool_call``.  We accept those names in ``loads/*.json`` and expand the
knobs this harness actually has; unknown keys are left untouched so a spec can
still be consumed by other tools.

Mapping:
  shared_prefix  every program starts from a common base context (``l0``)
  multi_turn     several LLM<->tool turns (``turns`` >= 4)
  tool_call      tools dominate, longer turn counts
  chat           short multi-turn style (default turns 8, low growth; a spec may reduce it)
"""
from __future__ import annotations


DEFAULTS = {
    "shared_prefix": {"turns": 10, "shared_prefix": True},
    "multi_turn": {"turns": 10},
    "tool_call": {"turns": 10},
    "chat": {"turns": 8, "growth": 600, "tool_mix": [["view_file", 40], ["grep", 20], ["edit_file", 10],
                                                     ["run_pytest", 5], ["run_build", 0], ["batch_script", 5]]},
}


def normalize(spec):
    """Return a copy of *spec* with workload defaults filled in."""
    if not isinstance(spec, dict):
        return spec
    out = dict(spec)
    w = out.get("workload") or out.get("scenario") or ""
    if not w:
        return out
    if w not in DEFAULTS:
        raise ValueError("unknown workload %r (known: %s)" % (w, ", ".join(sorted(DEFAULTS))))
    for k, v in DEFAULTS[w].items():
        out.setdefault(k, v)
    out["workload"] = w
    return out
