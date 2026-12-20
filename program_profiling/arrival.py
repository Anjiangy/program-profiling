"""Arrival-process sampler for multi-program runs.

``multi.py`` starts every program at the same instant.  Real agent fleets do
not: Mooncake-style tool-agent traces show Poisson-like session starts with
bursts.  This module provides the sampler; ``multi.py`` consumes it through
``--arrival-model`` / ``arrival`` in a load spec.

Models:
  sync      every program starts at 0 (legacy behaviour)
  poisson   exponential inter-arrivals at ``rate_per_min``
  bursty    gamma(shape) inter-arrivals, mean = 1/rate (bursts)
"""
from __future__ import annotations


def gaps(rng, model, n, rate_per_min=2.0, shape=2.0):
    if n <= 1 or model in (None, "", "sync"):
        return [0.0] * max(n, 0)
    rate = max(float(rate_per_min), 1e-6) / 60.0
    if model == "poisson":
        return [rng.expovariate(rate) for _ in range(n)]
    if model == "bursty":
        return [rng.gammavariate(max(shape, 1e-3), 1.0 / (rate * max(shape, 1e-3))) for _ in range(n)]
    raise ValueError("unknown arrival model: %r" % (model,))


def offsets(rng, model, n, rate_per_min=2.0, shape=2.0):
    """Cumulative offsets (seconds), first program at 0."""
    g = gaps(rng, model, n, rate_per_min, shape)
    out, acc = [], 0.0
    for x in g:
        out.append(acc)
        acc += x
    if out:
        base = out[0]
        out = [round(max(0.0, x - base), 3) for x in out]
    return out
