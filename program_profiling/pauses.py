"""Pause-window sampler (control-plane stub).

The harness *records* pause windows; this module is a scenario generator that
plays the control plane for calibration runs.  Defaults follow the
FreeInference / tool-agent observation that pauses are heavy-tailed: many
short windows, a few very long ones.

Models:
  none        no windows
  uniform     U(lo, hi)                      (the old ad-hoc 1-10 s / 10-30 s)
  lognormal   lognormal(median, sigma), capped
  empirical   draw from an explicit list (calibrated on FreeInference buckets)
"""
from __future__ import annotations

import math


def sample(rng, model="lognormal", lo=1.0, hi=10.0, median=4.0, sigma=0.9,
           cap=120.0, empirical=None):
    if model in (None, "", "none"):
        return None
    if model == "uniform":
        return round(min(cap, max(0.0, rng.uniform(lo, hi))), 3)
    if model == "lognormal":
        mu = math.log(max(float(median), 1e-3))
        return round(min(cap, rng.lognormvariate(mu, max(sigma, 1e-3))), 3)
    if model == "empirical":
        xs = list(empirical or [])
        if not xs:
            return None
        return round(min(cap, max(0.0, rng.choice(xs))), 3)
    raise ValueError("unknown pause model: %r" % (model,))
