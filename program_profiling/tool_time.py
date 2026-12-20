"""Configurable tool-duration models for the self-built harness.

Presets (selected with ``--tool-time-model`` / load ``tool_time_model``):

  short   mini-swe-agent-like: family medians in the 0.06-2.5 s range,
          lognormal jitter, capped at 8 s.  Tool time is small next to
          inference, as in a light coding agent.
  heavy   explicit long-tool mixture: with probability ``long_prob``
          (default 0.55, i.e. >50% of tools) draw a long duration
          (lognormal median 45 s, clamped to [long_threshold, long_cap]);
          otherwise draw the short distribution.  Gives an easy knob to
          create loads with any long-tool share.
  mixed   LEGACY-ONLY per-family empirical quantile table taken from the
          deprecated J1 v1 summary rows (docs/data/j1-real-tools.jsonl,
          sum_r*/sum_s4, dur>0).  Kept for historical reproduction; current
          fidelity/outcome use docs/data/j1-real-tools-v3.jsonl and do not
          treat mixed as current evidence.
  j1v3    per-family empirical sample table from the current
          docs/data/j1-real-tools-v3.jsonl reference (view_file, grep,
          run_pytest, run_build).  Used by the sample-gated equivalence
          benchmark scenario; no content multiplier is applied so the
          duration distribution is exactly the reference sample.
  formula legacy content-driven cost model in tools.py (default).

``long_prob`` can be given explicitly for any non-formula model (it then
overrides the base draw with probability p and is a hard control of the
expected long-tool share).  ``tool_time_scale`` multiplies the final
duration.  The legacy caps in multi.py/loop.py (max_tool_s / time_scale)
still apply afterwards, so set ``max_tool_s=0`` when you need the full tail.
"""
import json
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CONFIG = os.path.join(_HERE, "tool_time.json")
_CFG_CACHE = {}
_ACTIVE = None


def load_config(path=None):
    p = os.path.abspath(path) if path else _DEFAULT_CONFIG
    if p not in _CFG_CACHE:
        with open(p, encoding="utf-8") as f:
            _CFG_CACHE[p] = json.load(f)
    return _CFG_CACHE[p]


def build_act(model="formula", scale=None, long_prob=None, long_threshold=None,
              long_median=None, long_sigma=None, config_path=None):
    """Build and return a duration-model config without touching the global.

    Returns None for the plain legacy formula (no overrides).  Multi.py uses
    this to give each program its own duration model (per-program profiles).
    """
    model = (model or "formula").strip().lower()
    if model not in ("formula", "short", "heavy", "mixed", "j1v3"):
        raise ValueError("unknown tool_time_model %r" % model)
    if model == "formula" and scale is None and long_prob is None \
            and long_threshold is None and long_median is None and not config_path:
        return None
    cfg = load_config(config_path)
    default_long = cfg.get("default_long", {})
    preset = cfg.get(model, {}) if model != "formula" else {}
    act = {
        "model": model,
        "scale": 1.0 if scale is None else float(scale),
        "long_threshold": float(
            long_threshold if long_threshold is not None
            else preset.get("long_threshold", default_long.get("threshold", 30.0))),
        "long_median": float(
            long_median if long_median is not None
            else preset.get("long_median", default_long.get("median", 45.0))),
        "long_sigma": float(
            long_sigma if long_sigma is not None
            else preset.get("long_sigma", default_long.get("sigma", 0.55))),
        "long_cap": float(preset.get("long_cap", default_long.get("cap", 240.0))),
        "long_prob": None if long_prob is None else float(long_prob),
        "cfg": cfg,
        "preset": preset,
    }
    if model == "heavy" and long_prob is None:
        act["long_prob"] = float(preset.get("long_prob", 0.55))
    if act["long_prob"] is not None and not (0.0 <= act["long_prob"] <= 1.0):
        raise ValueError("long_prob must be in [0, 1]")
    return act


def configure(model="formula", scale=None, long_prob=None, long_threshold=None,
              long_median=None, long_sigma=None, config_path=None):
    """Activate a duration model for subsequent tools.sample_dur calls.

    Returns the active dict.  Calling with model="formula" and no other
    override resets the layer so tools.py uses its legacy v2 model.
    """
    global _ACTIVE
    _ACTIVE = build_act(model=model, scale=scale, long_prob=long_prob,
                        long_threshold=long_threshold, long_median=long_median,
                        long_sigma=long_sigma, config_path=config_path)
    return _ACTIVE


def reset():
    global _ACTIVE
    _ACTIVE = None


def active():
    return _ACTIVE


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _lognormal(rnd, median, sigma, lo, hi):
    med = _clamp(median, lo, hi)
    return _clamp(med * math.exp(rnd.gauss(0.0, sigma)), lo, hi)


def _short_value(median_map, name, rnd, sigma, cap):
    med = float(median_map.get(name, median_map.get("default", 0.3)))
    return _clamp(med * math.exp(rnd.gauss(0.0, sigma)), 0.02, cap)


def _mixed_value(preset, name, rnd):
    tables = preset.get("families", {})
    cap = float(preset.get("cap", 240.0))
    if name in tables:
        q = tables[name]["q"]
        qmap = {float(k): float(v) for k, v in q.items()}
        keys = sorted(qmap)
        u = rnd.random()
        if u <= keys[0]:
            v = qmap[keys[0]]
        elif u >= keys[-1]:
            v = qmap[keys[-1]]
        else:
            v = qmap[keys[-1]]
            for a, b in zip(keys, keys[1:]):
                if u <= b:
                    va = max(qmap[a], 1e-4)
                    vb = max(qmap[b], 1e-4)
                    f = (u - a) / (b - a)
                    v = math.exp(math.log(va) + f * (math.log(vb) - math.log(va)))
                    break
        return _clamp(v, 0.01, cap)
    fb = preset.get("fallback", {}).get(name)
    if fb:
        med = float(fb.get("median", 0.15))
        sg = float(fb.get("sigma", 0.5))
        c = float(fb.get("cap", cap))
        return _clamp(med * math.exp(rnd.gauss(0.0, sg)), 0.01, c)
    return _clamp(0.15 * math.exp(rnd.gauss(0.0, 0.8)), 0.01, 5.0)


def _j1v3_value(preset, name, rnd):
    """Uniform draw from the stored empirical reference sample for one family."""
    fam = preset.get("families", {}).get(name)
    if not fam:
        return None
    vals = fam.get("values") or []
    if not vals:
        return None
    cap = float(preset.get("cap", 240.0))
    return _clamp(float(vals[min(len(vals) - 1, int(rnd.random() * len(vals)))]), 0.01, cap)


def long_value(act, rnd):
    return _lognormal(rnd, act["long_median"], act["long_sigma"],
                      max(act["long_threshold"], 0.01), max(act["long_cap"], act["long_threshold"]))


def plan_long(rnd, n, act=None):
    """Long-tool quota for the ``heavy`` model: k=floor(p*n)+Bernoulli(p*n-floor) long slots.

    Returns a shuffled list of booleans (length n) or None when the model
    does not control the share with a fixed probability.
    """
    act = _ACTIVE if act is None else act
    if act is None or act["model"] != "heavy" or act.get("long_prob") is None or n <= 0:
        return None
    p = float(act["long_prob"])
    raw = p * n
    k = int(raw)
    if rnd.random() < (raw - k):
        k += 1
    k = max(0, min(n, k))
    plan = [True] * k + [False] * (n - k)
    rnd.shuffle(plan)
    return plan


def _content_factor(name, args):
    """Bounded duration multiplier from validated tool arguments.

    Empty/default args return 1.0 so legacy distributions are unchanged; a
    larger/smaller request moves the sampled duration monotonically within a
    documented cap (the shape of J1: longer outputs take longer).
    """
    a = args if isinstance(args, dict) else {}
    try:
        if name == "view_file":
            start = int(a.get("start") or 1)
            end = int(a.get("end") or (start + 39))
            span = max(1, min(480, end - start + 1))
            return max(0.5, min(4.0, (span / 40.0) ** 0.4))
        if name == "grep":
            pat = str(a.get("pattern") or "")
            return max(0.8, min(2.5, 1.0 + 0.015 * max(0, len(pat) - 8)))
        if name == "edit_file":
            lines = max(1, len(str(a.get("new") or "").splitlines()))
            return max(0.6, min(2.5, (lines / 20.0) ** 0.3))
        if name == "run_pytest":
            s = str(a.get("args") or "").strip()
            if any(k in s for k in ("e2e", "integration", "slow")):
                return 4.0
            if s in ("tests/", "-q tests/", "-q tests"):
                return 1.8
            if "::" in s:
                return 0.6
            return 1.0
        if name == "run_build":
            t = str(a.get("target") or "")
            if "--full" in t:
                return 3.0
            mods = max(1, len([x for x in t.split() if not x.startswith("-")]))
            return max(1.0, min(2.5, mods ** 0.5))
        if name == "batch_script":
            n = max(1, len(a.get("commands") or []))
            return max(0.7, min(3.0, (n / 3.0) ** 0.3))
    except (TypeError, ValueError):
        return 1.0
    return 1.0


def sample_with(act, name, args, rnd, force_long=None):
    """Draw a duration for an explicit act dict (None / formula -> None)."""
    if act is None or act["model"] == "formula":
        return None
    model = act["model"]
    p = act["long_prob"]
    if model == "heavy":
        p = float(act["preset"].get("long_prob", 0.55)) if p is None else p
        if force_long is True or (force_long is None and rnd.random() < p):
            d = long_value(act, rnd)
        else:
            short = act["preset"]
            d = _short_value(short.get("short_median", {}), name, rnd,
                             float(short.get("short_sigma", 0.5)), float(short.get("short_cap", 8.0)))
            d *= _content_factor(name, args)
    elif model == "short":
        if force_long is True or (force_long is None and p is not None and rnd.random() < p):
            d = long_value(act, rnd)
        else:
            short = act["preset"]
            d = _short_value(short.get("median", {}), name, rnd,
                             float(short.get("sigma", 0.5)), float(short.get("cap", 8.0)))
            d *= _content_factor(name, args)
    elif model == "mixed":
        if force_long is True or (force_long is None and p is not None and rnd.random() < p):
            d = long_value(act, rnd)
        else:
            d = _mixed_value(act["preset"], name, rnd) * _content_factor(name, args)
    elif model == "j1v3":
        d = _j1v3_value(act["preset"], name, rnd)
        if d is None:
            d = 0.15 * math.exp(rnd.gauss(0.0, 0.8))
    else:
        d = 0.5
    return max(0.01, d * act["scale"])


def sample(name, args, rnd, force_long=None):
    """Draw a duration for the active model or return None for legacy formula."""
    return sample_with(_ACTIVE, name, args, rnd, force_long=force_long)
