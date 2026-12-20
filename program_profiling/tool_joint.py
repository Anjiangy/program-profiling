"""Joint sampler for fake-tool duration, output length and failure type.

The sampler conditions on tool family and interaction phase.  It is deliberately
small and deterministic: callers pass a ``random.Random`` instance and the
already-sampled duration (so the duration remains driven by ``tool_time`` /
``tools.sample_dur`` and this module only adds the correlated output length and
failure draw).  The constants are synthetic priors, not measured J1 values; the
evaluation report must label them as such.

    outcome = sample_outcome("run_pytest", "late", rnd, duration_s=8.2)
    # -> {"model": "tool-joint/v1", "phase": "late", "output_chars": ...,
    #     "failure_kind": None, ...}
"""
import math
import random

JOINT_MODEL = "tool-joint/v1"

PHASES = ("early", "middle", "late")

# Synthetic priors.  output_chars is lognormal around mu + beta*log(duration+0.05)
# with phase shifts; timeouts/tool errors are rare and concentrated in late
# phases.  test_failed only applies to run_pytest/run_build and is applied only
# when the stateful fake workspace itself did not already fail.
_PRIORS = {
    "view_file": {"mu": 7.4, "sigma": 0.35, "beta": 0.08,
                  "timeout": 0.000, "tool_error": 0.0005, "test_failed": 0.0},
    "grep": {"mu": 6.4, "sigma": 0.45, "beta": 0.10,
             "timeout": 0.000, "tool_error": 0.0010, "test_failed": 0.0},
    "edit_file": {"mu": 6.1, "sigma": 0.40, "beta": 0.05,
                  "timeout": 0.000, "tool_error": 0.0010, "test_failed": 0.0},
    "run_pytest": {"mu": 7.6, "sigma": 0.55, "beta": 0.25,
                   "timeout": 0.0005, "tool_error": 0.0010, "test_failed": 0.005},
    "run_build": {"mu": 7.4, "sigma": 0.50, "beta": 0.25,
                  "timeout": 0.0010, "tool_error": 0.0010, "test_failed": 0.003},
    "batch_script": {"mu": 6.9, "sigma": 0.55, "beta": 0.20,
                     "timeout": 0.0005, "tool_error": 0.0020, "test_failed": 0.0},
}

_PHASE_SHIFT = {"early": -0.10, "middle": 0.0, "late": 0.12}
_PHASE_FAIL = {"early": 0.5, "middle": 1.0, "late": 1.35}


def phase_for(step, n_tool=0):
    """Map an interaction index to early/middle/late.

    ``step`` is the trajectory step (request/turn index) and ``n_tool`` is the
    number of tool calls already completed.  Both contribute to the interaction
    position so a 0-step/many-tool or many-step/0-tool trajectory is not forced
    into the same phase bucket.
    """
    try:
        step = int(step)
    except (TypeError, ValueError):
        step = 0
    try:
        n_tool = int(n_tool)
    except (TypeError, ValueError):
        n_tool = 0
    position = max(0, step) + max(0, n_tool)
    if position < 2:
        return "early"
    if position < 4:
        return "middle"
    return "late"


def sample_outcome(family, phase, rnd=None, duration_s=1.0):
    """Draw output length and failure type conditioned on family and phase."""
    if rnd is None:
        rnd = random.Random("%s|%s" % (family, phase))
    prior = _PRIORS.get(family, {"mu": 6.5, "sigma": 0.45, "beta": 0.10,
                                 "timeout": 0.0, "tool_error": 0.001,
                                 "test_failed": 0.0})
    try:
        dur = max(0.0, float(duration_s or 0.0))
    except (TypeError, ValueError):
        dur = 0.0
    phase = phase if phase in PHASES else "middle"

    # Output length: lognormal correlated with the already-sampled duration.
    z = rnd.normalvariate(0.0, 1.0)
    log_chars = (prior["mu"] + _PHASE_SHIFT[phase]
                 + prior["beta"] * math.log(dur + 0.05)
                 + prior["sigma"] * z)
    output_chars = int(max(16, min(60000, round(math.exp(log_chars)))))

    # Failure type: one uniform draw selects among none/timeout/tool_error/
    # test_failed (the last only exists for pytest/build families).
    fail_factor = _PHASE_FAIL[phase]
    p_timeout = prior["timeout"] * fail_factor
    p_tool = prior["tool_error"] * fail_factor
    p_test = prior["test_failed"] * fail_factor
    u = rnd.random()
    failure_kind = None
    if u < p_timeout:
        failure_kind = "timeout"
    elif u < p_timeout + p_tool:
        failure_kind = "tool_error"
    elif u < p_timeout + p_tool + p_test:
        failure_kind = "test_failed"
    return {
        "model": JOINT_MODEL,
        "phase": phase,
        "duration_s": round(dur, 4),
        "output_chars": output_chars,
        "failure_kind": failure_kind,
        "failure_probs": {
            "timeout": round(p_timeout, 6),
            "tool_error": round(p_tool, 6),
            "test_failed": round(p_test, 6),
        },
        "draw_u": round(u, 6),
    }


def resize_output(text, target_chars):
    """Adjust a fake tool output to approximately target_chars without losing
    its leading format markers or trailing exit status line."""
    text = str(text if text is not None else "")
    try:
        target = int(target_chars)
    except (TypeError, ValueError):
        return text
    target = max(16, min(60000, target))
    if len(text) == target:
        return text
    if len(text) > target:
        tail = ""
        marker = "\n[exit "
        idx = text.rfind(marker)
        if idx >= 0:
            tail = text[idx:]
        keep = max(1, target - len(tail) - 24)
        return text[:keep] + "\n...[truncated]\n" + tail
    pad_needed = target - len(text)
    if pad_needed <= 0:
        return text
    lines = []
    i = 0
    while sum(len(x) for x in lines) + len(text) < target:
        lines.append("\n# simulated-row-%03d" % (i % 997))
        i += 1
        if i > 10000:
            break
    out = text + "".join(lines)
    return out[:target]
