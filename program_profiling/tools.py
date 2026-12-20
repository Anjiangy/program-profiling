import math, random

TOOLS = {
 "view_file":   "read a file. args: {path, start?, end?}",
 "grep":        "search text. args: {pattern, path, max_hits?}",
 "edit_file":   "replace a string in a file. args: {path, old, new}",
 "run_pytest":  "run pytest. args: {args}  e.g. '-q tests/test_api.py::test_retry' | '-q tests/' | '-q -k e2e'",
 "run_build":   "build/compile. args: {target}",
 "batch_script":"run several shell commands at once. args: {commands:[..]} (each string)",
}
ETA_CLASSES = ["short", "mid", "long"]


def eta_class(seconds):
    return "short" if seconds < 2 else ("mid" if seconds < 30 else "long")


def _as_int(v, name, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError("%s must be a number" % name)
    i = int(str(v).strip()) if isinstance(v, str) else int(v)
    if lo is not None and i < lo:
        raise ValueError("%s < %d" % (name, lo))
    if hi is not None and i > hi:
        raise ValueError("%s > %d" % (name, hi))
    return i


def validate_args(name, a):
    """Type-check and normalise args; never raises. Returns (clean_args, err)."""
    try:
        if not isinstance(a, dict):
            return None, "args is not an object"
        d = dict(a)
        if name == "view_file":
            if not isinstance(d.get("path"), str) or not d["path"].strip():
                return None, "path must be a non-empty string"
            if "start" in d:
                d["start"] = _as_int(d["start"], "start", 1)
            if "end" in d:
                d["end"] = _as_int(d["end"], "end", 1)
            if d.get("start") and d.get("end") and d["end"] < d["start"]:
                return None, "end < start"
        elif name == "grep":
            if not isinstance(d.get("pattern"), str) or not d["pattern"]:
                return None, "pattern must be a non-empty string"
            if not isinstance(d.get("path"), str) or not d["path"]:
                d["path"] = "."
            if "max_hits" in d:
                d["max_hits"] = _as_int(d["max_hits"], "max_hits", 1, 10000)
        elif name == "edit_file":
            for k in ("path", "old", "new"):
                if not isinstance(d.get(k), str):
                    return None, "%s must be a string" % k
        elif name == "run_pytest":
            if not isinstance(d.get("args"), str):
                return None, "args must be a string"
        elif name == "run_build":
            if not isinstance(d.get("target"), str) or not d["target"].strip():
                return None, "target must be a non-empty string"
        elif name == "batch_script":
            cmds = d.get("commands")
            if not isinstance(cmds, list) or not cmds or not all(isinstance(c, str) and c.strip() for c in cmds):
                return None, "commands must be a non-empty list of strings"
            if len(cmds) > 50:
                return None, "too many commands"
        return d, None
    except ValueError as e:
        return None, str(e)
    except Exception as e:
        return None, "validate: %s" % str(e)[:80]


# ---- calibrated cost model (v2): wider dynamic range so `long` is not rare ----
def sample_dur(name, a, rnd=None, force_long=None, act=None):
    rnd = rnd or random.Random()
    a = a or {}
    try:
        import tool_time as _tt
    except Exception:  # package import style
        try:
            from program_profiling import tool_time as _tt
        except Exception:
            _tt = None
    if _tt is not None:
        if act is not None:
            if act.get("model") not in (None, "", "formula"):
                return _tt.sample_with(act, name, a, rnd, force_long=force_long)
        else:
            _act = _tt.active()
            if _act is not None and _act.get("model") not in (None, "", "formula"):
                return _tt.sample(name, a, rnd, force_long=force_long)
    if name == "run_pytest":
        s = (a.get("args") or "").strip()
        n = max(1, len([x for x in s.split() if not x.startswith("-")]))
        base = 0.3 + 0.08 * n
        if "::" in s:
            base *= 0.3
        if s in ("tests/", "-q tests/", "-q tests"):
            base = 4.0 + 0.9 * n
        if any(k in s for k in ("e2e", "integration", "slow")):
            base = max(base, 60.0) + 180.0
    elif name == "grep":
        pat = a.get("pattern") or ""
        base = 0.1 + 3e-4 * (len(pat) * 2000) + (0.5 if (a.get("path") or "").rstrip("/").count("/") > 2 else 0.05)
    elif name == "view_file":
        start = int(a.get("start") or 1)
        end = int(a.get("end") or (start + 39))
        n = max(1, min(480, end - start + 1))
        base = 0.05 + 0.002 * n
    elif name == "edit_file":
        n = len(((a.get("new") or "")).splitlines())
        base = 0.05 + 0.01 * max(1, n)
    elif name == "run_build":
        mods = max(1, len([x for x in (a.get("target") or "").split() if not x.startswith("-")]))
        base = 8.0 + 1.5 * mods
        if "--full" in (a.get("target") or ""):
            base += 120.0
    elif name == "batch_script":
        n = len(a.get("commands") or [])
        base = 0.05 * n + sum(rnd.uniform(0.3, 2.0) for _ in range(max(1, n)))
    else:
        base = 0.5
    d = max(0.05, base * rnd.lognormvariate(0.0, 0.35))
    if _tt is not None:
        _act = _tt.active()
        if act is not None:
            _act = act
        if _act is not None:
            if force_long is True:
                d = _tt.long_value(_act, rnd)
            elif force_long is None and _act.get("long_prob") is not None and rnd.random() < _act["long_prob"]:
                d = _tt.long_value(_act, rnd)
            d *= float(_act.get("scale", 1.0))
    return max(0.01, d)
