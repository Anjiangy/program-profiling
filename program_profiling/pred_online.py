"""Online duration predictor (pure stdlib). Supports kind=per_tool / linear / inter_linear."""
import json, math, os

TOOLS = ["view_file", "grep", "edit_file", "run_pytest", "run_build", "batch_script"]


def scale_of(t, a):
    a = a or {}
    if t == "view_file":
        return float(a.get("end", 0)) - float(a.get("start", 1)) + 1.0
    if t == "edit_file":
        return float(len(str(a.get("new", "")))) + 1.0
    if t == "run_pytest":
        s = str(a.get("args", ""))
        return 3.0 * ("e2e" in s) + 1.0 * ("tests/" in s and "::" not in s) + 0.5 * ("-k" in s) + 1.0
    if t == "run_build":
        return 2.0 if a.get("target") == "all" else 1.0
    if t == "batch_script":
        return float(len(a.get("commands") or []))
    return 1.0


def load(path=None):
    path = path or os.path.join(os.path.dirname(__file__), "pred_model.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _iv(m, p0):
    s = float(m.get("sigma", 1.0))
    return {"pred_s": round(p0, 3),
            "pred_lo": round(p0 * math.exp(-1.2816 * s), 4),
            "pred_hi": round(p0 * math.exp(1.2816 * s), 3)}


def predict(m, tool, args, ctx, step, hist_med=0.0, hist_n=0):
    if not m:
        return None
    k = m.get("kind")
    if k == "per_tool":
        base = float(m["tmed"].get(tool, 1.0))
        w = float(m.get("w_hist", 0.0))
        return _iv(m, (1 - w) * base + w * (hist_med or base))
    if k == "inter_linear":
        hmed = hist_med if hist_med else float(m["tmed"].get(tool, 1.0))
        raw = [math.log1p(scale_of(tool, args)), math.log1p(max(ctx, 0)),
               math.log1p(step), math.log1p(hmed)]
        cen = [r - mu for r, mu in zip(raw, m["mu"])]
        oh = [1.0 if tool == t else 0.0 for t in TOOLS]
        x = oh + cen + [a * b for a in oh for b in cen]
        y = sum(c * v for c, v in zip(m["coef"], x))
        return _iv(m, math.exp(y))
    if k == "linear":
        hmed = hist_med if hist_med else 0.0
        x = [1.0] + [1.0 if tool == t else 0.0 for t in TOOLS] + [
            math.log1p(scale_of(tool, args)), math.log1p(max(ctx, 0)), float(step),
            math.log1p(hmed), min(hist_n, 50) / 50.0]
        return _iv(m, math.exp(sum(c * v for c, v in zip(m["coef"], x))))
    return None