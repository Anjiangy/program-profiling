"""M2 在线预测器：加载 pred_model_v2.pkl，维护 per-program 同工具历史。"""
import json, math, os
import numpy as np, joblib

_TOOLS = None
_MODEL = None


def _load(path="pred_model_v2.pkl"):
    global _TOOLS, _MODEL
    if _MODEL is None:
        d = joblib.load(path)
        _MODEL, _TOOLS = d["model"], d["tools"]
    return _MODEL, _TOOLS


def _scale(tool, args):
    a = args or {}
    if tool == "view_file":
        return float(a.get("end", 0)) - float(a.get("start", 1)) + 1.0
    if tool == "edit_file":
        return float(len(str(a.get("new", "")))) + 1.0
    if tool == "run_pytest":
        s = str(a.get("args", ""))
        return 3.0 * ("e2e" in s) + 1.0 * ("tests/" in s and "::" not in s) + 0.5 * ("-k" in s) + 1.0
    if tool == "run_build":
        return 2.0 if a.get("target") == "all" else 1.0
    if tool == "batch_script":
        return float(len(a.get("commands") or []))
    return 1.0


class Predictor:
    def __init__(self, path="pred_model_v2.pkl"):
        self.model, self.tools = _load(path)
        self.hist = {}

    def predict(self, tool, args, ctx, step):
        h = self.hist.setdefault(tool, [])
        if not h:
            return None
        hmed = math.log1p(float(np.median(h))) if h else 0.0
        x = [1.0 if tool == k else 0.0 for k in self.tools] + [
            math.log1p(_scale(tool, args)), math.log1p(ctx), float(step), hmed, min(len(h), 50) / 50.0]
        y = float(self.model.predict(np.array([x]))[0])
        return math.exp(y)

    def observe(self, tool, dur):
        self.hist.setdefault(tool, []).append(max(float(dur), 1e-3))