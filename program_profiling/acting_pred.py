"""Harness-side duration features (no t_park, no park decision).

The harness predicts *how long* a tool call takes and reports q10/q50/q90.
It must not know t_park: that is the control plane's threshold
(control/policy.json).  The old `t_park` feature and `p_long` head are gone.
"""
import json, math, os, pickle

FAMILIES = ["view_file", "grep", "edit_file", "run_pytest", "run_build", "batch_script", "other"]
ALPHA = 0.5
VERSION = "dur-feats-v2"


def family(tool, cmd=""):
    t = (tool or "") + " " + (cmd or "")
    if "pytest" in t: return "run_pytest"
    if "build" in t or "make" in t: return "run_build"
    if tool == "view_file" or t.startswith("cat"): return "view_file"
    if tool == "grep" or "grep" in t: return "grep"
    if tool == "edit_file": return "edit_file"
    if tool == "batch_script": return "batch_script"
    return "other"


def ewma(hist):
    if not hist: return 0.0
    v = hist[0]
    for x in hist[1:]:
        v = ALPHA * x + (1 - ALPHA) * v
    return v


def feats(tool, cmd, hist, hist_all, ctx_tokens, ncmd=1, eta_cls=None):
    fam = family(tool, cmd)
    f = [1.0 if fam == k else 0.0 for k in FAMILIES]
    f += [math.log1p(max(len(cmd or ""), 0)), math.log1p(max(int(ncmd), 1)),
          math.log1p(ewma(hist[-3:]) if hist else 0.0),
          math.log1p(hist[-1]) if hist else 0.0,
          math.log1p(sorted(hist)[len(hist) // 2]) if hist else 0.0,
          math.log1p(len(hist)),
          math.log1p(max(ctx_tokens, 0))]
    low_cmd = (cmd or "").lower()
    f += [1.0 if eta_cls == "long" else 0.0, 1.0 if eta_cls == "short" else 0.0,
          1.0 if ("e2e" in low_cmd or " -k " in low_cmd) else 0.0]
    return f


class ActingPredictor:
    def __init__(self, model=None, med=None, q=(None, None), ver=VERSION, clf=None):
        self.model, self.med, self.q, self.ver, self.clf = model, med or {}, q, ver, clf

    def predict(self, tool, cmd, hist, hist_all, ctx_tokens, ncmd=1, eta_cls=None):
        x = feats(tool, cmd, hist, hist_all, ctx_tokens, ncmd, eta_cls)
        fam = family(tool, cmd)
        if self.model is not None:
            try:
                p50 = float(self.model.predict([x])[0])
            except Exception:
                p50 = math.log(max(self.med.get(fam, 1.0), 0.05))
        else:
            p50 = math.log(max(self.med.get(fam, 1.0), 0.05))
        lo, hi = (self.q[0], self.q[1]) if self.q[0] is not None else (0.7, 1.4)
        p10, p50r, p90 = p50 + lo, p50, p50 + hi
        return {"p10": round(math.exp(p10), 3), "p50": round(math.exp(p50r), 3),
                "p90": round(math.exp(p90), 3)}

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump({"model": self.model, "med": self.med, "q": self.q, "ver": self.ver, "clf": self.clf}, fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return cls(d["model"], d["med"], d["q"], d.get("ver", VERSION), d.get("clf"))


def char_stats(path, transfer_s=0.7, margin=0.3):
    """从 events.jsonl 汇总每 program 的时长事实（不再推断 t_park）。"""
    ctx, tools, preds = {}, {}, {}
    for ln in open(path, encoding="utf-8"):
        try: e = json.loads(ln)
        except Exception: continue
        pid = e.get("pid") or e.get("program_id")
        if not pid: continue
        if (e.get("type") or e.get("kind")) == "eta_pre":
            ctx[pid] = int(e.get("ctx_tokens") or ctx.get(pid, 0))
            preds.setdefault(pid, []).append(float(e.get("eta_q50") or e.get("eta_s") or 0))
        elif (e.get("type") or e.get("kind")) == "tool":
            tools.setdefault(pid, []).append(float(e.get("dur_model_s") or 0))
    out = []
    for pid, ds in tools.items():
        ds2 = sorted(ds); n = len(ds2)
        pl = preds.get(pid, [])
        out.append({"pid": pid, "n_tools": n, "ctx": ctx.get(pid, 0),
                    "act_total": round(sum(ds2), 2), "act_med": round(ds2[n // 2], 3),
                    "act_p90": round(ds2[min(n - 1, int(0.9 * n))], 3),
                    "p_long_max": round(max(pl), 3) if pl else 0.0})
    return out
