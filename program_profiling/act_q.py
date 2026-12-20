"""Duration-quantile model for loop.py (harness side).

The artifact only predicts durations.  It contains NO t_park and no
long/short label: control/ turns q10/q50/q90 into P(dur >= t_park).
"""
import math, os, pickle
_P = None

def load(path=None):
    global _P
    if _P is None:
        cands = []
        if path:
            cands.append(path)
        if os.environ.get("ACT_Q_MODEL"):
            cands.append(os.environ["ACT_Q_MODEL"])
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        cands += [os.path.join(root, "dur_q_harness.pkl"),
                  os.path.join(root, "dur_q_j1.pkl"),
                  os.path.join(root, "dur_q_mix.pkl")]
        for p in cands:
            try:
                _P = pickle.load(open(p, "rb"))
                break
            except Exception:
                continue
        if _P is None:
            _P = False
    return _P or None

def q(tool, cmd, hist, hist_all, ctx, ncmd=1, eta_cls=None):
    d = load()
    if not d:
        return None
    try:
        from acting_pred import feats
        x = feats(tool, cmd, hist, hist_all, ctx, ncmd, eta_cls)
        return {k: math.exp(float(m.predict([x])[0])) for k, m in d["q"].items()}
    except Exception:
        return None

def ver():
    d = load()
    return (d or {}).get("ver", "none")
