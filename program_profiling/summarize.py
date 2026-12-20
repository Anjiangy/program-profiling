# -*- coding: utf-8 -*-
"""Summarize a life-flow events.jsonl into a per-program + overall JSON (B2)."""
import json, sys, statistics as st, collections


def main(path):
    ev = [json.loads(l) for l in open(path, encoding="utf-8")]
    per = collections.defaultdict(lambda: {"turns": 0, "act_s": 0.0, "hidden_s": 0.0,
                                           "w5": 0, "w15": 0,
                                           "eta": collections.Counter(), "tools": [], "out_len": [], "pause_s": 0.0, "wp5": 0, "wp15": 0})
    cur = {}
    for e in ev:
        pid = e.get("pid")
        if e["kind"] == "req_start":
            cur[pid] = e["t"]
        elif e["kind"] == "req_end" and pid in cur:
            per[pid]["hidden_s"] += max(0.0, e["t"] - cur.pop(pid))
        elif e.get("kind") == "pause":
            d = per[pid]
            f0 = float(e.get("from") or 0.0)
            t1 = e.get("to")
            dur = max(0.0, float(t1) - f0) if t1 is not None else 0.0
            d["pause_s"] += dur
            d["wp5"] += int(dur >= 5.0)
            d["wp15"] += int(dur >= 15.0)
        elif e["kind"] == "tool_end":
            d = per[pid]
            d["turns"] += 1
            dur = e.get("dur_model_s") or 0.0
            d["act_s"] += dur
            d["w5"] += int(dur >= 5.0)
            d["w15"] += int(dur >= 15.0)
            d["eta"][e["eta_true"]] += 1
            d["tools"].append(e.get("tool"))
            d["out_len"].append(e.get("out_len") or 0)
    out = {"events": path, "programs": {}}
    tot = {"turns": 0, "act_s": 0.0, "w5": 0, "w15": 0, "ps": 0.0, "wp5": 0, "wp15": 0}
    for pid, d in sorted(per.items()):
        out["programs"][pid] = {
            "turns": d["turns"],
            "act_total_s": round(d["act_s"], 2),
            "windows_ge_5s": d["w5"], "windows_ge_15s": d["w15"],
            "pause_total_s": round(d["pause_s"], 2),
            "pause_windows_ge_5s": d["wp5"], "pause_windows_ge_15s": d["wp15"],
            "eta_dist": dict(d["eta"]),
            "tool_counts": dict(collections.Counter(d["tools"])),
            "out_len_median": int(st.median(d["out_len"])) if d["out_len"] else 0,
        }
        tot["turns"] += d["turns"]; tot["act_s"] += d["act_s"]; tot["w5"] += d["w5"]; tot["w15"] += d["w15"]
        tot["ps"] += d["pause_s"]; tot["wp5"] += d["wp5"]; tot["wp15"] += d["wp15"]
    run = [e for e in ev if e["kind"] == "run"][0]
    out["run"] = {k: run.get(k) for k in ("programs", "turns", "seed", "l0", "growth", "inf_s", "time_scale", "load", "tool_mix")}
    out["totals"] = {"turns": tot["turns"], "act_total_s": round(tot["act_s"], 1),
                     "windows_ge_5s": tot["w5"], "windows_ge_15s": tot["w15"],
                     "pause_total_s": round(tot["ps"], 1),
                     "pause_windows_ge_5s": tot["wp5"], "pause_windows_ge_15s": tot["wp15"]}
    p = path.replace("events.jsonl", "summary.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(p, json.dumps(out["totals"]))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        main(f)