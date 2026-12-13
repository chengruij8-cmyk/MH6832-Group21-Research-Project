"""Validate matched evaluation CSV and summarize per training seed."""
import argparse
import csv
import math
from collections import defaultdict
from risk_metrics import summarize

MODELS = {"qrdqn", "qrcvar", "qrsrm"}
SCENARIOS = {"normal", "high_volatility", "jump"}

def analyze(rows):
    cells = defaultdict(dict)
    for r in rows:
        model, seed, scenario, episode = (r[k] for k in ("model","train_seed","scenario","episode_id"))
        if model not in MODELS or scenario not in SCENARIOS or not seed or not episode:
            raise ValueError("invalid cell identifier")
        value = float(r["discounted_reward"])
        cell = cells[model,seed,scenario]
        if episode in cell or not math.isfinite(value):
            raise ValueError("duplicate episode or nonfinite reward")
        cell[episode] = value
    if not cells:
        raise ValueError("empty input")
    seeds = sorted({k[1] for k in cells})
    for seed in seeds:
        keys = [(m,seed,s) for m in sorted(MODELS) for s in sorted(SCENARIOS)]
        if any(k not in cells for k in keys):
            raise ValueError("missing model/scenario cell")
        if any(set(cells[k]) != set(cells[keys[0]]) for k in keys):
            raise ValueError("unmatched episode IDs")
    metrics = {k:summarize(v.values()) for k,v in cells.items()}
    out = []
    for (m,seed,s),v in sorted(metrics.items()):
        baseline = metrics[m,seed,"normal"]
        out.append(dict(model=m,train_seed=seed,scenario=s,**v,
                        delta_mean=v["mean"]-baseline["mean"],
                        delta_cvar20=v["cvar20"]-baseline["cvar20"],
                        delta_mean_cvar=v["mean_cvar"]-baseline["mean_cvar"]))
    return out

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input_csv")
    p.add_argument("output_csv")
    args=p.parse_args()
    with open(args.input_csv,newline="") as f:
        rows=analyze(csv.DictReader(f))
    with open(args.output_csv,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
