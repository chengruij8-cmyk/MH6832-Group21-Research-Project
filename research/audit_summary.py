"""Validate reported Part 4 summaries and adapt to seed_summary; not raw replay."""
import argparse
import csv
import math
from seed_summary import aggregate
from analyze_results import MODELS, SCENARIOS


def adapt(rows):
    cells = {}
    for r in rows:
        s = {"high_vol": "high_volatility"}.get(r["scenario"], r["scenario"])
        m, k = r["model"], str(r["train_seed"])
        key = m, s, k
        if m not in MODELS or s not in SCENARIOS or k not in {"1", "2", "3"} or key in cells:
            raise ValueError("unexpected or duplicate cell")
        if int(r["episodes"]) != 10000:
            raise ValueError("unexpected episode count")
        a, b, c, score, sd, loss = map(float, (r["mean"], r["cvar_20"], r["cvar_05"], r["common_score"], r["sd"], r["loss_prob"]))
        if not all(map(math.isfinite, (a,b,c,score,sd,loss))) or not c <= b <= a or sd < 0 or not 0 <= loss <= 1 or not math.isclose(score,(a+b)/2,abs_tol=1e-9):
            raise ValueError("inconsistent metric")
        cells[key] = dict(model=m, scenario=s, train_seed=k, mean=a, cvar20=b, cvar05=c, mean_cvar=score, loss_probability=loss)
    if set(cells) != {(m,s,k) for m in MODELS for s in SCENARIOS for k in ("1","2","3")}:
        raise ValueError("incomplete 27 cells")
    for (m,s,k),r in cells.items():
        base=cells[m,"normal",k]
        for field in ("mean","cvar20","mean_cvar"):
            r["delta_"+field]=r[field]-base[field]
    return list(cells.values())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_csv")
    p.add_argument("output_csv")
    args=p.parse_args()
    with open(args.input_csv,newline="") as f:
        out=aggregate(adapt(csv.DictReader(f)))
    with open(args.output_csv,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print("Validated 27 reported cells; wrote 9 summaries. No raw replay verified.")
