"""Aggregate canonical per-seed output; accepts exactly the primary 27 cells."""
import csv
import statistics as st
import math
import sys
from collections import defaultdict
from analyze_results import MODELS, SCENARIOS

METRICS=("mean","cvar20","cvar05","loss_probability","mean_cvar","delta_mean","delta_cvar20","delta_mean_cvar")
def aggregate(rows):
    groups=defaultdict(dict)
    for r in rows:
        m,s,k=r["model"],r["scenario"],str(r["train_seed"])
        if m not in MODELS or s not in SCENARIOS or k not in {"1","2","3"} or k in groups[m,s]:
            raise ValueError("unexpected or duplicate cell")
        v={x:float(r[x]) for x in METRICS}
        if not all(map(math.isfinite,v.values())): raise ValueError("nonfinite metric")
        groups[m,s][k]=v
    if set(groups)!={(m,s) for m in MODELS for s in SCENARIOS}: raise ValueError("missing group")
    out=[]
    for (m,s),g in sorted(groups.items()):
        if set(g)!={"1","2","3"}: raise ValueError("missing seed")
        r=dict(model=m,scenario=s,n_seeds=3)
        for x in METRICS:
            v=[g[k][x] for k in ("1","2","3")]
            r[x+"_mean"]=st.mean(v)
            r[x+"_sd"]=st.stdev(v)
        out.append(r)
    return out
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f: out=aggregate(csv.DictReader(f))
    with open(sys.argv[2],"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
