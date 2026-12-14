"""Validate Wang's primary evaluation CSV and compute fixed-policy preference intervals."""
import csv, math, sys
from collections import defaultdict
MODELS={"qrdqn","qrcvar","qrsrm"}
SCENARIOS={"normal","high_vol","jump"}
def analyze(rows):
    cells={}
    for r in rows:
        if r["smoke_test"].lower()!="false" or r["is_primary_27"].lower()!="true": raise ValueError("non-primary row")
        m,s,k=r["algorithm"],r["scenario"],int(r["seed"])
        key=m,s,k
        if m not in MODELS or s not in SCENARIOS or k not in (1,2,3) or key in cells: raise ValueError("invalid or duplicate cell")
        if int(r["episodes"])!=10000 or int(r["eval_seed"])!=42 or int(r["train_steps"])!=500000: raise ValueError("protocol mismatch")
        expected={"normal":(1,0,0),"high_vol":(2,0,0),"jump":(1,.05,-3)}[s]
        if any(not math.isclose(float(r[f]),v,abs_tol=1e-9) for f,v in zip(("sigma","jump_prob","jump_eta0_mult"),expected)): raise ValueError("scenario mismatch")
        a,b,c=map(float,(r["mean"],r["cvar_20"],r["common_score"]))
        if not all(map(math.isfinite,(a,b,c))) or b>a+1e-9 or not math.isclose(c,(a+b)/2,abs_tol=1e-8): raise ValueError("metric mismatch")
        cells[key]=(a,b)
    if set(cells)!={(m,s,k) for m in MODELS for s in SCENARIOS for k in (1,2,3)}: raise ValueError("incomplete 27 cells")
    out=[]
    for s in sorted(SCENARIOS):
        bounds=[]
        for k in (1,2,3):
            a,b=cells["qrsrm",s,k]; lo,hi=0.,1.; feasible=True
            for m in ("qrdqn","qrcvar"):
                x,y=cells[m,s,k]; d=a-x; slope=(b-y)-d
                if abs(slope)<1e-12:
                    if d<=0: feasible=False
                elif slope>0: lo=max(lo,-d/slope)
                else: hi=min(hi,-d/slope)
            if not feasible or lo>=hi: bounds.append(None)
            else: bounds.append((lo,hi))
        common=None if any(v is None for v in bounds) else (max(v[0] for v in bounds),min(v[1] for v in bounds))
        if common and common[0]>=common[1]: common=None
        out.append((s,bounds,common))
    return out
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        for row in analyze(csv.DictReader(f)): print(row)
