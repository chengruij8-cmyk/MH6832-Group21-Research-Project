"""Recompute the report's aggregate values and strict seed-wise preference bounds."""
import csv
from pathlib import Path
from statistics import mean
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
ap=argparse.ArgumentParser()
ap.add_argument("--csv",default="part4_per_seed_summary.csv")
args=ap.parse_args()
rows=list(csv.DictReader(open(args.csv,newline="")))
assert len(rows)==27
assert len({(r["model"],r["train_seed"],r["scenario"]) for r in rows})==27
assert all(int(r["episodes"])==10000 for r in rows)
d={(r["scenario"],int(r["train_seed"]),r["model"]):r for r in rows}
scenarios=[("normal","Normal"),("high_vol","High volatility"),("jump","Negative jump")]
models=[("qrdqn","QR-DQN"),("qrcvar","QR-CVaR"),("qrsrm","QR-SRM")]
# Infer exact repository spelling of the model keys (only the supported three variants).
for model,name in models:
    assert model in {r["model"] for r in rows}, (model, {r["model"] for r in rows})
fields=["mean","cvar_20","cvar_05","common_score","loss_prob"]
bounds=[]
for scenario,label in scenarios:
    for model,name in models:
        vals=[mean(float(d[scenario,s,model][v]) for s in (1,2,3)) for v in fields]
        print(label,name,*(f"{v:.4f}" for v in vals[:4]),f"{100*vals[4]:.2f}%")
    lo,hi=0.,1.
    wins=0
    for seed in (1,2,3):
        r=d[scenario,seed,"qrsrm"]; ok=True
        for base in ("qrdqn","qrcvar"):
            b=d[scenario,seed,base]
            dm=float(r["mean"])-float(b["mean"])
            dc=float(r["cvar_20"])-float(b["cvar_20"])
            slope=dc-dm
            ok=ok and dm+.5*slope>0
            if slope>0:lo=max(lo,-dm/slope)
            elif slope<0:hi=min(hi,-dm/slope)
            elif dm<=0:lo,hi=1.,0.
        wins+=ok
    bounds.append((label,lo,hi,wins))
    print(f"{label}: ({lo:.6f}, {hi:.6f}), wins {wins}/3; {'nonempty' if lo<hi else 'EMPTY'}")
fig,ax=plt.subplots(figsize=(6.25,2.10))
fig.subplots_adjust(left=.17,right=.97,bottom=.24,top=.94)
for i,(label,lo,hi,wins) in enumerate(bounds):
    y=2-i
    if lo<hi:
        ax.plot([lo,hi],[y,y],color="#176b83",lw=5,solid_capstyle="butt")
        ax.scatter([lo,hi],[y,y],s=46,facecolor="white",edgecolor="#176b83",lw=1.8,zorder=4)
        ax.text((lo+hi)/2,y+.17,f"({lo:.4f}, {hi:.4f})",ha="center",fontsize=9,color="#174458")
    else:
        ax.text(.5,y,"Empty intersection",ha="center",va="center",fontsize=10,color="#a24935",bbox=dict(facecolor="white",edgecolor="none",pad=2))
ax.axvline(.5,color="#5c6470",ls="--",lw=1,zorder=0)
ax.set_yticks([2,1,0],["Normal","High volatility","Negative jump"],fontsize=9)
ax.set_xlim(0,1);ax.set_ylim(-.36,2.48);ax.xaxis.set_major_locator(MultipleLocator(.2))
ax.set_xlabel(r"Evaluation risk weight $\lambda$ (0 = mean; 1 = CVaR20)",fontsize=9)
ax.grid(axis="x",color="#e5e9ed",linewidth=.6);ax.set_axisbelow(True)
for s in ("top","right","left"):ax.spines[s].set_visible(False)
ax.tick_params(axis="y",length=0);ax.tick_params(axis="x",labelsize=9)
fig.savefig("preference_intervals.pdf")
fig.savefig("preference_intervals.png",dpi=220)
