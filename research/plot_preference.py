"""Reproduce preference curves and strict across-seed intervals from Yu's summary."""
import csv,sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
rows=list(csv.DictReader(open(sys.argv[1],newline="")))
cells={(r["model"],r["scenario"],int(r["train_seed"])):(float(r["mean"]),float(r["cvar_20"])) for r in rows}
models=["qrdqn","qrcvar","qrsrm"]; scenarios=["normal","high_vol","jump"]
assert len(rows)==len(cells)==27
assert set(cells)=={(m,s,k) for m in models for s in scenarios for k in (1,2,3)}
x=np.linspace(0,1,101)
fig,axes=plt.subplots(1,3,figsize=(11,3.5),sharey=True)
for s,ax in zip(scenarios,axes):
    for m in models:
        a,b=np.mean([cells[m,s,k] for k in (1,2,3)],axis=0)
        ax.plot(x,(1-x)*a+x*b,label=m)
    ax.axvline(.5,ls=":",color="gray");ax.set_title(s);ax.set_xlabel("CVaR20 weight")
axes[0].set_ylabel("Mean score");axes[-1].legend();fig.tight_layout()
fig.savefig("preference_curves.png",dpi=220)
fig,ax=plt.subplots(figsize=(8,3))
for i,s in enumerate(scenarios):
    lo,hi=0.,1.;possible=True
    for k in (1,2,3):
        a,b=cells["qrsrm",s,k]
        for m in models[:2]:
            c,d=cells[m,s,k];intercept=a-c;slope=b-d-intercept
            if slope>0:lo=max(lo,-intercept/slope)
            elif slope<0:hi=min(hi,-intercept/slope)
            elif intercept<=0:possible=False
    if possible and lo<hi:
        ax.hlines(i,lo,hi,lw=10);ax.scatter([lo,hi],[i,i],facecolors="white",edgecolors="black",zorder=3)
        print(s,lo,hi)
    else:ax.text(.5,i,"No common interval",ha="center");print(s,None)
ax.set(yticks=range(3),yticklabels=scenarios,xlim=(0,1),ylim=(-.5,2.5),xlabel="CVaR20 weight");ax.axvline(.5,ls=":",color="gray");fig.tight_layout();fig.savefig("preference_intervals.png",dpi=220)
