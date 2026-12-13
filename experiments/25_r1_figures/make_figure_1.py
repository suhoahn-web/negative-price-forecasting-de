"""Figure 1: day-ahead timeline for delivery day D (manuscript R1).

Run from anywhere: python experiments/25_r1_figures/make_figure_1.py
Reads from data/raw and outputs/tables, writes to outputs/figures.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
 "axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":600,"savefig.bbox":"tight"})
GREY,DARK,MID="0.75","0.15","0.45"
# ---- Fig 1
fig,ax=plt.subplots(figsize=(7.0,2.3)); ax.axhline(0,color=DARK,lw=1)
ev=[(-27,"D\u22122 12:00\nauction for D\u22121 clears;\nD\u22121 prices public","up",DARK),
    (-11.5,"D\u22121 by 10:00\nload forecast for D\n(legal deadline)","up",DARK),
    (-19,"D\u22121 08:00\u201309:00\ninformation state of TSO wind\nand solar forecast (not yet public)","down",DARK),
    (0,"D\u22121 12:00\nGATE CLOSURE\nfor day D","up",DARK),
    (5,"D\u22121 12:42\nprices for D\npublished","down",MID),
    (13,"D\u22121 18:00\nTSO wind and solar\nforecast published","up",MID),
    (23,"day D\ndelivery; realised\ngeneration known","down",MID)]
for x,l,pos,col in ev:
    hollow="not yet public" in l
    ax.plot([x],[0],"o",color=col,mfc="white" if hollow else col,ms=6 if x==0 else 4.5,zorder=3)
    va,y=("bottom",0.12) if pos=="up" else ("top",-0.12)
    ax.annotate(l,(x,y),ha="center",va=va,fontsize=6.5,color=col,bbox=dict(fc="white",ec="none",pad=1.5) if x==0 else None,zorder=5)
ax.axvspan(-35,0,color=GREY,alpha=.45,lw=0); ax.axvline(0,color=DARK,lw=1.2,ls="--")
ax.annotate("public at gate closure: prices to D\u22121, load forecast",(-17.5,-0.56),ha="center",fontsize=7,color=DARK)
ax.annotate("not available at gate closure",(21,0.5),ha="center",fontsize=7,color=MID)
ax.set_xlim(-35,29); ax.set_ylim(-0.62,0.6); ax.set_yticks([]); ax.set_xticks([])
ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
fig.savefig(OUT / "Figure_1_timeline.png"); plt.close(fig)
