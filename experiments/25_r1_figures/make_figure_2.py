"""Figure 2: negative-price episodes, 2019-2025 (manuscript R1).

Run from anywhere: python experiments/25_r1_figures/make_figure_2.py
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
d=pd.read_parquet(ROOT / 'data' / 'raw' / 'price_de_lu.parquet'); print(d.columns.tolist(), d.index[:2], len(d))
p=d['price']; p=p[(p.index>=pd.Timestamp('2019-01-01',tz='Europe/Berlin'))&(p.index<pd.Timestamp('2026-01-01',tz='Europe/Berlin'))]; p=p.resample('1h').mean().dropna(); print(len(p))
def episodes(f):
    f=f.fillna(False).astype(bool); g=(f!=f.shift()).cumsum(); L=f.groupby(g).sum(); return L[L>0].to_numpy()
neg=p<0; L=episodes(neg); print('episodes',len(L),'neg hours',int(neg.sum()))
fig,axes=plt.subplots(1,3,figsize=(7.2,2.3))
ax=axes[0]; ax.hist(np.clip(L,0,24),bins=np.arange(.5,25.5,1),color=GREY,edgecolor=DARK,lw=.4)
ax.set_ylim(0,ax.get_ylim()[1]*1.45)
top=ax.get_ylim()[1]
for k,h in [(3,.82),(4,.90),(6,.98)]:
    ax.plot([k,k],[0,top*h-top*.07],color=DARK,ls="--",lw=.8); ax.annotate(f"{k} h",(k,top*h),fontsize=6,color=DARK,ha="center",va="top")
ax.annotate("statutory\ntriggers",(9.5,top*.98),fontsize=6.5,color=DARK,ha="left",va="top")
ax.set_xlabel("episode length (h)"); ax.set_ylabel("episodes"); ax.set_title("(a)",fontsize=8,loc="left")
ax=axes[1]; ks=np.arange(1,25); ar=np.array([(L>=k).sum() for k in ks]); c=np.array([(L>k).sum()/n if n else np.nan for k,n in zip(ks,ar)])
ok=ar>=70; ax.plot(ks[ok],c[ok],"o-",color=DARK,ms=3,lw=1.2,label="continuation probability")
ax.plot(ks[~ok],c[~ok],"o",color="0.8",ms=2,label="fewer than 70 at risk")
km=int(ks[ok].max()); ax.axvline(km+.5,color="0.8",lw=.8)
ax.annotate(f"{c[0]:.2f}",(1,c[0]+.05),fontsize=6,ha="center"); ax.annotate(f"{c[km-1]:.2f}",(km,c[km-1]-.07),fontsize=6,ha="center")
ax.set_ylim(0,1.05); ax.set_xlabel("episode age k (h)"); ax.set_ylabel("P(L > k | L $\\geq$ k)"); ax.legend(fontsize=5.5,frameon=False,loc="lower left"); ax.set_title("(b)",fontsize=8,loc="left")
print('c',np.round(c[:8],3), 'kmax',km)
ax=axes[2]
defs={"price < 0":neg,"fixed > 200":p>200,"rolling p95":p>p.rolling(720,min_periods=200).quantile(.95),"rolling p99":p>p.rolling(720,min_periods=200).quantile(.99)}
means,meds,names=[],[],[]
for n,f in defs.items():
    e=episodes(f); kk=np.arange(1,49); S=np.array([(e>k).sum()/len(e) for k in kk]); i=int(np.argmax(S<=.5))
    med=kk[i-1]+(S[i-1]-.5)/(S[i-1]-S[i]) if i>0 else .5
    names.append(n); means.append(e.mean()); meds.append(med)
y=np.arange(len(names))[::-1]
ax.barh(y+.18,means,height=.34,color=GREY,edgecolor=DARK,lw=.4,label="mean length"); ax.barh(y-.18,meds,height=.34,color="0.35",edgecolor=DARK,lw=.4,label="median survival")
ax.set_yticks(y); ax.set_yticklabels(names,fontsize=6.5)
for yi,m,md in zip(y,means,meds):
    ax.annotate(f"{m:.1f}",(m+.2,yi+.18),va="center",fontsize=5.5); ax.annotate(f"{md:.1f}",(md+.2,yi-.18),va="center",fontsize=5.5)
ax.set_xlabel("hours"); ax.legend(fontsize=5.5,frameon=False,loc="lower right"); ax.set_title("(c)",fontsize=8,loc="left"); ax.set_xlim(0,max(means)*1.3)
print(dict(zip(names,zip(np.round(means,2),np.round(meds,2)))))
fig.tight_layout(); fig.savefig(OUT / "Figure_2_episodes.png")

