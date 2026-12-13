"""Figure 3: gain over bidding -P by cohort and year, solar, P = 60 EUR/MWh (manuscript R1).

Run from anywhere: python experiments/25_r1_figures/make_figure_3.py
Reads from data/raw and outputs/tables, writes to outputs/figures.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
a=pd.read_csv(ROOT / 'outputs' / 'tables' / 'a1_bid_value.csv'); b=pd.read_csv(ROOT / 'outputs' / 'tables' / 'bootstrap_intervals.csv')
a=a[(a.P==60)&(a.q_source=='lgbm')&(a.profile=='solar')&(a.year>=2023)]
b=b[b.part.str.startswith('A1')&(b.param==60)&(b.scheme=='stationary')]
coh=[('2016-2020','Commissioned 2016–2020\n(six-hour rule)'),('2021-2022','Commissioned 2021–2022\n(four-hour rule)'),('2023-ladder','Commissioned 2023–Feb 2025\n(four hours in 2023, three from 2024)')]
B='#2a78d6'; O='#eb6834'; ink='#191919'; sec='#666666'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,axs=plt.subplots(1,3,figsize=(9.6,4.0),sharey=True)
w=0.34
for ax,(c,title) in zip(axs,coh):
    for i,y in enumerate([2023,2024,2025]):
        s=a[(a.cohort==c)&(a.year==y)].set_index('strategy').gain_vs_bidminusP
        ci=b[(b.actor==c+' / solar')&(b.year==y)].iloc[0]
        ax.bar(i-w/2-0.02,s['bid 0'],w,color=O,zorder=2)
        ax.bar(i+w/2+0.02,s['b*(q_hat)'],w,color=B,zorder=2)
        ax.plot([i+w/2+0.02]*2,[ci.ci_lo,ci.ci_hi],color=ink,lw=1.1,zorder=3)
        for v in (ci.ci_lo,ci.ci_hi): ax.plot([i+w/2-0.04,i+w/2+0.08],[v,v],color=ink,lw=1.1,zorder=3)
        ax.plot([i-w-0.06,i+w+0.06],[s['perfect']]*2,color=ink,lw=1.3,ls=(0,(4,2)),zorder=3)
        ax.text(i+w/2+0.02,max(ci.ci_hi,s['perfect'])+0.1,f"{s['b*(q_hat)']:.2f}",ha='center',va='bottom',fontsize=8,color=ink)
        v0=s['bid 0']; ax.text(i-w/2-0.02,v0-0.12 if v0<0 else v0+0.08,f"{v0:.2f}".replace("-","\u2212"),ha='center',va='top' if v0<0 else 'bottom',fontsize=8,color=ink)
    ax.axhline(0,color=ink,lw=0.8,zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(['2023','2024','2025'])
    ax.set_title(title,fontsize=9,color=ink,loc='left')
    ax.grid(axis='y',color='#e6e6e6',lw=0.6,zorder=0); ax.set_axisbelow(True)
    for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_visible(False); ax.tick_params(length=0,colors=sec)
axs[0].set_ylabel('Gain over bidding $-P$ (EUR/MWh)',color=ink)
axs[0].set_ylim(-4.3,2.8)
h=[Patch(color=O,label='Bid zero in all hours'),Patch(color=B,label=r'Forecast-based bid $b^*(\hat{q})$, with 95% interval'),Line2D([0],[0],color=ink,lw=1.3,ls=(0,(4,2)),label='Perfect information')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,fontsize=8.5)
fig.tight_layout(rect=(0,0.07,1,1))
for ext in ('png','pdf'): fig.savefig(OUT / f'Figure_3_bid_value.{ext}',dpi=600 if ext=='png' else None)
