"""A9 - Returns using only inputs whose pre-gate publication is fixed by law or beyond doubt.

Verified information sets
  prices        calendar + prices up to D-1 (published by the exchange on D-2)
  prices+load   the above + the day-ahead LOAD forecast (Reg. (EU) 543/2013 Art. 6(2)(b):
                no later than two hours before day-ahead gate closure)
Excluded: the TSO wind and solar forecast (Art. 14(2)(d): 18:00 Brussels time on D-1; the
German TSOs publish it at 18:00 with an information state of 08:00-09:00 on D-1).

Part A  generator bid b* = -P(1 - q_hat): gain over bidding -P per MWh of solar / wind output,
        stationary bootstrap by delivery day (mean block 7 days, 2,000 replications).
Part B  flexible four-hour load: classifier rule on verified inputs vs price-ranking rule
        from LEAR estimated on prices only (lear_point_noexog).
Outputs: outputs/tables/a9_bid_value_verified.csv, a9_load_shifting_verified.csv
"""
import sys, types
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/08_infoset_dm"))
sys.path.insert(0, str(ROOT / "experiments/14_load_shifting"))
REPS, MB = 2000, 7

def stationary_counts(T, rng):
    p = 1 / MB; idx = np.empty((REPS, T), int); idx[:, 0] = rng.integers(T, size=REPS)
    for t in range(1, T):
        new = rng.random(REPS) < p
        idx[:, t] = np.where(new, rng.integers(T, size=REPS), (idx[:, t - 1] + 1) % T)
    C = np.zeros((REPS, T))
    for r in range(REPS): C[r] = np.bincount(idx[r], minlength=T)
    return C

def bv_module(pred_dir, feat):
    src = (ROOT / "experiments/22_bid_value/run_bid_value.py").read_text(encoding="utf-8")
    src = src.replace('PREDS / "monthly"', f'Path(r"{pred_dir}")')
    mod = types.ModuleType("bv"); mod.__file__ = str(ROOT / "experiments/22_bid_value/run_bid_value.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__); mod.FEAT = feat
    return mod

def part_a():
    P0 = ROOT / "outputs"
    sets = [("prices+load", "expanding", P0 / "preds_loadonly/monthly", "cal+AR(D-1)+load only"),
            ("prices+load", "rolling730", P0 / "preds_loadonly/rolling730", "cal+AR(D-1)+load only"),
            ("prices", "expanding", P0 / "preds/monthly", "cal+AR(D-1)"),
            ("prices", "rolling730", P0 / "preds/rolling730", "cal+AR(D-1)"),
            ("prices+load+RES (not verified)", "expanding", P0 / "preds/monthly", "cal+AR(D-1)+FC"),
            ("prices+load+RES (not verified)", "rolling730", P0 / "preds/rolling730", "cal+AR(D-1)+FC")]
    rows = []
    for info, win, pdir, feat in sets:
        mod = bv_module(pdir, feat); df = mod.hourly_frame(); rng = np.random.default_rng(42)
        for ty in mod.YEARS:
            sub = df[df.index.year == ty]
            days = pd.DatetimeIndex(sorted(sub.index.normalize().unique()))
            W = stationary_counts(len(days), rng); dkey = sub.index.normalize()
            for cohort, kf in mod.COHORTS.items():
                k = kf(ty)
                if k is None: continue
                for tech in ("solar", "wind"):
                    for P in (40, 60, 90):
                        for model in ("lgbm", "logit"):
                            B = mod.bids(sub, k, P, model); pr = sub["price"].to_numpy()
                            r = lambda b: np.where(pr >= b, pr + P * (~B["_susp"]), 0.0)
                            w = sub[f"w_{tech}"].fillna(0).to_numpy()
                            agg = lambda x: pd.Series(x, index=dkey).groupby(level=0).sum().reindex(days).fillna(0).to_numpy()
                            den = agg(w); num = agg(w * (r(B["b*(q_hat)"]) - r(B["bid -P"])))
                            zero = (w * (r(B["bid 0"]) - r(B["bid -P"]))).sum() / w.sum()
                            perf = (w * (r(B["perfect"]) - r(B["bid -P"]))).sum() / w.sum()
                            reps = (W @ num) / (W @ den)
                            rows.append(dict(info=info, window=win, cohort=cohort, year=ty, k=k, tech=tech, P=P, model=model,
                                             gain=num.sum() / den.sum(), lo=np.percentile(reps, 2.5), hi=np.percentile(reps, 97.5),
                                             perfect=perf, bid_zero=zero))
    out = pd.DataFrame(rows); out["share"] = out.gain / out.perfect
    out.to_csv(ROOT / "outputs/tables/a9_bid_value_verified.csv", index=False)
    return out

def part_b():
    import run_shifting as RS, run_shifting_vs_lear as RL
    from src.features import build, load_hourly
    from run_infoset_dm import dm_hln
    d, _ = build(load_hourly()); price0 = d["price"]
    def series(pdir, col):
        return pd.concat([pd.read_parquet(f)[col].dropna() for f in sorted(Path(pdir).glob("y_neg_*.parquet"))]).sort_index()
    clfs = {"prices+load": series(ROOT / "outputs/preds_loadonly/monthly", "lgbm|cal+AR(D-1)+load only"),
            "prices": series(ROOT / "outputs/preds/monthly", "lgbm|cal+AR(D-1)"),
            "prices+load+RES (not verified)": series(ROOT / "outputs/preds/monthly", "lgbm|cal+AR(D-1)+FC")}
    lears = {"LEAR prices only": pd.read_parquet(ROOT / "outputs/preds/lear_point_noexog.parquet")["lear_ens"],
             "LEAR with load and RES (not verified)": pd.read_parquet(ROOT / "outputs/preds/lear_point.parquet")["lear_ens"]}
    rows = []; rng = np.random.default_rng(42)
    for cname, pred in clfs.items():
        for lname, lear in lears.items():
            idx = price0.index.intersection(pred.index)
            price, pr2 = price0.loc[idx], pred.loc[idx]
            la = pd.Series(lear.reindex(price.index.tz_localize(None)).to_numpy(), index=price.index)
            for ty in (2022, 2023, 2024, 2025):
                clim = RS.climatological_baseline(price, np.asarray(price.index.year < ty))
                def frames(mask):
                    df = pd.DataFrame({"p": price[mask], "c": clim[mask], "s": pr2[mask], "l": la[mask]}); out = []
                    for _, g in df.groupby(df.index.normalize()):
                        if len(g) != 24 or g["l"].isna().any(): continue
                        out.append((g["p"].to_numpy(), g["c"].to_numpy(), g["s"].to_numpy(), g["l"].to_numpy()))
                    return out
                va = frames(np.asarray(price.index.year == ty - 1)); te = frames(np.asarray(price.index.year == ty))
                va3 = [f[:3] for f in va]; te3 = [f[:3] for f in te]
                W = stationary_counts(len(te), rng)
                for sc in RS.SHIFT_COSTS:
                    bt, bv = 1.01, -np.inf
                    for t in RS.GRID:
                        v, _ = RS.evaluate_year(va3, t, sc)
                        if v.sum() > bv: bt, bv = float(t), v.sum()
                    cv, _ = RS.evaluate_year(te3, bt, sc)
                    acted = sum(1 for f in te3 if bt <= 1.0 and np.sort(f[2])[::-1][RS.N_HOURS - 1] >= bt)
                    btau, blv = np.inf, -np.inf
                    for tau in RL.TAU:
                        v, _, _ = RL.lear_year(va, tau, sc)
                        if v.sum() > blv + 1e-9: btau, blv = tau, v.sum()
                    lv, _, lact = RL.lear_year(te, btau, sc)
                    dm = dm_hln(-cv, -lv); dd = W @ (cv - lv); dc = W @ cv; dl = W @ lv
                    rows.append(dict(classifier=cname, lear=lname, year=ty, cost=sc, days=len(te), clf_days_acted=acted,
                                     clf_value=cv.sum(), clf_lo=np.percentile(dc, 2.5), clf_hi=np.percentile(dc, 97.5),
                                     lear_days_acted=lact, lear_value=lv.sum(), lear_lo=np.percentile(dl, 2.5), lear_hi=np.percentile(dl, 97.5),
                                     diff=cv.sum() - lv.sum(), diff_lo=np.percentile(dd, 2.5), diff_hi=np.percentile(dd, 97.5), p_dm=dm["p_value"]))
    out = pd.DataFrame(rows); out.to_csv(ROOT / "outputs/tables/a9_load_shifting_verified.csv", index=False)
    return out

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    a = part_a(); m = a[(a.tech == "solar") & (a.P == 60) & (a.model == "lgbm") & (a.year >= 2023)]
    print(m.round(3).to_string())
    b = part_b(); print(b.round(1).to_string())
