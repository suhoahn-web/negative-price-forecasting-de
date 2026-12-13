"""A4 - Block-bootstrap intervals for the decision-value results (revision).

Two resampling schemes, both on DAYS of the test year (Berlin calendar):
  stationary  Politis-Romano stationary bootstrap, 2000 replications, mean block length 7
              days, seed 42. Same scheme as run_gw_inference.stationary_bootstrap (that helper
              returns only replicate means; the identical index scheme is generated here so
              that ratios can be recomputed per replicate). The bootstrap helper named in the
              spec does not exist in run_infoset_dm.py; the one in 16_inference is used.
  episode     cluster bootstrap: days are grouped into clusters such that a negative-price
              episode crossing midnight never splits (consecutive days linked by such an
              episode form one cluster); clusters are drawn with replacement, 2000 reps.

Every replicate re-estimates both sides of the comparison.

(1) Cost-loss table (experiments/09_costloss): precision - break-even pi* per actor/param/year.
    Predictions, thresholds and acting rules are reproduced with run_costloss's own functions
    (honest train/validate/test fits). Per replicate: precision from resampled test days;
    alpha = C / L re-estimated: for the generator L = mean |price| over suspended negative hours
    of the PRE-test period (resampled independently with the same scheme), for the flexible
    load L = mean |price| over negative test hours (same resample as precision).
(2) Flexible-load value (experiments/14_load_shifting): annual value of the classifier rule and
    of the LEAR rule (A5), thresholds fixed as tuned on the preceding year.
(3) A1: gain of b*(q_hat) over bidding -P (lgbm q_hat), per cohort/year/P/profile, as the
    profile-weighted ratio sum(w * dR) / sum(w) over resampled days.

Output: outputs/tables/bootstrap_intervals.csv, FINDINGS.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
for sub in ("09_costloss", "14_load_shifting", "22_bid_value"):
    sys.path.insert(0, str(PROJECT_ROOT / "experiments" / sub))
from src.features import build, load_hourly  # noqa: E402

import os
REPS, MEAN_BLOCK, SEED = int(os.environ.get("A4_REPS", 2000)), 7, 42
OUT = PROJECT_ROOT / "outputs" / "tables"


# ------------------------------------------------------------------ resampling weights
def stationary_counts(T: int, rng) -> np.ndarray:
    """REPS x T matrix of how often each day appears in a stationary-bootstrap replicate."""
    p = 1.0 / MEAN_BLOCK
    idx = np.empty((REPS, T), dtype=int)
    idx[:, 0] = rng.integers(T, size=REPS)
    for t in range(1, T):
        new = rng.random(REPS) < p
        idx[:, t] = np.where(new, rng.integers(T, size=REPS), (idx[:, t - 1] + 1) % T)
    C = np.zeros((REPS, T))
    for r in range(REPS):
        C[r] = np.bincount(idx[r], minlength=T)
    return C


def cluster_counts(cluster_of_day: np.ndarray, rng) -> np.ndarray:
    ids, inv = np.unique(cluster_of_day, return_inverse=True)
    K = len(ids)
    draws = rng.integers(K, size=(REPS, K))
    C = np.zeros((REPS, K))
    for r in range(REPS):
        C[r] = np.bincount(draws[r], minlength=K)
    return C[:, inv]          # every day inherits its cluster's count


def day_clusters(days: pd.DatetimeIndex, price: pd.Series) -> np.ndarray:
    """Cluster id per day; day d joins d-1 if a negative run spans their midnight."""
    neg = (price < 0)
    first = neg.groupby(price.index.normalize()).first().reindex(days).fillna(False).to_numpy()
    last = neg.groupby(price.index.normalize()).last().reindex(days).fillna(False).to_numpy()
    cid = np.zeros(len(days), int)
    for i in range(1, len(days)):
        linked = last[i - 1] and first[i] and (days[i] - days[i - 1]).days == 1
        cid[i] = cid[i - 1] if linked else cid[i - 1] + 1
    return cid


def summarise(point, reps, **meta):
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    return {**meta, "point": point, "n_valid_reps": len(reps),
            "ci_lo": float(np.percentile(reps, 2.5)) if len(reps) else np.nan,
            "ci_hi": float(np.percentile(reps, 97.5)) if len(reps) else np.nan,
            "share_reps_gt0": float((reps > 0).mean()) if len(reps) else np.nan}


def weights_for(days, price, rng):
    return {"stationary": stationary_counts(len(days), rng),
            "episode-cluster": cluster_counts(day_clusters(days, price), rng)}


# ------------------------------------------------------------------ (1) cost-loss
def part_costloss(d, rng) -> list[dict]:
    import run_costloss as CL
    rows = []
    price = d["price"].to_numpy()
    suspended = d["y_run4"].to_numpy().astype(bool)
    neg = d["y_neg"].to_numpy().astype(bool)
    w = (d["res_fc"] / d["res_fc"].max()).clip(0, 1).to_numpy()
    years = d.index.year
    dayidx = d.index.normalize()
    for ty in CL.TEST_YEARS:
        tr, va, te = years < ty - 1, years == ty - 1, years == ty
        if tr.sum() < 2000 or va.sum() < 500 or te.sum() < 500:
            continue
        print(f"  costloss {ty}: fitting", flush=True)
        p_neg = CL.fit_predict_honest(d, "y_neg", tr, va, te)
        p_run = CL.fit_predict_honest(d, "y_run4", tr, va, te)
        te_days = pd.DatetimeIndex(sorted(dayidx[te].unique()))
        pre = tr | va
        pre_days = pd.DatetimeIndex(sorted(dayidx[pre].unique()))
        W_te = weights_for(te_days, d["price"][te], rng)
        W_pre = weights_for(pre_days, d["price"][pre], rng)

        def per_day(mask_rows, vals):
            s = pd.Series(vals, index=dayidx[mask_rows])
            return s.groupby(level=0).sum()

        for premium in CL.PREMIUM_LEVELS:
            t = CL.tune(lambda a: CL.gen_pnl(a, price[va], suspended[va], w[va], premium), p_run[va])
            act = p_run[te] >= t
            y = suspended[te]
            tp = per_day(te, (act & y).astype(float)).reindex(te_days).fillna(0).to_numpy()
            ac = per_day(te, act.astype(float)).reindex(te_days).fillna(0).to_numpy()
            sp = suspended[pre] & (price[pre] < 0)
            Ls = per_day(pre, np.where(sp, np.abs(price[pre]), 0)).reindex(pre_days).fillna(0).to_numpy()
            Ln = per_day(pre, sp.astype(float)).reindex(pre_days).fillna(0).to_numpy()
            if Ln.sum() < 50:
                continue
            L0 = Ls.sum() / Ln.sum(); a0 = premium / L0
            point = (tp.sum() / ac.sum() if ac.sum() else np.nan) - a0 / (1 + a0)
            for scheme in W_te:
                Wt, Wp = W_te[scheme], W_pre[scheme]
                with np.errstate(invalid="ignore", divide="ignore"):
                    prec = (Wt @ tp) / (Wt @ ac)
                    L = (Wp @ Ls) / (Wp @ Ln)
                    al = premium / L
                    reps = prec - al / (1 + al)
                rows.append(summarise(point, reps, part="costloss: precision - break-even",
                                      actor="premium_generator", param=premium, year=ty,
                                      scheme=scheme, threshold=t, n_acted=int(ac.sum())))
        for sc in CL.SHIFT_COSTS:
            t = CL.tune(lambda a: CL.flex_pnl(a, price[va], sc), p_neg[va])
            act = p_neg[te] >= t
            y = neg[te]
            tp = per_day(te, (act & y).astype(float)).reindex(te_days).fillna(0).to_numpy()
            ac = per_day(te, act.astype(float)).reindex(te_days).fillna(0).to_numpy()
            Ls = per_day(te, np.where(y, np.abs(price[te]), 0)).reindex(te_days).fillna(0).to_numpy()
            Ln = per_day(te, y.astype(float)).reindex(te_days).fillna(0).to_numpy()
            L0 = Ls.sum() / Ln.sum(); a0 = sc / L0
            point = (tp.sum() / ac.sum() if ac.sum() else np.nan) - a0 / (1 + a0)
            for scheme, Wt in W_te.items():
                with np.errstate(invalid="ignore", divide="ignore"):
                    prec = (Wt @ tp) / (Wt @ ac)
                    al = sc / ((Wt @ Ls) / (Wt @ Ln))
                    reps = prec - al / (1 + al)
                rows.append(summarise(point, reps, part="costloss: precision - break-even",
                                      actor="flexible_load", param=sc, year=ty, scheme=scheme,
                                      threshold=t, n_acted=int(ac.sum())))
    return rows


# ------------------------------------------------------------------ (2) flexible load
def part_flexload(d, rng) -> list[dict]:
    import run_shifting as RS
    import run_shifting_vs_lear as RL
    rows = []
    price, neg = d["price"], d["y_neg"] == 1
    pred = RS.load_predictions()
    lear = pd.read_parquet(PROJECT_ROOT / "outputs" / "preds" / "lear_point.parquet")["lear_ens"]
    lear_al = pd.Series(lear.reindex(price.index.tz_localize(None)).to_numpy(), index=price.index)
    idx = price.index.intersection(pred.index)
    price, pred, lear_al = price.loc[idx], pred.loc[idx], lear_al.loc[idx]
    for ty in RL.TEST_YEARS:
        clim = RS.climatological_baseline(price, np.asarray(price.index.year < ty))

        def frames(mask):
            df = pd.DataFrame({"p": price[mask], "c": clim[mask], "s": pred[mask], "l": lear_al[mask]})
            out, days = [], []
            for day, g in df.groupby(df.index.normalize()):
                if len(g) != 24 or g["l"].isna().any():
                    continue
                out.append((g["p"].to_numpy(), g["c"].to_numpy(), g["s"].to_numpy(), g["l"].to_numpy()))
                days.append(day)
            return out, pd.DatetimeIndex(days)

        va, _ = frames(np.asarray(price.index.year == ty - 1))
        te, te_days = frames(np.asarray(price.index.year == ty))
        W = weights_for(te_days, price[price.index.year == ty], rng)
        va3, te3 = [f[:3] for f in va], [f[:3] for f in te]
        for sc in RS.SHIFT_COSTS:
            bt, bv = 1.01, -np.inf
            for t in RS.GRID:
                v, _ = RS.evaluate_year(va3, t, sc)
                if v.sum() > bv:
                    bt, bv = float(t), v.sum()
            cv, _ = RS.evaluate_year(te3, bt, sc)
            btau, blv = np.inf, -np.inf
            for tau in RL.TAU:
                v, _, _ = RL.lear_year(va, tau, sc)
                if v.sum() > blv + 1e-9:
                    btau, blv = tau, v.sum()
            lv, _, _ = RL.lear_year(te, btau, sc)
            for rule, vals in (("classifier", cv), ("LEAR rank", lv), ("classifier - LEAR", cv - lv)):
                for scheme, Wt in W.items():
                    rows.append(summarise(float(vals.sum()), Wt @ vals,
                                          part="flexible load: annual value (EUR/MW)", actor=rule,
                                          param=sc, year=ty, scheme=scheme))
    return rows


# ------------------------------------------------------------------ (3) A1 gain
def part_bid(rng) -> list[dict]:
    import run_bid_value as BV
    df = BV.hourly_frame()
    rows = []
    for ty in BV.YEARS:
        sub = df[df.index.year == ty]
        days = pd.DatetimeIndex(sorted(sub.index.normalize().unique()))
        W = weights_for(days, sub["price"], rng)
        dkey = sub.index.normalize()
        for cohort, kf in BV.COHORTS.items():
            k = kf(ty)
            if k is None:
                continue
            for P in BV.PREMIA:
                B = BV.bids(sub, k, P, "lgbm")
                pr = sub["price"].to_numpy()
                r_star = np.where(pr >= B["b*(q_hat)"], pr + P * (~B["_susp"]), 0.0)
                r_base = np.where(pr >= B["bid -P"], pr + P * (~B["_susp"]), 0.0)
                for prof in ("solar", "wind"):
                    w = sub[f"w_{prof}"].fillna(0).to_numpy()
                    num = pd.Series(w * (r_star - r_base), index=dkey).groupby(level=0).sum().reindex(days).fillna(0).to_numpy()
                    den = pd.Series(w, index=dkey).groupby(level=0).sum().reindex(days).fillna(0).to_numpy()
                    point = num.sum() / den.sum()
                    for scheme, Wt in W.items():
                        rows.append(summarise(point, (Wt @ num) / (Wt @ den),
                                              part="A1: gain of b*(q_hat) over -P (EUR/MWh)",
                                              actor=f"{cohort} / {prof}", param=P, year=ty,
                                              scheme=scheme))
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    d, _ = build(load_hourly())
    rows = []
    print("part 3: A1 bid value", flush=True)
    rows += part_bid(rng)
    print("part 2: flexible load", flush=True)
    rows += part_flexload(d, rng)
    print("part 1: cost-loss (refits LightGBM)", flush=True)
    if not os.environ.get("A4_SKIP_COSTLOSS"):
        rows += part_costloss(d, rng)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "bootstrap_intervals.csv", index=False)

    def tab(part):
        s = res[res.part == part].copy()
        s["CI"] = s.apply(lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1)
        p = s.pivot_table(index=["actor", "param", "year"], columns="scheme",
                          values="CI", aggfunc="first")
        p.insert(0, "point", s.groupby(["actor", "param", "year"])["point"].first())
        return p.round(3).to_markdown()
    text = "\n".join(["# A4 - Block bootstrap intervals\n",
                      f"{REPS} replications; stationary bootstrap by day, mean block {MEAN_BLOCK} days;",
                      "episode-cluster bootstrap with days linked by midnight-crossing negative episodes;",
                      f"seed {SEED}. 95% percentile intervals. Each replicate re-estimates both",
                      "precision and the break-even alpha (generator L from an independent resample",
                      "of the pre-test period).\n"] +
                     sum([[f"\n## {p}\n", tab(p), ""] for p in res.part.unique()], []))
    (Path(__file__).parent / "FINDINGS.md").write_text(text, encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
