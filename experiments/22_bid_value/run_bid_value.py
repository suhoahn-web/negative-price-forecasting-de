"""A1 - Value of a forecast-informed day-ahead limit price for a premium-supported generator.

Setup. A price-taking, risk-neutral generator with market premium P (EUR/MWh) chooses its
day-ahead limit price b for each hour. It is dispatched iff the clearing price p >= b. When
dispatched it earns p + P * 1[support not suspended in that hour]. With
q = Pr(hour belongs to a qualifying run | p < 0) the optimal limit price is b* = -P (1 - q).

Cohort rules (sec. 51 EEG, manuscript/v1/EEG_51_HISTORY.md), suspension when the hour lies in a
negative run of at least k hours on the continuous Berlin hourly series:
  2016-2020 cohort    k = 6
  2021-2022 cohort    k = 4
  2023 ladder cohort  k = 4 in 2023, 3 in 2024 and 2025   (evaluated 2023-2025 only)
The 2016-20 and 2021-22 cohorts are evaluated 2021-2025.

Estimated q. From the saved monthly-refit predictions (outputs/preds/monthly), feature set
cal+AR(D-1)+FC: q_hat = p_hat(y_run_k) / p_hat(y_neg), clipped to [0, 1]. The model is fixed
ex ante, not chosen per cell: lgbm (higher mean PR-AUC over all cells in
infoset_comparison_monthly.csv); logit is reported as a robustness row.
LEAR-based q_hat: hours with LEAR point forecast < 0 are predicted negative; q_hat = 1 if the
hour lies in a predicted negative run of length >= k, else 0 (so b = 0 or -P).

Strategies
  bid -P         b = -P (the textbook bid under an unconditional premium)
  bid 0          b = 0
  b*(q_hat)      b = -P (1 - q_hat)
  perfect        b = -P (1 - q) with q = realised suspension indicator (perfect information)
  2025 benchmark q = 1, b = 0 (identical to bid 0 by construction; listed as in the spec)

Revenue per MWh = sum_h w_h * R_h / sum_h w_h over all hours of the year, with w_h the actual
hourly solar (or wind = onshore + offshore) generation (actuals_de.parquet) as a profile, and
realised hourly price and realised suspension. P in {40, 60, 90}.
gain = revenue(strategy) - revenue(bid -P); recovered = gain(b*(q_hat)) / gain(perfect).

Output: outputs/tables/a1_bid_value.csv, FINDINGS.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.features import MARKET_TZ, RAW, load_hourly, run_lengths  # noqa: E402

PREDS = PROJECT_ROOT / "outputs" / "preds"
YEARS = [2021, 2022, 2023, 2024, 2025]
PREMIA = [40, 60, 90]
FEAT = "cal+AR(D-1)+FC"
COHORTS = {"2016-2020": lambda y: 6, "2021-2022": lambda y: 4,
           "2023-ladder": lambda y: {2023: 4, 2024: 3, 2025: 3}.get(y)}


def naive(s):
    s = s.copy()
    s.index = s.index.tz_localize(None)
    return s[~s.index.duplicated(keep="first")]


def hourly_frame() -> pd.DataFrame:
    """One row per Berlin hour 2021-2025: price, run length, generation weights, predictions."""
    h = load_hourly()
    price = h["price"]
    rl = run_lengths(price < 0)
    df = pd.DataFrame({"price": price, "rl": rl})
    act = pd.read_parquet(RAW / "actuals_de.parquet")[["Solar", "Wind onshore", "Wind offshore"]]
    act = act[~act.index.duplicated(keep="first")]
    act = act.groupby(act.index.floor("h")).mean().clip(lower=0)      # MW mean = MWh per hour
    act.index = act.index.tz_convert(MARKET_TZ)
    df["w_solar"] = act["Solar"].reindex(df.index)
    df["w_wind"] = (act["Wind onshore"] + act["Wind offshore"]).reindex(df.index)
    df = naive(df)
    df = df[(df.index.year >= YEARS[0]) & (df.index.year <= YEARS[-1])]
    for task in ("y_neg", "y_run3", "y_run4", "y_run6"):
        parts = [pd.read_parquet(PREDS / "monthly" / f"{task}_{y}.parquet") for y in YEARS]
        p = pd.concat(parts)
        for model in ("lgbm", "logit"):
            df[f"{model}_{task}"] = naive(p[f"{model}|{FEAT}"]).reindex(df.index)
    lear = pd.read_parquet(PREDS / "lear_point.parquet")["lear_ens"]
    df["lear"] = lear.reindex(df.index)
    df["lear_rl"] = run_lengths(df["lear"] < 0).to_numpy()
    return df


def bids(df: pd.DataFrame, k: int, P: float, model: str) -> dict:
    susp = ((df["price"] < 0) & (df["rl"] >= k)).to_numpy()
    if model == "LEAR":
        q = ((df["lear"] < 0) & (df["lear_rl"] >= k)).astype(float).to_numpy()
    else:
        pn = df[f"{model}_y_neg"].to_numpy()
        pr = df[f"{model}_y_run{k}"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.clip(np.where(pn > 0, pr / pn, 0.0), 0, 1)
        q = np.nan_to_num(q, nan=0.0)
    n = len(df)
    return {"bid -P": np.full(n, -P), "bid 0": np.zeros(n), "b*(q_hat)": -P * (1 - q),
            "perfect": -P * (1 - susp.astype(float)), "2025 benchmark (q=1,b=0)": np.zeros(n),
            "_susp": susp, "_q": q}


def revenue(price, b, susp, P, w) -> float:
    disp = price >= b
    r = np.where(disp, price + P * (~susp), 0.0)
    return float(np.sum(w * r) / np.sum(w))


def evaluate(df: pd.DataFrame, cohort: str, year: int, P: float, model: str, profile: str) -> list[dict]:
    k = COHORTS[cohort](year)
    sub = df[df.index.year == year]
    w = sub[f"w_{profile}"].fillna(0).to_numpy()
    B = bids(sub, k, P, model)
    price = sub["price"].to_numpy()
    base = revenue(price, B["bid -P"], B["_susp"], P, w)
    perf = revenue(price, B["perfect"], B["_susp"], P, w)
    rows = []
    for s in ("bid -P", "bid 0", "b*(q_hat)", "perfect", "2025 benchmark (q=1,b=0)"):
        r = revenue(price, B[s], B["_susp"], P, w)
        rows.append({"cohort": cohort, "year": year, "k": k, "P": P, "q_source": model,
                     "profile": profile, "strategy": s, "rev_per_MWh": r, "gain_vs_bidminusP": r - base,
                     "share_of_perfect_gain": (r - base) / (perf - base) if perf - base > 1e-12 else np.nan,
                     "n_susp_hours": int(B["_susp"].sum()),
                     "mean_q_hat_in_neg_hours": float(B["_q"][price < 0].mean()) if (price < 0).any() else np.nan})
    return rows


def main() -> None:
    df = hourly_frame()
    rows = []
    for cohort in COHORTS:
        for y in YEARS:
            if COHORTS[cohort](y) is None:
                continue
            for P in PREMIA:
                for model in ("lgbm", "logit", "LEAR"):
                    for prof in ("solar", "wind"):
                        rows += evaluate(df, cohort, y, P, model, prof)
    res = pd.DataFrame(rows)
    res.to_csv(PROJECT_ROOT / "outputs" / "tables" / "a1_bid_value.csv", index=False)

    key = res[(res.strategy == "b*(q_hat)")]
    rec = key.pivot_table(index=["cohort", "profile", "P"], columns=["q_source", "year"],
                          values="share_of_perfect_gain")
    perf = res[(res.strategy == "perfect") & (res.q_source == "lgbm")].pivot_table(
        index=["cohort", "profile", "P"], columns="year", values="gain_vs_bidminusP")
    g = key[key.q_source == "lgbm"].pivot_table(index=["cohort", "profile", "P"], columns="year",
                                               values="gain_vs_bidminusP")
    b0 = res[(res.strategy == "bid 0") & (res.q_source == "lgbm")].pivot_table(
        index=["cohort", "profile", "P"], columns="year", values="gain_vs_bidminusP")
    text = "\n".join([
        "# A1 - Generator bid value\n",
        "Price-taking, risk-neutral generator; revenue per MWh of the actual solar or wind",
        "generation profile over all hours of the year; realised prices and realised suspension.",
        "q_hat = p_hat(run_k)/p_hat(neg), monthly-refit cal+AR(D-1)+FC; model fixed ex ante",
        "(lgbm headline, logit robustness). LEAR: q_hat = 1[hour in predicted run >= k].\n",
        "Conservative readings: model fixed ex ante rather than best per cell; the 2023 ladder",
        "cohort is evaluated only 2023-2025; hours with p_hat(neg) = 0 get q_hat = 0 (bid -P).\n",
        "## Perfect-information gain over bidding -P (EUR per MWh of profile)\n",
        perf.round(3).to_markdown(), "",
        "\n## Gain of b*(q_hat) over bidding -P, lgbm (EUR/MWh)\n", g.round(3).to_markdown(), "",
        "\n## Gain of bidding 0 over bidding -P (EUR/MWh)\n", b0.round(3).to_markdown(), "",
        "\n## Share of the perfect-information gain recovered by b*(q_hat)\n",
        rec.round(3).to_markdown(), ""])
    (Path(__file__).parent / "FINDINGS.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
