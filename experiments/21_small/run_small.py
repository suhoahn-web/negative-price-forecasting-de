"""A8 - Small additions (revision).

(1) AR -> full uplift. Cells: the 15 task-years of Table 3 (y_neg, y_run4, y_day4 x 2021-2025),
    from outputs/tables/infoset_comparison_monthly_w730.csv. Relative PR-AUC gain from
    cal+AR(D-1) to cal+AR(D-1)+FC, computed (a) best model per feature set (headline) and
    (b) within each model (logit, lgbm). Median over the 15 cells.
(2) LEAR scored on y_run3 and y_run6, exactly as score_lear.py scores y_run4: the hourly score
    (rank = -p_hat; prob = empirical cdf of past errors) is turned into a run-k score as the
    best over the k windows of length k containing the hour of the weakest hour (min) or the
    product; the better of min/prod is reported. Both the full and the price-only LEAR.

Output: outputs/tables/a8_small.csv, FINDINGS.md
"""

import io
import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "10_lear"))
from src.features import build, load_hourly  # noqa: E402
import score_lear as S  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "tables"
TASKS = ["y_neg", "y_run4", "y_day4"]
YEARS = [2021, 2022, 2023, 2024, 2025]


def runk_score(p_hourly: pd.Series, k: int, mode: str) -> pd.Series:
    v = p_hourly.to_numpy(float)
    n = len(v)
    best = np.full(n, np.nan)
    for start in range(-(k - 1), 1):
        M = np.vstack([np.roll(v, -(start + j)) for j in range(k)])
        with np.errstate(invalid="ignore"):
            allnan = np.all(~np.isfinite(M), axis=0)
            w = np.where(allnan, np.nan,
                         np.nanmin(np.where(np.isfinite(M), M, np.inf), axis=0) if mode == "min"
                         else np.nanprod(np.where(np.isfinite(M), M, 1.0), axis=0))
        lo, hi = max(0, -start), max(0, start + k - 1)
        if lo:
            w[:lo] = np.nan
        if hi:
            w[-hi:] = np.nan
        best = np.fmax(best, w)
    return pd.Series(best, index=p_hourly.index)


def main() -> None:
    rows = []
    ic = pd.read_csv(OUT / "infoset_comparison_monthly_w730.csv")
    ic = ic[ic.task.isin(TASKS) & ic.test_year.isin(YEARS)]
    for variant in ("best model", "logit", "lgbm"):
        sub = ic if variant == "best model" else ic[ic.model == variant]
        g = sub.groupby(["task", "test_year", "features"])["PR_AUC"].max().unstack("features")
        gain = g["cal+AR(D-1)+FC"] / g["cal+AR(D-1)"] - 1
        for (t, y), v in gain.items():
            rows.append({"part": "AR->full uplift", "variant": variant, "task": t, "test_year": y,
                         "PR_AUC_AR": g.loc[(t, y), "cal+AR(D-1)"],
                         "PR_AUC_full": g.loc[(t, y), "cal+AR(D-1)+FC"], "rel_gain": v})
        rows.append({"part": "AR->full uplift", "variant": variant, "task": "median of 15",
                     "rel_gain": float(gain.median()), "n_cells": int(gain.notna().sum())})

    d, _ = build(load_hourly())
    d.index = d.index.tz_localize(None)
    d = d[~d.index.duplicated(keep="first")]
    actual = d["price"]
    for suffix, tag in (("", "LEAR"), ("_noexog", "LEAR-noexog")):
        pred = pd.read_parquet(PROJECT_ROOT / "outputs" / "preds" / f"lear_point{suffix}.parquet")["lear_ens"]
        with contextlib.redirect_stdout(io.StringIO()):
            prob = S.empirical_prob(pred, actual)
        for route, s_hour in (("rank", -pred), ("prob", prob)):
            for k in (3, 6):
                s_run = {m: runk_score(s_hour, k, m) for m in ("min", "prod")}
                for ty in YEARS:
                    te = s_hour.index.year == ty
                    y = d[f"y_run{k}"].reindex(s_hour.index[te]).to_numpy()
                    best = max((dict(S.score(y, s_run[m][te].to_numpy()), mode=m) for m in ("min", "prod")),
                               key=lambda r: r["PR_AUC"] if np.isfinite(r["PR_AUC"]) else -1)
                    rows.append({"part": "LEAR run-k", "variant": f"{tag}-{route}",
                                 "task": f"y_run{k}", "test_year": ty, "PR_AUC_LEAR": best["PR_AUC"],
                                 "ROC_AUC_LEAR": best.get("ROC_AUC"), "base_rate": best.get("base_rate"),
                                 "combine": best["mode"], "n": best.get("n")})
    # our best full model on the same targets, for reference
    ours = pd.read_csv(OUT / "infoset_comparison_monthly_w730.csv")
    ours = ours[ours.features == "cal+AR(D-1)+FC"].groupby(["task", "test_year"])["PR_AUC"].max()
    res = pd.DataFrame(rows)
    m = res.part == "LEAR run-k"
    res.loc[m, "PR_AUC_ours_full_w730"] = [ours.get((t, y), np.nan) for t, y in
                                           zip(res.loc[m, "task"], res.loc[m, "test_year"])]
    res.to_csv(OUT / "a8_small.csv", index=False)

    up = res[(res.part == "AR->full uplift") & (res.task != "median of 15")]
    med = res[(res.part == "AR->full uplift") & (res.task == "median of 15")][["variant", "rel_gain", "n_cells"]]
    lr = res[m]
    lrb = lr[lr.variant.str.startswith("LEAR-r") | lr.variant.str.startswith("LEAR-p")]
    lrb = lrb.groupby(["task", "test_year"]).agg(LEAR_best=("PR_AUC_LEAR", "max"),
                                                 ours=("PR_AUC_ours_full_w730", "first"))
    lrn = lr[lr.variant.str.startswith("LEAR-noexog")].groupby(["task", "test_year"])["PR_AUC_LEAR"].max()
    lrb["LEAR_noexog_best"] = lrn
    text = "\n".join([
        "# A8 - Small additions\n",
        "## AR(D-1) -> AR(D-1)+FC uplift (w730, 15 cells of Table 3)\n",
        "Relative gain = PR-AUC(full) / PR-AUC(AR) - 1. Headline: best model per feature set.\n",
        med.round(3).to_markdown(index=False), "",
        "\n" + up[up.variant == "best model"][["task", "test_year", "PR_AUC_AR", "PR_AUC_full", "rel_gain"]]
        .round(3).to_markdown(index=False), "",
        "\n## LEAR on y_run3 and y_run6 (best of rank/prob, best of min/prod)\n",
        lrb.round(3).to_markdown(), ""])
    (Path(__file__).parent / "FINDINGS.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
