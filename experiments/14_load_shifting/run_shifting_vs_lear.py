"""A5 - Flexible load: classifier rule vs a LEAR price-ranking rule (revision).

Same decision as run_shifting.py (imported, not modified): an N = 4 hour daily block, fixed
before gate closure, value against the climatologically cheapest N hours, shift costs
{0, 5, 15} EUR per changed hour, test years 2022-2025 (2021 has no preceding prediction year
to tune on), 24-hour days only.

  classifier  as in run_shifting.py: take the N hours with the highest P(price<0); deviate only
              if the N-th score exceeds a threshold tuned on the preceding year (grid includes
              never-act).
  LEAR rank   take the N hours with the lowest LEAR point forecast. Deviate only if the
              forecast saving, sum(LEAR over baseline hours) - sum(LEAR over chosen hours)
              - shift_cost x hours changed, exceeds tau, with tau tuned on the preceding year
              over {-inf (always), 0, 5, 10, 20, 40, 80, 160, never}. This mirrors the
              classifier's gate; the conservative reading of the spec, since an ungated rule
              would be charged shift costs the classifier can avoid.

All 12 cells are reported, including cells where a rule does not act.
Also: share of negative hours that already lie inside the climatological baseline block.

Output: outputs/tables/load_shifting_vs_lear.csv, FINDINGS_vs_lear.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from src.features import build, load_hourly  # noqa: E402
from run_shifting import (GRID, N_HOURS, SHIFT_COSTS, climatological_baseline,  # noqa: E402
                          evaluate_year, load_predictions)
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "08_infoset_dm"))
from run_infoset_dm import dm_hln  # noqa: E402

TEST_YEARS = [2022, 2023, 2024, 2025]
TAU = [-np.inf, 0, 5, 10, 20, 40, 80, 160, np.inf]


def lear_day(prices, clim, lear, tau, shift_cost):
    base = np.argsort(clim)[:N_HOURS]
    chosen = np.argsort(lear)[:N_HOURS]
    changed = len(set(chosen.tolist()) - set(base.tolist()))
    pred_gain = lear[base].sum() - lear[chosen].sum() - shift_cost * changed
    if not np.isfinite(tau) and tau > 0:
        return 0.0, 0, False
    if pred_gain <= tau or changed == 0:
        return 0.0, 0, False
    return float(prices[base].sum() - prices[chosen].sum() - shift_cost * changed), changed, True


def lear_year(frames, tau, shift_cost):
    vals, ch, acted = [], 0, 0
    for pr, cl, sc, le in frames:
        v, c, a = lear_day(pr, cl, le, tau, shift_cost)
        vals.append(v); ch += c; acted += a
    return np.array(vals), ch, acted


def main() -> None:
    d, _ = build(load_hourly())
    price = d["price"]
    neg = d["y_neg"] == 1
    pred = load_predictions()
    lear = pd.read_parquet(PROJECT_ROOT / "outputs" / "preds" / "lear_point.parquet")["lear_ens"]
    naive = price.index.tz_localize(None)
    lear_al = pd.Series(lear.reindex(naive).to_numpy(), index=price.index)
    idx = price.index.intersection(pred.index)
    price, neg, pred, lear_al = price.loc[idx], neg.loc[idx], pred.loc[idx], lear_al.loc[idx]

    rows, share_rows = [], []
    for ty in TEST_YEARS:
        clim = climatological_baseline(price, np.asarray(price.index.year < ty))

        def frames(mask):
            df = pd.DataFrame({"p": price[mask], "c": clim[mask], "s": pred[mask],
                               "l": lear_al[mask], "n": neg[mask]})
            out, nb = [], [0, 0]
            for _, g in df.groupby(df.index.normalize()):
                if len(g) != 24 or g["l"].isna().any():
                    continue
                out.append((g["p"].to_numpy(), g["c"].to_numpy(), g["s"].to_numpy(),
                            g["l"].to_numpy()))
                base = np.argsort(g["c"].to_numpy())[:N_HOURS]
                nn = g["n"].to_numpy()
                nb[0] += int(nn.sum()); nb[1] += int(nn[base].sum())
            return out, nb

        va, _ = frames(np.asarray(price.index.year == ty - 1))
        te, nb = frames(np.asarray(price.index.year == ty))
        share_rows.append({"test_year": ty, "neg_hours_24h_days": nb[0],
                           "neg_hours_in_baseline_block": nb[1],
                           "share_in_baseline_block": nb[1] / nb[0] if nb[0] else np.nan})
        va3 = [f[:3] for f in va]
        te3 = [f[:3] for f in te]
        for sc in SHIFT_COSTS:
            # classifier, exactly as run_shifting.py
            bt, bv = 1.01, -np.inf
            for t in GRID:
                v, _ = evaluate_year(va3, t, sc)
                if v.sum() > bv:
                    bt, bv = float(t), v.sum()
            cv, cch = evaluate_year(te3, bt, sc)
            c_acted = sum(1 for f in te3 if bt <= 1.0 and np.sort(f[2])[::-1][N_HOURS - 1] >= bt)
            # LEAR rank rule
            btau, blv = np.inf, -np.inf
            for tau in TAU:
                v, _, _ = lear_year(va, tau, sc)
                if v.sum() > blv + 1e-9:
                    btau, blv = tau, v.sum()
            lv, lch, l_acted = lear_year(te, btau, sc)
            dm = dm_hln(-cv, -lv)
            rows.append({"test_year": ty, "shift_cost": sc, "days": len(te),
                         "clf_threshold": bt, "clf_days_acted": int(c_acted),
                         "clf_hours_changed": int(cch), "clf_value": float(cv.sum()),
                         "lear_tau": btau, "lear_days_acted": int(l_acted),
                         "lear_hours_changed": int(lch), "lear_value": float(lv.sum()),
                         "clf_minus_lear": float(cv.sum() - lv.sum()),
                         "DM_clf_vs_lear": dm["DM"], "p_clf_vs_lear": dm["p_value"]})
    res = pd.DataFrame(rows)
    sh = pd.DataFrame(share_rows)
    out = PROJECT_ROOT / "outputs" / "tables"
    res.to_csv(out / "load_shifting_vs_lear.csv", index=False)
    sh.to_csv(out / "load_shifting_baseline_negshare.csv", index=False)
    text = "\n".join([
        "# A5 - Flexible load: classifier vs LEAR price-ranking rule\n",
        "Same block, baseline, costs and years as run_shifting.py. LEAR rule: N lowest LEAR",
        "point forecasts, gated by a forecast-saving threshold tau tuned on the preceding year",
        "(grid incl. always and never). Values in EUR per MW of block per year. DM: HLN test",
        "on daily loss (= -value); negative = classifier better.\n",
        res.round(3).to_markdown(index=False), "",
        "\n## Negative hours already inside the climatological baseline block (24-h days)\n",
        sh.round(3).to_markdown(index=False), ""])
    (Path(__file__).parent / "FINDINGS_vs_lear.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
