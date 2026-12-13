"""A2 - Exposure table from prices only (Berlin market clock).

Negative-run episodes are taken from the continuous hourly day-ahead price series (hourly mean
of quarter-hours after the 1 Oct 2025 switch, which is also the statutory definition of a
negative calendar hour for the surviving run-length regimes, sec. 100(45) EEG). Runs may cross
midnight and year ends.

exposure_k.csv
  For k = 1..6 and for each group (period 2019-22, period 2023-25, each calendar year):
  share of negative hours lying in runs of >= k hours (hour assigned to its own year), and
  share of episodes with length >= k (episode assigned to the year of its first hour).

exposure_rules.csv
  Share of negative hours on which support is suspended under each statutory rule
  (manuscript/v1/EEG_51_HISTORY.md):
    regime I   2016-20 cohort  >= 6 h
    regime II  2021-22 cohort  >= 4 h
    regime III 2023 - 24 Feb 2025 cohort, ladder by calendar year of the price:
               2023 >= 4 h, 2024 and 2025 >= 3 h (2026 >= 2 h, 2027+ >= 1 h; outside sample).
               Applied only to 2023-2025, the years in which the regime is in force.
    regime IV  from 25 Feb 2025 cohort, every negative period (100% of negative hours by
               construction at hourly resolution); applied to 2025 only.
  Rules I and II are also shown for every year 2019-2025 as a counterfactual on the same price
  path, flagged by in_force.

Quarter-hour block: from 2025-10-01 00:00 Berlin to the end of the sample, negative
quarter-hours vs negative hourly means over the same window.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.features import MARKET_TZ, RAW, load_hourly, run_lengths  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "tables"
LADDER = {2023: 4, 2024: 3, 2025: 3}


def episodes(neg: pd.Series) -> pd.DataFrame:
    grp = (neg != neg.shift()).cumsum()
    g = neg.groupby(grp)
    e = pd.DataFrame({"start": neg.index.to_series().groupby(grp).first(),
                      "len": g.sum(), "is_neg": g.first()})
    return e[e.is_neg].drop(columns="is_neg")


def main() -> None:
    h = load_hourly()
    price = h["price"]
    neg = price < 0
    rl = run_lengths(neg)
    ep = episodes(neg)
    ep["year"] = ep["start"].map(lambda t: t.year)
    hrs = pd.DataFrame({"neg": neg, "rl": rl, "year": price.index.year})
    hrs = hrs[hrs.neg]

    groups = {"2019-2022": range(2019, 2023), "2023-2025": range(2023, 2026)}
    groups.update({str(y): [y] for y in range(2019, 2026)})
    rows = []
    for gname, yrs in groups.items():
        hh = hrs[hrs.year.isin(yrs)]
        ee = ep[ep.year.isin(yrs)]
        for k in range(1, 7):
            rows.append({"group": gname, "k": k, "n_neg_hours": len(hh),
                         "n_episodes": len(ee),
                         "share_neg_hours_in_runs_ge_k": float((hh.rl >= k).mean()) if len(hh) else np.nan,
                         "share_episodes_len_ge_k": float((ee.len >= k).mean()) if len(ee) else np.nan})
    ek = pd.DataFrame(rows)
    ek.to_csv(OUT / "exposure_k.csv", index=False)

    rows = []
    for y in range(2019, 2026):
        hh = hrs[hrs.year == y]
        n = len(hh)
        spec = [("I: 2016-20 cohort, >=6h", 6, True),
                ("II: 2021-22 cohort, >=4h", 4, y >= 2021),
                ("III: 2023-24Feb2025 cohort, ladder", LADDER.get(y), y >= 2023),
                ("IV: from 25Feb2025 cohort, any negative", 1, y >= 2025)]
        for name, k, inforce in spec:
            if k is None:
                rows.append({"year": y, "rule": name, "run_threshold_h": np.nan, "in_force": False,
                             "n_neg_hours": n, "suspended_hours": np.nan, "share_suspended": np.nan})
                continue
            s = int((hh.rl >= k).sum())
            rows.append({"year": y, "rule": name, "run_threshold_h": k, "in_force": bool(inforce),
                         "n_neg_hours": n, "suspended_hours": s,
                         "share_suspended": s / n if n else np.nan})
    er = pd.DataFrame(rows)

    # quarter-hour block from 1 Oct 2025 (Berlin)
    q = pd.read_parquet(RAW / "price_de_lu.parquet")["price"]
    q = q[~q.index.duplicated(keep="first")].tz_convert(MARKET_TZ)
    t0 = pd.Timestamp("2025-10-01", tz=MARKET_TZ)
    qq = q[q.index >= t0]
    step = qq.index.to_series().diff().dt.total_seconds().div(60).mode().iloc[0]
    hq = price[price.index >= t0]
    n_qh_neg = int((qq < 0).sum())
    hour_any_neg = (qq < 0).groupby(qq.index.tz_convert("UTC").floor("h")).any()
    qrow = {"year": 2025, "rule": "IV at 15 min, from 2025-10-01",
            "run_threshold_h": 0.25, "in_force": True,
            "n_neg_hours": int((hq < 0).sum()),
            "suspended_hours": n_qh_neg / 4.0,
            "share_suspended": (n_qh_neg / 4.0) / max(int((hq < 0).sum()), 1),
            "n_neg_quarter_hours": n_qh_neg,
            "n_hours_with_any_neg_qh": int(hour_any_neg.sum()),
            "qh_step_min": float(step)}
    er = pd.concat([er, pd.DataFrame([qrow])], ignore_index=True)
    er.to_csv(OUT / "exposure_rules.csv", index=False)

    piv = ek.pivot(index="group", columns="k", values="share_neg_hours_in_runs_ge_k")
    pive = ek.pivot(index="group", columns="k", values="share_episodes_len_ge_k")
    inf = er[er.in_force | er.rule.str.startswith("I:")]
    lines = ["# A2 - Exposure table (prices only)\n",
             "Hourly Berlin day-ahead prices (hourly mean of quarter-hours after 1 Oct 2025); runs",
             "taken on the continuous series, so they may cross midnight and year ends. Negative",
             "hours are assigned to their own year, episodes to the year of their first hour.\n",
             "**Ladder used (regime III):** 2023 >= 4 h, 2024 and 2025 >= 3 h, exactly as in",
             "manuscript/v1/EEG_51_HISTORY.md (BGBl. 2022 I S. 2512, Art. 6 no. 7). This agrees with",
             "the code comment in src/features.py (4 h in 2023, 3 h from 2024).\n",
             "**Conservative choices.** Rules are applied to the year of the negative hour, not",
             "of the episode start. Regime III is reported only for 2023-2025 and regime IV only",
             "for 2025 (the years they are in force); regimes I and II are also shown for earlier",
             "years as counterfactuals on the same price path (in_force = False).\n",
             "## Share of negative hours in runs >= k\n", piv.round(3).to_markdown(), "",
             "\n## Share of episodes with length >= k\n", pive.round(3).to_markdown(), "",
             "\n## Share of negative hours on which support is suspended\n",
             inf[["year", "rule", "run_threshold_h", "in_force", "n_neg_hours", "suspended_hours",
                  "share_suspended"]].round(3).to_markdown(index=False), "",
             f"\n## Quarter-hours from 2025-10-01\n",
             f"Price step in this window: {qrow['qh_step_min']:.0f} min. Negative quarter-hours: "
             f"{n_qh_neg} (= {n_qh_neg/4:.2f} hours); hours with a negative hourly mean: "
             f"{qrow['n_neg_hours']}; hours containing at least one negative quarter-hour: "
             f"{qrow['n_hours_with_any_neg_qh']}."]
    text = "\n".join(lines)
    (Path(__file__).parent / "FINDINGS.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
