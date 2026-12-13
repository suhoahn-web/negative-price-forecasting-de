"""A6 step 2 - Capacity-weighted exposure (MWh) by commissioning cohort.

Cohort capacity at each month-end (MaStR, same unit rules as cohort_capacity.py: commissioned
on or before the date, not finally decommissioned on or before it). Solar on both Bruttoleistung
and Nettonennleistung; wind on Nettonennleistung.

Cohort generation in each quarter-hour = actual generation of the technology
(data/raw/actuals_de.parquet, MW per quarter-hour, x 0.25 h) x the cohort's share of that
technology's capacity at the end of that month.
ASSUMPTION: within a technology, output is proportional to installed capacity (same profile
and capacity factor for every cohort). Curtailment is ignored: the actual series is used as is.

Per cohort and year:
  (a) MWh in negative hours (hourly mean price < 0; the statutory definition of a negative
      calendar hour for the run-length regimes, sec. 100(45) EEG);
  (b) MWh in periods where that cohort's rule suspends support:
      pre-2016          never (sec. 100(1) EEG 2017)
      2016-2020         hour in a negative run >= 6 h
      2021-2022         >= 4 h
      2023-24 Feb 2025  ladder by calendar year: 2023 >= 4 h, 2024-2025 >= 3 h
      from 25 Feb 2025  every negative hour; from 2025-10-01 every negative quarter-hour
  Shares are relative to the cohort's annual generation. Runs on the continuous hourly series.

Output: outputs/tables/a6_exposure_mwh.csv, FINDINGS_exposure.md
"""

import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.features import MARKET_TZ, RAW, load_hourly, run_lengths  # noqa: E402

DB = Path(os.path.expanduser("~")) / ".open-MaStR" / "data" / "sqlite" / "open-mastr.db"
COHORTS = [("pre-2016", None, "2016-01-01"), ("2016-2020", "2016-01-01", "2021-01-01"),
           ("2021-2022", "2021-01-01", "2023-01-01"), ("2023-2025-02-24", "2023-01-01", "2025-02-25"),
           ("from-2025-02-25", "2025-02-25", None)]
LADDER = {2023: 4, 2024: 3, 2025: 3}
QH_START = pd.Timestamp("2025-10-01", tz=MARKET_TZ)
# Size exemptions in sec. 51 (manuscript/v1/EEG_51_HISTORY.md): units BELOW the threshold keep
# their support. kW; solar tested on Bruttoleistung (installed module capacity), wind on
# Nettonennleistung. Aggregation under sec. 24 is not modelled. For the 2025 cohort the
# < 100 kW exemption lasts only until a smart meter is fitted, which MaStR does not record;
# treated as exempt here, so the "bound" variant is a lower bound for that cohort.
SIZE_MIN_KW = {"2016-2020": {"wind_onshore": 3000, "wind_offshore": 3000, "solar": 500},
               "2021-2022": {"wind_onshore": 500, "wind_offshore": 500, "solar": 500},
               "2023-2025-02-24": {"wind_onshore": 400, "wind_offshore": 400, "solar": 400},
               "from-2025-02-25": {"wind_onshore": 100, "wind_offshore": 100, "solar": 100}}


def load_units() -> pd.DataFrame:
    con = sqlite3.connect(DB)
    q = ("select {tech} as tech, Inbetriebnahmedatum as start, DatumEndgueltigeStilllegung as stop, "
         "Nettonennleistung as net, Bruttoleistung as gross from {t} where Inbetriebnahmedatum is not null")
    w = pd.read_sql(q.format(tech="case when WindAnLandOderAufSee like '%See%' then 'wind_offshore' "
                                  "else 'wind_onshore' end", t="wind_extended"), con)
    s = pd.read_sql(q.format(tech="'solar'", t="solar_extended"), con)
    u = pd.concat([w, s], ignore_index=True)
    u["start"] = pd.to_datetime(u["start"], errors="coerce")
    u["stop"] = pd.to_datetime(u["stop"], errors="coerce")
    u["cohort"] = None
    for name, lo, hi in COHORTS:
        m = np.ones(len(u), bool)
        if lo:
            m &= u["start"] >= lo
        if hi:
            m &= u["start"] < hi
        u.loc[m, "cohort"] = name
    size = np.where(u["tech"] == "solar", u["gross"].fillna(u["net"]), u["net"])
    thr = [SIZE_MIN_KW.get(c, {}).get(t, np.inf) for c, t in zip(u["cohort"], u["tech"])]
    u["bound"] = size >= np.array(thr, float)
    return u


def month_end_shares(u: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for me in pd.date_range("2019-01-31", "2025-12-31", freq="ME"):
        act = (u["start"] <= me) & (u["stop"].isna() | (u["stop"] > me))
        g = u[act].groupby(["tech", "cohort"])[["net", "gross"]].sum()
        gb = u[act & u["bound"]].groupby(["tech", "cohort"])[["net", "gross"]].sum()
        for basis in ("net", "gross"):
            tot = g[basis].groupby(level="tech").transform("sum")
            sh = g[basis] / tot
            shb = (gb[basis].reindex(g.index).fillna(0)) / tot
            for (tech, coh), v in sh.items():
                if tech != "solar" and basis == "gross":
                    continue
                rows.append({"month": me.strftime("%Y-%m"), "tech": tech, "basis": basis,
                             "cohort": coh, "share": v, "share_bound": shb.loc[(tech, coh)],
                             "cap_MW": g.loc[(tech, coh), basis] / 1e3})
    return pd.DataFrame(rows)


def main() -> None:
    u = load_units()
    shares = month_end_shares(u)

    # hourly price flags on the Berlin clock, keyed by the UTC hour
    hp = load_hourly()["price"]
    neg = hp < 0
    rl = run_lengths(neg)
    hflag = pd.DataFrame({"neg": neg.to_numpy(), "rl": rl.to_numpy(),
                          "year": hp.index.year, "month": hp.index.strftime("%Y-%m")},
                         index=hp.index.tz_convert("UTC"))

    q = pd.read_parquet(RAW / "price_de_lu.parquet")["price"]
    q = q[~q.index.duplicated(keep="first")]
    act = pd.read_parquet(RAW / "actuals_de.parquet")[["Solar", "Wind onshore", "Wind offshore"]]
    act = act[~act.index.duplicated(keep="first")]
    act.columns = ["solar", "wind_onshore", "wind_offshore"]
    act = act[(act.index >= hflag.index.min()) & (act.index < hflag.index.max() + pd.Timedelta("1h"))]
    key = act.index.floor("h")
    f = hflag.reindex(key)
    f.index = act.index
    # quarter-hour price: the native QH price after the switch, else the hourly price
    qp = q.reindex(act.index)
    qp = qp.where(qp.notna(), hp.tz_convert("UTC").reindex(key).to_numpy())
    berlin = act.index.tz_convert(MARKET_TZ)
    qh_neg = (qp < 0).to_numpy() & (berlin >= QH_START)

    rows = []
    for (tech, basis), sh in shares.groupby(["tech", "basis"]):
        gen = act[tech].clip(lower=0).to_numpy() * 0.25  # MWh per quarter-hour
        for coh, s in sh.groupby("cohort"):
            smap = s.set_index("month")["share"]
            w = f["month"].map(smap).fillna(0).to_numpy()
            wb = f["month"].map(s.set_index("month")["share_bound"]).fillna(0).to_numpy()
            cg = gen * w
            cgb = gen * wb
            yr = f["year"].to_numpy()
            n = f["neg"].fillna(False).to_numpy().astype(bool)
            r = f["rl"].fillna(0).to_numpy()
            if coh == "pre-2016":
                susp = np.zeros(len(cg), bool)
            elif coh == "2016-2020":
                susp = n & (r >= 6)
            elif coh == "2021-2022":
                susp = n & (r >= 4)
            elif coh == "2023-2025-02-24":
                thr = pd.Series(yr).map(LADDER).fillna(np.inf).to_numpy()
                susp = n & (r >= thr)
            else:
                susp = np.where(berlin >= QH_START, qh_neg, n)
            for y in range(2019, 2026):
                m = yr == y
                tot = cg[m].sum()
                if tot <= 0:
                    continue
                rows.append({"tech": tech, "capacity_basis": basis, "cohort": coh, "year": y,
                             "gen_MWh": tot, "MWh_neg_hours": cg[m & n].sum(),
                             "MWh_suspended": cg[m & susp].sum(),
                             "share_gen_in_neg_hours": cg[m & n].sum() / tot,
                             "share_gen_suspended": cg[m & susp].sum() / tot,
                             "MWh_suspended_size_rule": cgb[m & susp].sum(),
                             "share_gen_suspended_size_rule": cgb[m & susp].sum() / tot,
                             "cohort_cap_MW_dec": s[s.month == f"{y}-12"]["cap_MW"].sum()})
    res = pd.DataFrame(rows)
    out = PROJECT_ROOT / "outputs" / "tables" / "a6_exposure_mwh.csv"
    res.to_csv(out, index=False)

    view = res[(res.capacity_basis == "net") | (res.tech != "solar")]
    p1 = view.pivot_table(index=["tech", "cohort"], columns="year", values="share_gen_suspended")
    p2 = view.pivot_table(index=["tech", "cohort"], columns="year", values="MWh_suspended") / 1e3
    p3 = view.pivot_table(index=["tech", "cohort"], columns="year", values="share_gen_in_neg_hours")
    p4 = view.pivot_table(index=["tech", "cohort"], columns="year", values="share_gen_suspended_size_rule")
    sg = res[res.tech == "solar"].pivot_table(index=["cohort", "year"], columns="capacity_basis",
                                              values="MWh_suspended") / 1e3
    text = "\n".join([
        "# A6 step 2 - Capacity-weighted exposure (MWh)\n",
        "Assumption: within a technology, output is proportional to installed capacity (same",
        "profile for every cohort); cohort shares are month-end MaStR capacity shares. Curtailment",
        "is ignored (actual generation as published). Negative hour = hourly mean price < 0.",
        "Regime IV (from 25 Feb 2025) suspends every negative hour and, from 2025-10-01, every",
        "negative quarter-hour. Pre-2016 plants are never suspended.\n",
        "## Share of cohort generation in suspended periods (solar on net capacity)\n",
        p1.round(4).to_markdown(), "",
        "\n## Suspended generation, GWh (solar on net capacity)\n", p2.round(1).to_markdown(), "",
        "\n## Same, applying the statutory size exemptions (units below the threshold keep support)\n",
        "Thresholds: 2016-20 wind < 3 MW, others < 500 kW; 2021-22 < 500 kW; 2023 ladder < 400 kW;",
        "2025 < 100 kW (smart-meter condition unobservable, treated as exempt). Solar tested on",
        "Bruttoleistung, wind on Nettonennleistung; sec. 24 aggregation not modelled.\n",
        p4.round(4).to_markdown(), "",
        "\n## Share of cohort generation in negative hours\n", p3.round(4).to_markdown(), "",
        "\n## Solar suspended GWh: gross vs net capacity shares\n", sg.round(1).to_markdown(), ""])
    (Path(__file__).parent / "FINDINGS_exposure.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
