"""A6 step 1: installed net capacity of wind onshore, wind offshore and solar by commissioning cohort.

Source: MaStR bulk export (open-MaStR sqlite, ~/.open-MaStR/data/sqlite/open-mastr.db).
A unit counts at a year-end if Inbetriebnahmedatum <= that date and it was not finally
decommissioned (DatumEndgueltigeStilllegung) on or before it. Temporary shutdowns still count
as installed. Units "In Planung" have no commissioning date and are excluded.
Nettonennleistung and Bruttoleistung are in kW in MaStR; output is MW (net and gross).
Official PV statistics are quoted in gross (module) capacity, so compare solar on capacity_brutto_MW.
Output: outputs/tables/a6_cohort_capacity.csv (long: tech, cohort, year_end, n_units, capacity_MW)
"""
import os, sqlite3
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = Path(os.path.expanduser("~")) / ".open-MaStR" / "data" / "sqlite" / "open-mastr.db"
COHORTS = [("pre-2016", None, "2016-01-01"), ("2016-2020", "2016-01-01", "2021-01-01"),
           ("2021-2022", "2021-01-01", "2023-01-01"), ("2023-2025-02-24", "2023-01-01", "2025-02-25"),
           ("from-2025-02-25", "2025-02-25", None)]
YEAR_ENDS = [f"{y}-12-31" for y in range(2019, 2026)]

con = sqlite3.connect(DB)
q = ("select {tech} as tech, Inbetriebnahmedatum as start, DatumEndgueltigeStilllegung as stop, "
     "EinheitBetriebsstatus as status, Nettonennleistung as kw, Bruttoleistung as kw_brutto from {t} where Inbetriebnahmedatum is not null")
wind = pd.read_sql(q.format(tech="case when WindAnLandOderAufSee like '%See%' then 'wind_offshore' else 'wind_onshore' end",
                            t="wind_extended"), con)
solar = pd.read_sql(q.format(tech="'solar'", t="solar_extended"), con)
u = pd.concat([wind, solar], ignore_index=True)
u["start"] = pd.to_datetime(u["start"], errors="coerce")
u["stop"] = pd.to_datetime(u["stop"], errors="coerce")
u["cohort"] = None
for name, lo, hi in COHORTS:
    m = np.ones(len(u), bool)
    if lo: m &= u["start"] >= lo
    if hi: m &= u["start"] < hi
    u.loc[m, "cohort"] = name

rows = []
for ye in YEAR_ENDS + ["current"]:
    if ye == "current":
        act = u["status"].isin(["In Betrieb", "Vorübergehend stillgelegt"])
    else:
        t = pd.Timestamp(ye)
        act = (u["start"] <= t) & (u["stop"].isna() | (u["stop"] > t))
    g = u[act].groupby(["tech", "cohort"]).agg(size=("kw", "size"), net=("kw", "sum"), gross=("kw_brutto", "sum")).reset_index()
    for _, r in g.iterrows():
        rows.append({"tech": r.tech, "cohort": r.cohort, "year_end": ye,
                     "n_units": int(r["size"]), "capacity_MW": r["net"] / 1e3,
                     "capacity_brutto_MW": r["gross"] / 1e3})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs" / "tables" / "a6_cohort_capacity.csv", index=False)
tot = out.pivot_table(index="year_end", columns="tech", values="capacity_MW", aggfunc="sum")
print("Total installed MW by year-end\n", (tot / 1e3).round(2).rename(columns=lambda c: c + "_GW").to_string())
totb = out.pivot_table(index="year_end", columns="tech", values="capacity_brutto_MW", aggfunc="sum")
print("\nGross (Bruttoleistung) GW by year-end\n", (totb / 1e3).round(2).to_string())
print("\nBy cohort, year-end 2025 (MW)\n",
      out[out.year_end == "2025-12-31"].pivot(index="cohort", columns="tech", values="capacity_MW").round(0).to_string())
print("\nunits with unparseable start dropped:", int(u["start"].isna().sum()))
