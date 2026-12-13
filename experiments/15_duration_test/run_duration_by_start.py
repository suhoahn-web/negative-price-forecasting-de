"""A7 - Duration dependence by episode start time (revision).

Same episode-hour panel as run_duration_test.py (imported, not modified). Exit model:
logit(P(exit at age k | survived to k)) with age as a categorical factor (1, 2, 3, 4, 5+;
age 1 is the reference) against a constant hazard (intercept only).

Tests, per group:
  LR    likelihood-ratio test, categorical age vs constant hazard (4 df). The LR statistic
        assumes independent rows; it is reported alongside the cluster-robust Wald test.
  Wald  joint test that the four age coefficients are zero, errors clustered by episode.
Groups: all episodes; daytime-starting (first negative hour 08:00-16:59 Berlin, i.e. start
hour 8..16 inclusive); night-starting (all other start hours).
c(k) = conditional continuation probability = 1 - exit rate at age k (empirical, and the
model-implied value, which coincides for a saturated categorical model).

Output: outputs/tables/duration_by_start.csv, FINDINGS_by_start.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from src.features import build, load_hourly  # noqa: E402
from run_duration_test import episode_panel  # noqa: E402

AGES = ["1", "2", "3", "4", "5+"]


def analyse(panel: pd.DataFrame, group: str) -> list[dict]:
    p = panel.copy()
    p["agec"] = np.where(p.age >= 5, "5+", p.age.astype(str))
    dums = [f"age_{a}" for a in AGES[1:]]
    for a, c in zip(AGES[1:], dums):
        p[c] = (p.agec == a).astype(float)
    y = p["exit"].to_numpy()
    X1 = sm.add_constant(p[dums], has_constant="add")
    X0 = np.ones((len(p), 1))
    fam = sm.families.Binomial()
    m1 = sm.GLM(y, X1, family=fam).fit()
    m0 = sm.GLM(y, X0, family=fam).fit()
    lr = 2 * (m1.llf - m0.llf)
    lr_p = stats.chi2.sf(lr, len(dums))
    mc = sm.GLM(y, X1, family=fam).fit(cov_type="cluster", cov_kwds={"groups": p["episode"]})
    R = np.zeros((len(dums), X1.shape[1]))
    for i in range(len(dums)):
        R[i, i + 1] = 1
    w = mc.wald_test(R, scalar=True)
    rows = []
    for a in AGES:
        sub = p[p.agec == a]
        n = len(sub)
        exit_rate = float(sub.exit.mean()) if n else np.nan
        coef = mc.params.get(f"age_{a}", np.nan) if a != "1" else 0.0
        se = mc.bse.get(f"age_{a}", np.nan) if a != "1" else np.nan
        pv = mc.pvalues.get(f"age_{a}", np.nan) if a != "1" else np.nan
        rows.append({"group": group, "age": a, "n_at_risk": n, "n_exit": int(sub.exit.sum()),
                     "exit_rate": exit_rate, "c_k": 1 - exit_rate,
                     "coef_vs_age1": coef, "se_cluster": se, "p_cluster": pv,
                     "n_episodes": p.episode.nunique(), "n_obs": len(p),
                     "LR_stat": lr, "LR_df": len(dums), "LR_p": lr_p,
                     "Wald_cluster_stat": float(w.statistic), "Wald_cluster_p": float(w.pvalue),
                     "const_hazard": float(p.exit.mean())})
    return rows


def main() -> None:
    d, _ = build(load_hourly())
    panel = episode_panel(d)
    day = panel.start_hour.between(8, 16)
    rows = analyse(panel, "all") + analyse(panel[day], "day start 08-16") + \
        analyse(panel[~day], "night start")
    res = pd.DataFrame(rows)
    res.to_csv(PROJECT_ROOT / "outputs" / "tables" / "duration_by_start.csv", index=False)

    ck = res.pivot(index="age", columns="group", values="c_k").loc[AGES]
    nk = res.pivot(index="age", columns="group", values="n_at_risk").loc[AGES]
    tests = res.groupby("group")[["n_episodes", "n_obs", "LR_stat", "LR_p",
                                  "Wald_cluster_stat", "Wald_cluster_p"]].first()
    text = "\n".join([
        "# A7 - Duration dependence by start time\n",
        "Episode-hour panel from run_duration_test.episode_panel (Berlin hours, continuous series).",
        "Day start = first negative hour in 08-16 Berlin (start hour 8..16 inclusive); night start",
        "= all other start hours. Logit exit model, age categorical (1,2,3,4,5+; ref. age 1) vs",
        "constant hazard. LR assumes independent rows; Wald is cluster-robust by episode.\n",
        "## Conditional continuation probability c(k)\n", ck.round(3).to_markdown(), "",
        "\n## Rows at risk\n", nk.to_markdown(), "",
        "\n## Tests: categorical age vs constant hazard\n", tests.round(4).to_markdown(), ""])
    (Path(__file__).parent / "FINDINGS_by_start.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
