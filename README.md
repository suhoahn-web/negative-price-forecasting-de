# Negative electricity prices and the market premium in Germany

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21926317.svg)](https://doi.org/10.5281/zenodo.21926317)

Replication package for **"What do negative-price rules ask of renewable generators? Run-length
triggers, information at gate closure, and support design in Germany"** by Suho Ahn (School of Business and Technology
Management, KAIST).

The paper measures how long negative-price episodes last in the German day-ahead market,
forecasts the event that suspends the renewable market premium under § 51 of the Renewable
Energy Sources Act, and asks what such a forecast is worth to the parties who might act on it.

## What is here

```
src/                       feature and target construction, data retrieval, the persistence model
experiments/01 .. 25/      one directory per numbered experiment; each script's docstring states
                           its purpose and, where applicable, its pre-specified decision rule
data/raw/                  the exact data vintage used in the paper (parquet)
data/metadata/             retrieval timestamps and series lengths
outputs/tables/            result tables behind the tables of the paper and its appendix
outputs/figures/           figures; Figure_1..3_* are those of the revised manuscript
                           (experiment 25), fig1..fig4_* those of the first version
```

Experiments added in v2.0.0:

```
19_a6_mastr/               capacity by commissioning cohort from the Marktstammdatenregister, and the
                           generation (MWh) of each cohort exposed to negative hours and to its rule
20_exposure/               share of negative hours and episodes covered by each cohort's rule, from prices
21_small/                  small additions: gain from adding forecasts to the AR model, and LEAR scored
                           on three- and six-hour runs
22_bid_value/              value of the forecast-based day-ahead bid for each cohort
23_bootstrap/              block-bootstrap intervals for the decision-value results
24_verified_inputs/        results using only inputs whose publication before gate closure is verified
25_r1_figures/             Figures 1-3 of the revised manuscript
```

Two scripts were also added to existing folders: `14_load_shifting/run_shifting_vs_lear.py`
(classifier rule against a LEAR price-ranking rule) and `15_duration_test/run_duration_by_start.py`
(duration dependence by episode start time).

## Changes in v2.0.0

- Days, hours, months and years are now German delivery days (Europe/Berlin) instead of UTC
  days (`src/features.py`). All tables have been regenerated on this basis.
- The LEAR benchmark now uses all four calibration windows (56, 84, 364 and 728 days); in v1 the
  two short windows failed under current scikit-learn and were left empty
  (`experiments/10_lear/run_lear_benchmark.py`).
- New experiments 19-25 and their tables in `outputs/tables/`.

## Data

All series are public. Day-ahead prices, and day-ahead forecasts of load and of solar, onshore
wind and offshore wind generation for the German-Luxembourg (DE-LU) bidding zone, were retrieved
on **11 August 2026** from the Energy-Charts API operated by Fraunhofer ISE
(`api.energy-charts.info`), which republishes ENTSO-E Transparency Platform data under a
**CC BY 4.0** licence. Realised generation is included for one purpose only: it is the
deliberate oracle in the leakage audit (Appendix H.1, Table H1).

`data/metadata/energy_charts_retrieval.json` records the retrieval timestamp and the length of
each series.

**The archived parquet files are the experiment.** Re-running the download script will fetch the
current vintage of the same series, which will differ from what the paper used. Use the archived
files to reproduce the paper; use the script only if you want a later vintage.

## The estimation scheme, and why it is what it is

Classifiers are refitted **monthly**. The estimation window depends on the result:

- Forecast accuracy (Table 4, Appendix D, the Giacomini-White tests and calibration) uses models
  re-estimated monthly on a **rolling 730-day window** (`outputs/preds/rolling730/`).
- Bid value (Table 5, Figure 3, Appendix Tables E1-E6 and the bootstrap intervals) and flexible
  load (Table 6, Appendix G, Table E8) use models estimated on **all preceding data** (expanding
  window, `outputs/preds/monthly/`).
- Table E7 repeats the bid-value comparison with the rolling 730-day window.

The refit schedule and the window are two separate choices, and only one of them is about
computation.

The refit schedule is monthly rather than daily as a concession to cost; `experiments/11_recalibration/`
reports the pre-specified test that fixed it. The 730-day window is not a tuning choice: the
paper's primary test is Giacomini & White's (2006) test of conditional predictive ability, whose
asymptotics require the maximum estimation sample to stay finite as the out-of-sample count
grows. An expanding window does not satisfy that, so forecasts produced by one cannot be tested
this way. `experiments/08_infoset_dm/run_infoset_dm.py` documents this in `fit_block`.

**Passing `--window-days 730` is therefore required to reproduce the forecast-accuracy results.**
Omitting it produces the expanding-window forecasts (`outputs/preds/monthly/`) used for the bid
value and flexible load; the Giacomini-White inference is not valid for these.

## Environment

Python 3.13. Install dependencies with:

```
pip install -r requirements.txt
```

One dependency needs a note. The LEAR benchmark uses `epftoolbox`, the reference implementation
by Lago, Marcjasz, De Schutter and Weron, installed from GitHub:

```
pip install --no-deps --ignore-requires-python git+https://github.com/jeslago/epftoolbox.git
```

`--no-deps` avoids pulling TensorFlow, which the LEAR model does not use. Because that package's
`models/__init__.py` imports the TensorFlow-based DNN unconditionally,
`experiments/10_lear/run_lear_benchmark.py` loads the LEAR module directly by file path.
**No package source is modified.**

## Reproducing the paper

`reproduce_all.py` runs the v1 pipeline (experiments 01-18; `python reproduce_all.py --list`
shows its stages and runtimes) and is left as it was for v2.0.0. Experiments 19-25 are run
individually. The table below gives the order for the revised manuscript; run the steps in
numerical order, since later steps read predictions written by earlier ones.

| # | Command | Produces | Approx. runtime |
|---|---|---|---|
| 1 | `python src/data/download_energy_charts.py` | `data/raw/` (skip to use the archived vintage) | 20 min |
| 2 | `python experiments/02_episodes/analyze_episodes.py` | `episode_stats.csv`: Tables C1-C4 | 1 min |
| 3 | `python experiments/20_exposure/run_exposure.py` | `exposure_rules.csv`, `exposure_k.csv`: Table 3, Tables C1-C4 | 1 min |
| 4 | `python experiments/15_duration_test/run_duration_test.py` | `duration_dependence.csv`: Tables C5-C6 | 1 min |
| 5 | `python experiments/15_duration_test/run_duration_by_start.py` | `duration_by_start.csv`: Tables C5-C6 | 1 min |
| 6 | `python experiments/19_a6_mastr/cohort_capacity.py` | `a6_cohort_capacity.csv`: Table 3, Tables H2-H3 | needs MaStR |
| 7 | `python experiments/19_a6_mastr/exposure_mwh.py` | `a6_exposure_mwh.csv`: Table 3, Table C8 | needs MaStR |
| 8 | `python experiments/08_infoset_dm/run_infoset_dm.py --recal month --window-days 730` | `infoset_comparison_monthly_w730.csv`: Table 4, Tables D1-D2, D5; rolling-window predictions in `outputs/preds/rolling730/`, read by steps 10, 16 and 23 | 40 min |
| 9 | `python experiments/08_infoset_dm/run_infoset_dm.py --recal month` | expanding-window predictions in `outputs/preds/monthly/`, read by steps 17, 19-21 and 23 | 40 min |
| 10 | `python experiments/16_inference/run_gw_inference.py` | `gw_inference.csv`: Table D3 | 10 min |
| 11 | `python experiments/10_lear/run_lear_benchmark.py --forecast-only` | LEAR point forecasts | 2 h |
| 12 | `python experiments/10_lear/run_lear_benchmark.py --no-exog --out-suffix _noexog --forecast-only` | LEAR without exogenous inputs | 2 h |
| 13 | `python experiments/10_lear/score_lear.py` and `--suffix _noexog` | `lear_comparison.csv`, `lear_comparison_noexog.csv`: Table D6 | 2 min |
| 14 | `python experiments/21_small/run_small.py` | `a8_small.csv`: Table D6 | |
| 15 | `python experiments/13_load_only/run_load_only.py` | `load_only.csv`: Table D4 | 20 min |
| 16 | `python experiments/17_calibration/run_calibration.py` | `calibration.csv`: Table D7 | 2 min |
| 17 | `python experiments/22_bid_value/run_bid_value.py` | `a1_bid_value.csv`: Table 5, Tables E1-E5 | |
| 18 | `python experiments/09_costloss/run_costloss.py` | `costloss_breakeven.csv`: Table F1 | 15 min |
| 19 | `python experiments/14_load_shifting/run_shifting.py` | `load_shifting.csv`: Table 6, Tables G1-G2 | 2 min |
| 20 | `python experiments/14_load_shifting/run_shifting_vs_lear.py` | `load_shifting_vs_lear.csv`, `load_shifting_baseline_negshare.csv`: Table 6, Tables G1-G2 | |
| 21 | `python experiments/23_bootstrap/run_bootstrap.py` | `bootstrap_intervals.csv`: Table 5, Figure 3, Tables E1-E5 | |
| 22 | `python experiments/24_verified_inputs/run_loadonly_preds.py` and `--window-days 730` | predictions from prices and load only, in `outputs/preds_loadonly/` | |
| 23 | `python experiments/24_verified_inputs/run_verified_returns.py` | `a9_bid_value_verified.csv`: Tables E6-E7; `a9_load_shifting_verified.csv`: Table E8 | |
| 24 | `python experiments/18_amendment/run_amendment_test.py` | `amendment_test_regression.csv`: Table H4 | 1 min |
| 25 | `python experiments/25_r1_figures/make_figure_1.py`, `make_figure_2.py`, `make_figure_3.py` | Figures 1-3 | 1 min |

Runtimes are on six CPU cores; blank cells were not timed. **No GPU is required.** Steps 11 and
12 checkpoint to `outputs/preds/lear_ckpt*.parquet` and resume automatically if interrupted.

Steps 6 and 7 need a local download of the Marktstammdatenregister made with the `open-mastr`
package; the aggregated results are already in `outputs/tables/`, so the remaining steps run
without it.

`python experiments/07_leakage_audit/run_leakage_audit.py` runs the leakage audit of Appendix H.1
(Table H1). It reads realised generation from `data/raw/actuals_de.parquet` (or downloads it from
the Energy-Charts API if that file is missing) and writes its results to `AUDIT_NOTES.md` in its
folder.

Some outputs of v1 are not used in the revised manuscript. Their scripts are kept:
`experiments/11_recalibration/run_recal.py`
(`recalibration.csv`), `experiments/16_inference/run_gw_inference.py --preds monthly`
(Giacomini-White tests on the expanding-window predictions, `gw_inference_monthly.csv`) and `experiments/12_figures/make_figures.py`
(`fig1`-`fig4_*.png`).

Steps 8, 9, 11, 12 and 22 write intermediate per-observation predictions to `outputs/preds/` and
`outputs/preds_loadonly/`, which are not tracked here because they are large and fully
regenerable.

## A note on the metric column name

The result tables carry a column called `PR_AUC`. It holds **average precision**, computed by
`sklearn.metrics.average_precision_score`, which is a precision-weighted sum of the recall
increments rather than an interpolated integral of the precision-recall curve. No script in this
package integrates that curve. The manuscript calls the quantity average precision (AP) for that
reason; the column name is left alone so that archived result files stay readable by the scripts
that wrote them.

## Determinism

All estimators are seeded (`SEED = 42`). The neural experiment in `experiments/05_diagnosis/`
runs three seeds and reports the spread rather than a single value. The stationary block
bootstrap in `experiments/16_inference/` uses the same seed and 5,000 replications.

## Notes on reading the code

Several scripts record a decision rule in their module docstring that was fixed **before** the
run, and report the outcome against it whether or not it favoured the hypothesis. See
`experiments/05_diagnosis/run_lookback_diagnosis.py`, `experiments/08_infoset_dm/`,
`experiments/11_recalibration/` and `experiments/13_load_only/`.

Three corrections made during the work are documented in the code:
`experiments/09_costloss/run_costloss.py` explains a train/validation leak in the threshold
tuner; `src/features.py` explains why the autoregressive benchmark was initially handicapped by
D-2 lags; and `experiments/08_infoset_dm/run_infoset_dm.py` explains why the estimation window
changed from expanding to rolling.

## Licence

Code: MIT (see `LICENSE`).
Data: CC BY 4.0, Fraunhofer ISE / Energy-Charts, republishing ENTSO-E Transparency data. See
`data/README.md`.

The capacity tables by commissioning cohort (`outputs/tables/a6_*.csv`) are aggregates derived
from the Marktstammdatenregister of the Bundesnetzagentur, licensed under "Datenlizenz
Deutschland - Namensnennung - Version 2.0" (dl-de/by-2-0). The raw register is not
redistributed here; `experiments/19_a6_mastr/` reads the bulk export downloaded with the
`open-mastr` package (by default to `~/.open-MaStR/data/sqlite/open-mastr.db`).

Data taken directly from the ENTSO-E Transparency Platform need your own API token, supplied in
the environment variable `ENTSOE_TOKEN`; they are not redistributed here.

## Citation

Cite the archived deposit:

> Ahn, S. (2026). *Replication package for "What do negative-price rules ask of renewable
> generators? Run-length triggers, information at gate closure, and support design in Germany"*
> [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.21926317

That is the **concept DOI**, and it is the one the manuscript cites. It always resolves to the
most recent archived release, so it does not go stale when the package is revised. Every release
also carries its own version DOI for anyone who needs to pin an exact snapshot; those are listed
on the Zenodo page rather than here, because a version DOI is minted at the moment a release is
cut and so cannot be written into the release it identifies. `CITATION.cff` records the concept
DOI in machine-readable form.
