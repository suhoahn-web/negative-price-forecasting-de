"""A9 - Out-of-sample probabilities from inputs whose pre-gate publication is fixed by law.

Feature set: calendar + D-1 prices + day-ahead LOAD forecast only (Art. 6(1)(b) of Regulation
(EU) No 543/2013 fixes its deadline at two hours before day-ahead gate closure). The wind and
solar forecast (deadline 18:00 Brussels time on D-1, Art. 14(2)(d)) is excluded.

Same models, seeds, monthly refit and carry-forward rule as experiments/08_infoset_dm; the
functions are imported from there, only the feature set differs.
Usage: python run_loadonly_preds.py [--window-days 730]
Output: outputs/preds_loadonly/<monthly|rolling730>/<task>_<year>.parquet
"""
import argparse, importlib.util, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("infoset", ROOT / "experiments/08_infoset_dm/run_infoset_dm.py")
I = importlib.util.module_from_spec(spec); spec.loader.exec_module(I)
from src.features import FEATURES_AR_D1, FEATURES_CAL, FEATURES_FC_LOAD_ONLY, build, load_hourly

ap = argparse.ArgumentParser(); ap.add_argument("--window-days", type=int, default=None)
a = ap.parse_args()
I.FEATURE_SETS = {"cal+AR(D-1)+load only": FEATURES_CAL + FEATURES_AR_D1 + FEATURES_FC_LOAD_ONLY}
out = ROOT / "outputs" / "preds_loadonly" / (f"rolling{a.window_days}" if a.window_days else "monthly")
out.mkdir(parents=True, exist_ok=True)
d, _ = build(load_hourly())
rows = []
for tgt in ("y_neg", "y_run3", "y_run4", "y_run6"):
    I.run_task(d, tgt, "hour", rows, out, "month", a.window_days)
import pandas as pd
pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
print("DONE")
