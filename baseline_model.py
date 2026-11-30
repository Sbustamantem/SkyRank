#!/usr/bin/env python3
"""
baseline_model.py
Leave-one-year-out baseline on aircraft_day_all.csv.gz.

Usage:  python baseline_model.py [path_to_csv.gz]
        Default input: aircraft_day\aircraft_day_all.csv.gz next to this script.
        Output: aircraft_day\baseline_results.csv
Needs:  pip install scikit-learn pandas numpy

Feature sets
  A_all_scheduled : every scheduled feature (may contain after-the-event contamination)
  B_first_leg     : only what is known when the day starts (safe set)
  C_n_cancelled   : leak check ONLY (should score high if the leak is real)
  D_n_legs        : exposure-only reference
Models: logistic regression (scaled, class-weighted) and shallow gradient boosting.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42)
BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "aircraft_day"
path = sys.argv[1] if len(sys.argv) > 1 else str(OUT_DIR / "aircraft_day_all.csv.gz")
df = pd.read_csv(path)

def hhmm_to_min(x):
    x = pd.to_numeric(x, errors="coerce")
    return (x // 100) * 60 + (x % 100)

# Derived columns
df["dep_min"] = hhmm_to_min(df["min_crs_dep"])
df["last_arr_min"] = hhmm_to_min(df["max_crs_arr"])
if "first_crs_arr" in df.columns:
    df["first_arr_min"] = hhmm_to_min(df["first_crs_arr"])

FEATURE_SETS = {
    "A_all_scheduled": ["month", "day_of_week", "dep_min", "last_arr_min", "n_legs", "total_distance",
                        "mean_distance", "max_distance", "has_longhaul", "mean_crs_elapsed",
                        "n_unique_airports"],
    "B_first_leg": ["month", "day_of_week", "dep_min", "first_distance", "first_crs_elapsed",
                    "first_arr_min"],
    "C_n_cancelled": ["n_cancelled"],
    "D_n_legs": ["n_legs"],
}
for name, cols in list(FEATURE_SETS.items()):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Skipping {name}: missing columns {missing}")
        del FEATURE_SETS[name]

def make_model(kind):
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=0)

def fit_predict(kind, Xtr, ytr, Xte):
    m = make_model(kind)
    if kind == "gbm":
        m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]

def boot_ci(y, s, fn, n=1000):
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = RNG.choice(idx, len(idx), replace=True)
        if y[b].sum() == 0 or y[b].sum() == len(b):
            continue
        vals.append(fn(y[b], s[b]))
    return np.percentile(vals, [2.5, 97.5])

y_all = df["label"].values
prev = y_all.mean()
print(f"Rows {len(df):,}  positives {int(y_all.sum())}  prevalence {prev:.4f}  "
      f"(PR-AUC of a random model = {prev:.4f})\n")

years = sorted(df["year"].unique())
rows = []
for fs_name, cols in FEATURE_SETS.items():
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    for kind in ["logistic", "gbm"]:
        scores = np.zeros(len(df))
        per_year = []
        for yr in years:
            te = (df["year"] == yr).values
            scores[te] = fit_predict(kind, X[~te], y_all[~te], X[te])
            if y_all[te].sum() > 0:
                per_year.append(roc_auc_score(y_all[te], scores[te]))
        roc = roc_auc_score(y_all, scores)
        pr = average_precision_score(y_all, scores)
        roc_ci = boot_ci(y_all, scores, roc_auc_score)
        pr_ci = boot_ci(y_all, scores, average_precision_score)
        rows.append({"features": fs_name, "model": kind,
                     "ROC_AUC": round(roc, 3), "ROC_95CI": f"{roc_ci[0]:.2f}-{roc_ci[1]:.2f}",
                     "PR_AUC": round(pr, 3), "PR_95CI": f"{pr_ci[0]:.3f}-{pr_ci[1]:.3f}",
                     "min_year_ROC": round(min(per_year), 2), "max_year_ROC": round(max(per_year), 2)})

res = pd.DataFrame(rows)
print("Leave-one-year-out results (pooled out-of-fold predictions)")
print(res.to_string(index=False))
res.to_csv(OUT_DIR / "baseline_results.csv", index=False)

# Standardized logistic coefficients on all data (interpretation only)
for fs_name in ["A_all_scheduled", "B_first_leg"]:
    if fs_name in FEATURE_SETS:
        cols = FEATURE_SETS[fs_name]
        m = make_model("logistic").fit(df[cols].apply(pd.to_numeric, errors="coerce"), y_all)
        coefs = pd.Series(m[-1].coef_[0], index=cols).sort_values()
        print(f"\nLogistic coefficients (standardized), {fs_name}")
        print(coefs.round(3).to_string())

print("\nHow to read: ROC-AUC 0.5 = no signal. PR-AUC should be compared with the "
      f"prevalence {prev:.4f}. If A >> B and C is high, the extra score in A is likely "
      "after-the-event contamination.")
print(f"Saved {OUT_DIR / 'baseline_results.csv'}")
