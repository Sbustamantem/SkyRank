#!/usr/bin/env python3
r"""
baseline_weather.py
Signal test: does weather add predictive value on the aircraft-day dataset? (Guide A, section 7)

Input  (relative to the folder that holds this script):
    aircraft_day\aircraft_day_weather.csv.gz     made by build_weather_features.py
Output (in aircraft_day\):
    bucket_tables.csv                            event share by weather bucket, with Wilson 95% intervals
    weather_signal_results.csv                   ROC-AUC / PR-AUC with bootstrap intervals, per feature set and model
    weather_signal_paired.csv                    paired AUC differences against the baseline sets

What it does
  1. keeps aircraft-days with weather at both first-leg airports (fl_n_airports_wx == 2)
  2. bucket check: event share by weather bucket (before any model)
  3. leave-one-year-out models on six feature sets (B, W_compact, W_full, BW, A, AW), logistic and gradient boosting
  4. paired AUC differences, injury-only check, permutation test, and an automated pass/fail summary

Usage:  python baseline_weather.py [--boot 500] [--perm 200] [--exclude-years 2000 2005 2010 2016 2019] [path_to_csv.gz]
Needs:  pip install scikit-learn pandas numpy
"""
import argparse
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
BASE = Path(__file__).resolve().parent
OUT_DIR = BASE.parent / "csv"

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default=str(OUT_DIR / "aircraft_day_weather.csv.gz"))
ap.add_argument("--boot", type=int, default=500, help="bootstrap resamples")
ap.add_argument("--perm", type=int, default=200, help="label permutations for the permutation test")
ap.add_argument("--exclude-years", nargs="*", type=int, default=[], help="drop these years before analysis")
args = ap.parse_args()
RNG = np.random.default_rng(42)

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def paired_auc_diff(y, s_new, s_base, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); d = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() in (0, len(b)):
            continue
        d.append(roc_auc_score(y[b], s_new[b]) - roc_auc_score(y[b], s_base[b]))
    return float(np.mean(d)), np.percentile(d, [2.5, 97.5])


def bucket_table(df, col, q=5):
    b = pd.qcut(df[col], q=q, duplicates="drop")
    g = df.groupby(b, observed=True)["label"].agg(pos="sum", n="count").reset_index().rename(columns={col: "bucket"})
    g["bucket"] = g["bucket"].astype(str)
    g["pos_share"] = g["pos"] / g["n"]
    g["ratio_to_overall"] = g["pos_share"] / df["label"].mean()
    ci = [wilson(k, n) for k, n in zip(g["pos"], g["n"])]
    g["lo95"], g["hi95"] = [c[0] for c in ci], [c[1] for c in ci]
    g.insert(0, "variable", col)
    return g


def flag_table(df, col):
    g = df.groupby(col)["label"].agg(pos="sum", n="count").reset_index().rename(columns={col: "bucket"})
    g["bucket"] = g["bucket"].astype(str)
    g["pos_share"] = g["pos"] / g["n"]
    g["ratio_to_overall"] = g["pos_share"] / df["label"].mean()
    ci = [wilson(k, n) for k, n in zip(g["pos"], g["n"])]
    g["lo95"], g["hi95"] = [c[0] for c in ci], [c[1] for c in ci]
    g.insert(0, "variable", col)
    return g


def hhmm_to_min(x):
    x = pd.to_numeric(x, errors="coerce")
    return (x // 100) * 60 + (x % 100)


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


def loyo(kind, X, y, years):
    s = np.zeros(len(y))
    for yr in np.unique(years):
        te = years == yr
        s[te] = fit_predict(kind, X[~te], y[~te], X[te])
    return s


def boot_ci(y, s, fn, n):
    vals, idx = [], np.arange(len(y))
    for _ in range(n):
        b = RNG.choice(idx, len(idx), replace=True)
        if y[b].sum() in (0, len(b)):
            continue
        vals.append(fn(y[b], s[b]))
    return np.percentile(vals, [2.5, 97.5])


# ------------------------------------------------------------------ load and prepare
df = pd.read_csv(args.path)
need = ["fl_n_airports_wx", "label", "year", "fl_min_vsby", "fl_max_wind", "fl_min_ceiling", "fl_any_ts",
        "fl_any_fz", "fl_any_icing", "first_distance", "first_crs_elapsed", "first_crs_arr"]
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"Missing columns in {args.path}: {missing}")
if args.exclude_years:
    df = df[~df["year"].isin(args.exclude_years)]
n_all = len(df)
df = df[df["fl_n_airports_wx"] == 2].reset_index(drop=True)
print(f"Rows with weather at both first-leg airports: {len(df):,} of {n_all:,}")
print(pd.crosstab(df["year"], df["label"]).to_string(), "\n")

df["dep_min"] = hhmm_to_min(df["min_crs_dep"])
df["last_arr_min"] = hhmm_to_min(df["max_crs_arr"])
df["first_arr_min"] = hhmm_to_min(df["first_crs_arr"])
df["fl_min_ceiling_cap"] = df["fl_min_ceiling"].clip(upper=12000)     # 99,999 means no ceiling
df["fl_min_vsby_cap"] = df["fl_min_vsby"].clip(upper=10)

B = ["month", "day_of_week", "dep_min", "first_distance", "first_crs_elapsed", "first_arr_min"]
W_COMPACT = ["fl_min_vsby_cap", "fl_max_wind", "fl_min_ceiling_cap", "fl_any_ts", "fl_any_fz", "fl_any_icing"]
W_FULL = W_COMPACT + ["fl_max_gustiness", "fl_frac_ifr", "fl_any_snow", "fl_any_rain", "fl_min_tmpf", "fl_min_spread"]
A = ["month", "day_of_week", "dep_min", "last_arr_min", "n_legs", "total_distance", "mean_distance",
     "max_distance", "has_longhaul", "mean_crs_elapsed", "n_unique_airports"]
SETS = {"B": B, "W_compact": W_COMPACT, "W_full": W_FULL, "BW": B + W_COMPACT, "A": A, "AW": A + W_COMPACT}
SETS = {k: v for k, v in SETS.items() if all(c in df.columns for c in v)}
y = df["label"].values
years = df["year"].values

# ------------------------------------------------------------------ 1. bucket check
tables = []
for c in ["fl_min_vsby_cap", "fl_max_wind", "fl_min_ceiling_cap", "fl_frac_ifr", "fl_max_gustiness", "fl_min_tmpf"]:
    if c in df.columns:
        try:
            tables.append(bucket_table(df, c))
        except ValueError:
            print(f"  (bucket check skipped for {c}: too few distinct values)")
for c in ["fl_any_ts", "fl_any_fz", "fl_any_icing", "fl_any_snow", "fl_any_rain"]:
    if c in df.columns:
        tables.append(flag_table(df, c))
bt = pd.concat(tables, ignore_index=True)
bt.to_csv(OUT_DIR / "bucket_tables.csv", index=False)
print("BUCKET CHECK: positives share per bucket (overall share = %.4f). ratio_to_overall should rise toward bad weather." % y.mean())
print(bt.round(3).to_string(index=False), "\n")

# ------------------------------------------------------------------ 2. models
oof, rows = {}, []
for name, cols in SETS.items():
    X = df[cols].apply(pd.to_numeric, errors="coerce").values
    for kind in ["logistic", "gbm"]:
        s = loyo(kind, X, y, years)
        oof[(name, kind)] = s
        per_year = [roc_auc_score(y[years == yr], s[years == yr]) for yr in np.unique(years) if y[years == yr].sum() > 0]
        r_ci = boot_ci(y, s, roc_auc_score, args.boot)
        p_ci = boot_ci(y, s, average_precision_score, args.boot)
        rows.append({"features": name, "model": kind, "n_features": len(cols),
                     "ROC_AUC": round(roc_auc_score(y, s), 3), "ROC_lo": round(r_ci[0], 3), "ROC_hi": round(r_ci[1], 3),
                     "PR_AUC": round(average_precision_score(y, s), 3), "PR_lo": round(p_ci[0], 3), "PR_hi": round(p_ci[1], 3),
                     "years_above_0.5": f"{sum(a > 0.5 for a in per_year)}/{len(per_year)}",
                     "min_year_ROC": round(min(per_year), 2), "max_year_ROC": round(max(per_year), 2)})
res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "weather_signal_results.csv", index=False)
print(f"LEAVE-ONE-YEAR-OUT RESULTS (prevalence {y.mean():.4f}; PR-AUC of a random model equals the prevalence)")
print(res.to_string(index=False), "\n")

# ------------------------------------------------------------------ 3. paired differences
pairs = [("W_compact", "B"), ("BW", "B"), ("W_full", "B"), ("AW", "A")]
prow = []
for new, base in pairs:
    if (new, "logistic") not in oof or (base, "logistic") not in oof:
        continue
    for kind in ["logistic", "gbm"]:
        d, ci = paired_auc_diff(y, oof[(new, kind)], oof[(base, kind)], n=args.boot)
        prow.append({"new": new, "base": base, "model": kind, "delta_ROC_AUC": round(d, 3),
                     "lo": round(ci[0], 3), "hi": round(ci[1], 3)})
paired = pd.DataFrame(prow)
paired.to_csv(OUT_DIR / "weather_signal_paired.csv", index=False)
print("PAIRED ROC-AUC DIFFERENCES (new minus base; interval entirely above 0 means a real gain)")
print(paired.to_string(index=False), "\n")

# ------------------------------------------------------------------ 4. coefficients (interpretation only)
for name in ["W_compact", "BW"]:
    if name in SETS:
        cols = SETS[name]
        m = make_model("logistic").fit(df[cols].apply(pd.to_numeric, errors="coerce").values, y)
        coefs = pd.Series(m[-1].coef_[0], index=cols).sort_values()
        print(f"LOGISTIC COEFFICIENTS (standardized), {name}. Expected signs: lower visibility, lower ceiling, "
              f"stronger wind, thunderstorm, freezing, icing all raise the score.")
        print("  (so fl_min_vsby_cap and fl_min_ceiling_cap should be NEGATIVE; wind and the flags POSITIVE)")
        print(coefs.round(3).to_string(), "\n")

# ------------------------------------------------------------------ 5. injury-only check
inj = df["ev_highest_injury"].fillna("") if "ev_highest_injury" in df.columns else pd.Series("", index=df.index)
keep = ~((y == 1) & inj.isin(["NONE", "UNK", ""]).values)
inj_res = {}
if "BW" in SETS and keep.sum() > 0 and y[keep].sum() > 10:
    for name in ["B", "W_compact", "BW"]:
        s = oof[(name, "logistic")][keep]
        ci = boot_ci(y[keep], s, roc_auc_score, args.boot)
        inj_res[name] = (roc_auc_score(y[keep], s), ci[0], ci[1])
    print(f"INJURY-ONLY CHECK (positives limited to FATL, SERS, MINR: {int(y[keep].sum())} positives; logistic)")
    for k, (a, lo, hi) in inj_res.items():
        print(f"  {k:10s} ROC-AUC {a:.3f}  95% CI {lo:.3f} to {hi:.3f}")
    print()

# ------------------------------------------------------------------ 6. permutation test (logistic)
perm = {}
if args.perm > 0:
    for name in [n for n in ["W_compact", "BW"] if n in SETS]:
        X = df[SETS[name]].apply(pd.to_numeric, errors="coerce").values
        obs = roc_auc_score(y, oof[(name, "logistic")])
        null = []
        for _ in range(args.perm):
            yp = y.copy()
            for yr in np.unique(years):                      # shuffle labels within each year
                idx = np.where(years == yr)[0]
                yp[idx] = RNG.permutation(y[idx])
            null.append(roc_auc_score(yp, loyo("logistic", X, yp, years)))
        p = (1 + sum(v >= obs for v in null)) / (1 + len(null))
        perm[name] = (obs, np.percentile(null, 95), p)
    print(f"PERMUTATION TEST ({args.perm} shuffles of labels within year; logistic)")
    for k, (obs, p95, p) in perm.items():
        print(f"  {k:10s} observed ROC-AUC {obs:.3f}   95th percentile of shuffled {p95:.3f}   p = {p:.3f}")
    print()

# ------------------------------------------------------------------ 7. automated gate (Guide A, section 7.5)
def get(feat, model):
    r = res[(res["features"] == feat) & (res["model"] == model)]
    return r.iloc[0] if len(r) else None

print("GATE SUMMARY (tests 1 and 5 need your eyes: read the bucket tables and the coefficient signs above)")
w = get("W_compact", "logistic")
if w is not None:
    print(f"  Test 2  W_compact ROC-AUC lower bound above 0.5:  {'PASS' if w['ROC_lo'] > 0.5 else 'FAIL'}  ({w['ROC_AUC']} [{w['ROC_lo']}, {w['ROC_hi']}])")
pr = paired[(paired["new"] == "BW") & (paired["model"] == "logistic")]
if len(pr):
    r0 = pr.iloc[0]
    print(f"  Test 3  BW minus B interval above 0:              {'PASS' if r0['lo'] > 0 else 'FAIL'}  ({r0['delta_ROC_AUC']:+} [{r0['lo']:+}, {r0['hi']:+}])")
bw = get("BW", "logistic")
if bw is not None:
    a, b = map(int, bw["years_above_0.5"].split("/"))
    print(f"  Test 4  BW above 0.5 in at least 4 of 5 years:    {'PASS' if a >= 4 else 'FAIL'}  ({bw['years_above_0.5']})")
if "BW" in inj_res:
    a, lo, hi = inj_res["BW"]
    print(f"  Test 6  BW injury-only lower bound above 0.5:     {'PASS' if lo > 0.5 else 'FAIL'}  ({a:.3f} [{lo:.3f}, {hi:.3f}])")
if "W_compact" in perm:
    print(f"  Test 7  permutation p below 0.05 (W_compact):     {'PASS' if perm['W_compact'][2] < 0.05 else 'FAIL'}  (p = {perm['W_compact'][2]:.3f})")
print("\nSaved: bucket_tables.csv, weather_signal_results.csv, weather_signal_paired.csv in", OUT_DIR)
