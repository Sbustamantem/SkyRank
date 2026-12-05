#!/usr/bin/env python3
r"""
confirm_wind.py
Pre-specified confirmatory test (see confirmatory_plan.md): are aircraft-days with a recorded accident or
incident associated with stronger wind at their first-leg airports than comparable aircraft-days without one?

Input  (relative to the folder that holds this script):
    aircraft_day\aircraft_day_weather.csv.gz
Output:
    aircraft_day\confirmatory_results.csv

The pilot years (2000, 2005, 2010, 2016, 2019) are excluded: they motivated the hypothesis, so they cannot confirm it.

Method (stratified rank test)
  - Strata = year x carrier. Inside each stratum every aircraft-day gets a percentile rank of fl_max_wind.
  - Under "no association" the average percentile of the positives is 0.5.
  - Statistic T = average percentile of the positives. One-sided test: T above 0.5 means stronger wind.
  - p-values: normal approximation (finite-population variance) and a Monte Carlo permutation of the labels within strata.

Usage:  python confirm_wind.py [--perm 5000] [--seed 1] [--posthoc]
Needs:  pip install pandas numpy scipy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE.parent / "csv"
PILOT_YEARS = [2000, 2005, 2010, 2016, 2019]

ap = argparse.ArgumentParser()
ap.add_argument("--file", default=str(OUT_DIR / "aircraft_day_weather.csv.gz"))
ap.add_argument("--perm", type=int, default=5000, help="Monte Carlo permutations")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--posthoc", action="store_true", help="add the labelled post-hoc seasonality checks (S7, S8)")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)


def stratified_rank_test(d, col, strata_cols, n_perm):
    """One-sided stratified rank test. d needs columns label, col and the strata columns."""
    d = d.dropna(subset=[col]).copy()
    d["_s"] = d[strata_cols].astype(str).agg("|".join, axis=1)
    g = d.groupby("_s")[col]
    d["_pct"] = (g.rank(method="average") - 0.5) / g.transform("count")
    st = d.groupby("_s").agg(n=("label", "size"), k=("label", "sum"), mean_pct=("_pct", "mean"),
                             var_pct=("_pct", lambda x: x.var(ddof=0)))
    st = st[(st["k"] > 0) & (st["k"] < st["n"]) & (st["n"] > 1)]
    d = d[d["_s"].isin(st.index)]
    if len(st) == 0 or d["label"].sum() == 0:
        return None
    K = int(st["k"].sum())
    obs_sum = d.loc[d["label"] == 1, "_pct"].sum()
    exp_sum = float((st["k"] * st["mean_pct"]).sum())
    var_sum = float((st["k"] * (st["n"] - st["k"]) / (st["n"] - 1) * st["var_pct"]).sum())
    se = np.sqrt(var_sum) / K
    z = (obs_sum - exp_sum) / np.sqrt(var_sum)
    effect = (obs_sum - exp_sum) / K
    # Monte Carlo permutation of the labels within strata
    codes = d["_s"].astype("category").cat.codes.values
    pct = d["_pct"].values
    sizes = np.bincount(codes)
    k_by = d.groupby(codes)["label"].sum().values.astype(int)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pos_in = np.arange(len(d)) - np.repeat(starts, sizes)
    sel = pos_in < np.repeat(k_by, sizes)
    ge = 0
    for _ in range(n_perm):
        order = np.lexsort((rng.random(len(d)), codes))
        ge += pct[order][sel].sum() >= obs_sum - 1e-9
    return {"n_rows": len(d), "positives": K, "mean_pct_positives": 0.5 + effect, "effect": effect,
            "ci_lo": effect - 1.96 * se, "ci_hi": effect + 1.96 * se, "z": z,
            "p_normal": 1 - norm.cdf(z), "p_mc": (1 + ge) / (1 + n_perm), "se": se}


# ---------------------------------------------------------------- load and restrict
df = pd.read_csv(args.file)
need = ["label", "year", "carrier", "fl_max_wind", "fl_max_gustiness", "fl_n_obs", "fl_n_airports_wx", "first_origin"]
missing = [c for c in need if c not in df.columns]
if missing:
    sys.exit(f"Missing columns: {missing}")
df = df[~df["year"].isin(PILOT_YEARS)].copy()
print("PRE-SPECIFIED PRIMARY TEST: fl_max_wind, positives vs negatives within year x carrier, one-sided, alpha 0.05")
print(f"Pilot years excluded: {PILOT_YEARS}. Rows: {len(df):,}, positives: {int(df['label'].sum())}\n")
print("Positives per year (design information, not a result):")
print(df.groupby("year")["label"].sum().to_string(), "\n")

STR = ["year", "carrier"]
primary = df                                  # the primary test uses every non-pilot row
rows = []

def add(name, role, d, col, strata, note=""):
    r = stratified_rank_test(d, col, strata, args.perm)
    if r is None:
        print(f"  {name}: not enough informative strata")
        return
    r.update({"analysis": name, "role": role, "note": note})
    rows.append(r)

add("P1 wind (all non-pilot years)", "PRIMARY", primary, "fl_max_wind", STR)
add("S0 gust spread (fl_max_gustiness)", "secondary (no claim)", primary, "fl_max_gustiness", STR)
add("S1 exclude 2020-2021", "sensitivity", primary[~primary["year"].isin([2020, 2021])], "fl_max_wind", STR)
add("S2 exclude 2022 onward", "sensitivity", primary[primary["year"] < 2022], "fl_max_wind", STR)
inj = primary["ev_highest_injury"].fillna("") if "ev_highest_injury" in primary.columns else pd.Series("", index=primary.index)
add("S3 injury positives only (FATL, SERS, MINR)", "sensitivity",
    primary[~((primary["label"] == 1) & inj.isin(["NONE", "UNK", ""]))], "fl_max_wind", STR)
add("S4 both first-leg airports observed", "sensitivity", primary[primary["fl_n_airports_wx"] == 2], "fl_max_wind", STR)

# S5: strata also by observation-count tercile (more observations can mean a higher maximum)
p5 = primary.dropna(subset=["fl_n_obs"]).copy()
p5["_obs_tercile"] = p5.groupby("year")["fl_n_obs"].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=False))
add("S5 strata also by observation-count tercile", "sensitivity", p5, "fl_max_wind", STR + ["_obs_tercile"])

# S6: wind relative to the usual wind at that airport (mean of the negatives at the same first-leg origin, leave-one-out)
p6 = primary.copy()
neg = p6[p6["label"] == 0].groupby("first_origin")["fl_max_wind"].agg(_sum="sum", _cnt="count")
p6 = p6.join(neg, on="first_origin")
own = (p6["label"] == 0)
p6["_sum"] = p6["_sum"] - np.where(own, p6["fl_max_wind"].fillna(0), 0)
p6["_cnt"] = p6["_cnt"] - own.astype(int)
p6["wind_vs_airport"] = p6["fl_max_wind"] - p6["_sum"] / p6["_cnt"]
p6.loc[p6["_cnt"] < 15, "wind_vs_airport"] = np.nan
add("S6 wind relative to the airport's usual wind", "sensitivity", p6, "wind_vs_airport", STR,
    "removes the 'windy airport' effect")

if args.posthoc:
    # POST-HOC checks, added after the primary result was known: wind has a strong seasonal cycle, so a season
    # confound (events more common in windy seasons) is checked by comparing days only within the same season.
    if "month" not in df.columns:
        print("  post-hoc checks skipped: no 'month' column")
    else:
        ph = primary.copy()
        ph["_season"] = ph["month"].map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3})
        add("S7 (post-hoc) strata also by season", "post-hoc", ph, "fl_max_wind", STR + ["_season"],
            "compares days within the same season")
        neg7 = ph[ph["label"] == 0].groupby(["first_origin", "_season"])["fl_max_wind"].agg(_sum="sum", _cnt="count")
        ph = ph.join(neg7, on=["first_origin", "_season"])
        own = (ph["label"] == 0)
        ph["_sum"] = ph["_sum"] - np.where(own, ph["fl_max_wind"].fillna(0), 0)
        ph["_cnt"] = ph["_cnt"] - own.astype(int)
        ph["wind_vs_airport_season"] = ph["fl_max_wind"] - ph["_sum"] / ph["_cnt"]
        ph.loc[ph["_cnt"] < 15, "wind_vs_airport_season"] = np.nan
        add("S8 (post-hoc) wind relative to the airport's usual wind in that season", "post-hoc", ph,
            "wind_vs_airport_season", STR, "removes airport and seasonal wind differences")

res = pd.DataFrame(rows)[["analysis", "role", "n_rows", "positives", "mean_pct_positives", "effect", "ci_lo", "ci_hi",
                          "z", "p_normal", "p_mc", "note"]]
res.round(4).to_csv(OUT_DIR / "confirmatory_results.csv", index=False)

pd.set_option("display.width", 200)
show = res.drop(columns=["note"]).round(4)
print("RESULTS (mean_pct_positives: average within-stratum percentile of the positives; 0.5 = no association)")
print(show.to_string(index=False), "\n")

p = res.iloc[0]
K = int(p["positives"]); se = 0.2887 / np.sqrt(K)
print(f"Minimum detectable shift at 80% power (one-sided 5%): about {(1.645 + 0.842) * se:.3f} above 0.5 "
      f"(with {K} positives).")
print("\nDECISION RULE (fixed in advance): the null is rejected only if the PRIMARY one-sided Monte Carlo p-value is below 0.05.")
verdict = "REJECT the null: stronger wind is associated with events" if p["p_mc"] < 0.05 else "DO NOT reject the null: no detectable association"
print(f"PRIMARY RESULT: {verdict}  (mean percentile {p['mean_pct_positives']:.3f}, 95% CI of the shift {p['ci_lo']:+.3f} to {p['ci_hi']:+.3f}, p = {p['p_mc']:.4f})")
print("Sensitivity and secondary rows are for robustness only; they are not new tests of the hypothesis.")
print("Saved:", OUT_DIR / "confirmatory_results.csv")
