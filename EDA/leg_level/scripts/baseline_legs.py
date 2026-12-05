#!/usr/bin/env python3
r"""
baseline_legs.py
================
Leg-level baseline and weather signal evaluation (Plan B Step 8).

Reads (read-only):
    leg_level\leg_level_all.csv.gz

Outputs (in --out-dir, default leg_level\):
    leg_baseline_results.csv       LOYO ROC-AUC / PR-AUC with bootstrap 95% CIs
    leg_baseline_paired.csv        paired delta-ROC-AUC vs schedule baselines
    leg_baseline_sensitivity.csv   Tier A, A+B, All, injury-only, non-pilot, complete-wx

Feature sets (EPV-safe: 3-13 features for 304-658 positives):
    S_core        : pure pre-departure schedule & airport size (no leg_index_in_day)
    S_full        : S_core + leg_index_in_day
    W_wind_only   : origin/dest wind & gustiness before departure (3 features)
    W_dep         : forecast-feasible origin + dest weather before departure (6 features)
    W_arr         : origin before departure + dest at arrival (6 features; diagnostic)
    SW_dep        : S_core + W_dep (main forecast-feasible model)
    SW_arr        : S_core + W_arr (diagnostic conditions model)
    SW_dep_legidx : S_full + W_dep

Usage:
    python baseline_legs.py
    python baseline_legs.py --boot 500 --perm 200
    python baseline_legs.py --exclude-years 2000 2005 2010 2016 2019
"""
from __future__ import annotations

import argparse
import sys
import time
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
CSV_DIR = BASE.parent / "csv"
DEFAULT_IN = CSV_DIR / "leg_level_all.csv.gz"
DEFAULT_OUT_DIR = CSV_DIR
PILOT_YEARS = [2000, 2005, 2010, 2016, 2019]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create cyclical time encodings, log transforms, and capped weather columns."""
    out = df.copy()
    out["dep_hour_sin"] = np.sin(2.0 * np.pi * pd.to_numeric(out["dep_hour_local"], errors="coerce") / 24.0)
    out["dep_hour_cos"] = np.cos(2.0 * np.pi * pd.to_numeric(out["dep_hour_local"], errors="coerce") / 24.0)
    m0 = pd.to_numeric(out["month"], errors="coerce") - 1.0
    out["month_sin"] = np.sin(2.0 * np.pi * m0 / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * m0 / 12.0)
    out["log_origin_dep_count"] = np.log1p(pd.to_numeric(out["origin_dep_count"], errors="coerce").clip(lower=0))
    out["log_distance_mi"] = np.log1p(pd.to_numeric(out["distance_mi"], errors="coerce").clip(lower=0))

    for pfx in ("wo_dep", "wd_dep", "wd_arr"):
        c_col, v_col = f"{pfx}_ceiling_ft", f"{pfx}_vsby"
        if c_col in out.columns:
            out[f"{pfx}_ceiling_cap"] = pd.to_numeric(out[c_col], errors="coerce").clip(upper=12000)
        if v_col in out.columns:
            out[f"{pfx}_vsby_cap"] = pd.to_numeric(out[v_col], errors="coerce").clip(upper=10)
    return out


S_CORE = [
    "dep_hour_sin",
    "dep_hour_cos",
    "log_distance_mi",
    "month_sin",
    "month_cos",
    "log_origin_dep_count",
]
S_FULL = S_CORE + ["leg_index_in_day"]
W_WIND_ONLY = ["wo_dep_wind_eff", "wo_dep_gustiness", "wd_dep_wind_eff"]
W_DEP = [
    "wo_dep_wind_eff",
    "wo_dep_gustiness",
    "wo_dep_flight_cat",
    "wo_dep_ts",
    "wd_dep_wind_eff",
    "wd_dep_flight_cat",
]
W_ARR = [
    "wo_dep_wind_eff",
    "wo_dep_gustiness",
    "wo_dep_flight_cat",
    "wo_dep_ts",
    "wd_arr_wind_eff",
    "wd_arr_flight_cat",
]

FEATURE_SETS: dict[str, list[str]] = {
    "S_core": S_CORE,
    "S_full": S_FULL,
    "W_wind_only": W_WIND_ONLY,
    "W_dep": W_DEP,
    "W_arr": W_ARR,
    "SW_dep": S_CORE + W_DEP,
    "SW_arr": S_CORE + W_ARR,
    "SW_dep_legidx": S_FULL + W_DEP,
}


def make_model(kind: str):
    """Return penalized logistic regression or strongly regularized shallow GBM."""
    if kind == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        )
    return HistGradientBoostingClassifier(
        max_depth=2,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=50,
        l2_regularization=2.0,
        random_state=0,
    )


def fit_predict(kind: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    m = make_model(kind)
    if kind == "gbm":
        m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def loyo_scores(kind: str, X: np.ndarray, y: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions via leave-one-year-out cross-validation."""
    scores = np.zeros(len(y), dtype=float)
    for yr in np.unique(years):
        te = years == yr
        if y[~te].sum() == 0:
            scores[te] = 0.5
            continue
        scores[te] = fit_predict(kind, X[~te], y[~te], X[te])
    return scores


def boot_ci(y: np.ndarray, s: np.ndarray, fn, n: int, rng: np.random.Generator) -> tuple[float, float]:
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() in (0, len(b)):
            continue
        vals.append(fn(y[b], s[b]))
    if not vals:
        return np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_auc_diff(
    y: np.ndarray,
    s_new: np.ndarray,
    s_base: np.ndarray,
    n: int,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    diffs = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() in (0, len(b)):
            continue
        diffs.append(roc_auc_score(y[b], s_new[b]) - roc_auc_score(y[b], s_base[b]))
    if not diffs:
        return np.nan, (np.nan, np.nan)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), (float(lo), float(hi))


def eval_subset(
    sub_df: pd.DataFrame,
    sets: dict[str, list[str]],
    boot_n: int,
    rng: np.random.Generator,
    kinds: tuple[str, ...] = ("logistic",),
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Run LOYO evaluation across feature sets and model types on sub_df."""
    y = sub_df["label"].values
    years = sub_df["year"].values
    oof: dict[tuple[str, str], np.ndarray] = {}
    rows = []

    for name, cols in sets.items():
        X = sub_df[cols].apply(pd.to_numeric, errors="coerce").values
        for kind in kinds:
            s = loyo_scores(kind, X, y, years)
            oof[(name, kind)] = s
            per_year = [
                roc_auc_score(y[years == yr], s[years == yr])
                for yr in np.unique(years)
                if 0 < y[years == yr].sum() < (years == yr).sum()
            ]
            r_lo, r_hi = boot_ci(y, s, roc_auc_score, boot_n, rng)
            p_lo, p_hi = boot_ci(y, s, average_precision_score, boot_n, rng)
            rows.append({
                "features": name,
                "model": kind,
                "n_features": len(cols),
                "n_rows": len(sub_df),
                "n_pos": int(y.sum()),
                "ROC_AUC": round(float(roc_auc_score(y, s)), 4),
                "ROC_lo": round(r_lo, 4),
                "ROC_hi": round(r_hi, 4),
                "PR_AUC": round(float(average_precision_score(y, s)), 4),
                "PR_lo": round(p_lo, 4),
                "PR_hi": round(p_hi, 4),
                "years_above_0.5": f"{sum(a > 0.5 for a in per_year)}/{len(per_year)}",
                "min_year_ROC": round(float(min(per_year)), 3) if per_year else np.nan,
                "max_year_ROC": round(float(max(per_year)), 3) if per_year else np.nan,
            })

    return pd.DataFrame(rows), oof


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Evaluate Plan B leg-level baseline and weather models.")
    ap.add_argument("--in", dest="in_path", default=str(DEFAULT_IN), help="Input leg_level_all.csv.gz")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory (default: leg_level/)")
    ap.add_argument("--boot", type=int, default=500, help="Bootstrap resamples (default: 500)")
    ap.add_argument("--perm", type=int, default=200, help="Within-year label permutations (default: 200; 0=skip)")
    ap.add_argument("--split-year", type=int, default=2016, help="Temporal holdout test start year (default: 2016)")
    ap.add_argument("--exclude-years", nargs="*", type=int, default=[], help="Optional years to exclude")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)
    if not in_path.exists():
        sys.exit(f"Missing input file: {in_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(in_path, dtype={"ev_id": str, "tier": str, "ev_highest_injury": str}, low_memory=False)
    for c in ("ev_id", "tier", "ev_highest_injury"):
        if c in df.columns:
            df[c] = df[c].fillna("")

    if args.exclude_years:
        df = df[~df["year"].isin(args.exclude_years)].reset_index(drop=True)

    df = add_derived_features(df)
    sets = {k: v for k, v in FEATURE_SETS.items() if all(c in df.columns for c in v)}
    if not sets:
        sys.exit("No valid feature sets available in input file.")

    y = df["label"].values
    years = df["year"].values
    prev = float(y.mean())
    print("=" * 72)
    print("Leg-level model evaluation (Plan B Step 8)")
    print("=" * 72)
    print(f"Input: {in_path}")
    print(f"Rows: {len(df):,}  Positives: {int(y.sum())}  Prevalence: {prev:.4f} (random PR-AUC = {prev:.4f})")
    print("Positives by tier:", df.loc[df["label"] == 1, "tier"].value_counts().to_dict(), "\n")

    # --------------------------------------------------------- 1. LOYO primary
    res, oof = eval_subset(df, sets, args.boot, rng, kinds=("logistic", "gbm"))
    res_path = out_dir / "leg_baseline_results.csv"
    res.to_csv(res_path, index=False)
    print("1) LEAVE-ONE-YEAR-OUT RESULTS (all rows, fold-median imputation + missing indicators)")
    print(res.to_string(index=False), "\n")

    # --------------------------------------------------------- 2. Paired comparisons
    pairs = [
        ("W_wind_only", "S_core"),
        ("W_dep", "S_core"),
        ("W_arr", "S_core"),
        ("SW_dep", "S_core"),
        ("SW_arr", "S_core"),
        ("SW_dep_legidx", "S_full"),
    ]
    prows = []
    for new, base in pairs:
        if (new, "logistic") not in oof or (base, "logistic") not in oof:
            continue
        for kind in ("logistic", "gbm"):
            d, (lo, hi) = paired_auc_diff(y, oof[(new, kind)], oof[(base, kind)], n=args.boot, seed=args.seed)
            prows.append({
                "new": new,
                "base": base,
                "model": kind,
                "delta_ROC_AUC": round(d, 4),
                "lo": round(lo, 4),
                "hi": round(hi, 4),
            })
    paired = pd.DataFrame(prows)
    paired_path = out_dir / "leg_baseline_paired.csv"
    paired.to_csv(paired_path, index=False)
    print("2) PAIRED ROC-AUC DIFFERENCES (new minus base; 95% CI entirely > 0 indicates gain)")
    print(paired.to_string(index=False), "\n")

    # --------------------------------------------------------- 3. Temporal holdout
    tr = years < args.split_year
    te = years >= args.split_year
    if tr.sum() > 0 and te.sum() > 0 and y[tr].sum() > 0 and y[te].sum() > 0:
        trows = []
        for name, cols in sets.items():
            X = df[cols].apply(pd.to_numeric, errors="coerce").values
            for kind in ("logistic", "gbm"):
                s_te = fit_predict(kind, X[tr], y[tr], X[te])
                lo, hi = boot_ci(y[te], s_te, roc_auc_score, args.boot, rng)
                trows.append({
                    "features": name,
                    "model": kind,
                    "train_pos": int(y[tr].sum()),
                    "test_pos": int(y[te].sum()),
                    "test_ROC_AUC": round(float(roc_auc_score(y[te], s_te)), 4),
                    "ROC_lo": round(lo, 4),
                    "ROC_hi": round(hi, 4),
                    "test_PR_AUC": round(float(average_precision_score(y[te], s_te)), 4),
                })
        tdf = pd.DataFrame(trows)
        print(f"3) TEMPORAL HOLDOUT (train < {args.split_year}, test >= {args.split_year})")
        print(tdf.to_string(index=False), "\n")

    # --------------------------------------------------------- 4. Standardized logistic coefs
    print("4) STANDARDIZED LOGISTIC COEFFICIENTS (fit on all rows, interpretation only)")
    for name in [n for n in ("SW_dep", "SW_arr") if n in sets]:
        cols = sets[name]
        X = df[cols].apply(pd.to_numeric, errors="coerce").values
        m = make_model("logistic").fit(X, y)
        imp = m[0]
        names = list(cols)
        if getattr(imp, "indicator_", None) is not None and imp.indicator_.features_.size > 0:
            names += [f"miss_{cols[i]}" for i in imp.indicator_.features_]
        coefs = pd.Series(m[-1].coef_[0], index=names).sort_values()
        print(f"  {name}:")
        print(coefs.round(3).to_string())
        print()

    # --------------------------------------------------------- 5. Sensitivity analyses
    inj = df["ev_highest_injury"].fillna("")
    has_all3 = (
        df["wo_dep_obs_age_min"].notna()
        & df["wd_dep_obs_age_min"].notna()
        & df["wd_arr_obs_age_min"].notna()
    )
    subsets = [
        ("All (A+B+C)", df),
        ("Tiers A+B only", df[(df["label"] == 0) | df["tier"].isin(["A", "B"])]),
        ("Tier A only", df[(df["label"] == 0) | (df["tier"] == "A")]),
        ("Injury-only (FATL/SERS/MINR)", df[~((df["label"] == 1) & inj.isin(["NONE", "UNK", ""]))]),
        ("Non-pilot years", df[~df["year"].isin(PILOT_YEARS)]),
        ("Complete 3-block wx", df[has_all3]),
    ]
    sens_sets = {k: sets[k] for k in ("S_core", "S_full", "W_wind_only", "W_dep", "W_arr", "SW_dep", "SW_arr") if k in sets}
    srows = []
    for sub_name, sub_df in subsets:
        if len(sub_df) == 0 or sub_df["label"].sum() < 15:
            continue
        sub_df = sub_df.reset_index(drop=True)
        sub_res, sub_oof = eval_subset(sub_df, sens_sets, args.boot, rng, kinds=("logistic",))
        for _, r in sub_res.iterrows():
            row_dict = r.to_dict()
            row_dict["subset"] = sub_name
            if r["features"] in ("SW_dep", "SW_arr", "W_dep", "W_arr") and ("S_core", "logistic") in sub_oof:
                d, (dlo, dhi) = paired_auc_diff(
                    sub_df["label"].values,
                    sub_oof[(r["features"], "logistic")],
                    sub_oof[("S_core", "logistic")],
                    n=args.boot,
                    seed=args.seed,
                )
                row_dict["delta_vs_Score"] = round(d, 4)
                row_dict["delta_lo"] = round(dlo, 4)
                row_dict["delta_hi"] = round(dhi, 4)
            else:
                row_dict["delta_vs_Score"] = np.nan
                row_dict["delta_lo"] = np.nan
                row_dict["delta_hi"] = np.nan
            srows.append(row_dict)

    sens_df = pd.DataFrame(srows)[[
        "subset", "features", "n_rows", "n_pos", "ROC_AUC", "ROC_lo", "ROC_hi",
        "PR_AUC", "delta_vs_Score", "delta_lo", "delta_hi",
    ]]
    sens_path = out_dir / "leg_baseline_sensitivity.csv"
    sens_df.to_csv(sens_path, index=False)
    print("5) SENSITIVITY SUBSETS (logistic LOYO, fresh fit per subset)")
    print(sens_df.to_string(index=False), "\n")

    # --------------------------------------------------------- 6. Permutation test
    if args.perm > 0:
        print(f"6) PERMUTATION TEST ({args.perm} within-year label shuffles; logistic)")
        for name in [n for n in ("W_wind_only", "W_dep", "SW_dep", "SW_arr") if n in sets]:
            X = df[sets[name]].apply(pd.to_numeric, errors="coerce").values
            obs = float(roc_auc_score(y, oof[(name, "logistic")]))
            null = []
            for _ in range(args.perm):
                yp = y.copy()
                for yr in np.unique(years):
                    idx = np.where(years == yr)[0]
                    yp[idx] = rng.permutation(y[idx])
                null.append(roc_auc_score(yp, loyo_scores("logistic", X, yp, years)))
            p_val = (1 + sum(v >= obs for v in null)) / (1 + len(null))
            print(f"  {name:14s} obs={obs:.4f}  null_95={np.percentile(null, 95):.4f}  p={p_val:.4f}")
        print()

    print(f"Saved: {res_path}")
    print(f"Saved: {paired_path}")
    print(f"Saved: {sens_path}")
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
