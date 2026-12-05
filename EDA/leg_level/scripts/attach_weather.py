#!/usr/bin/env python3
r"""
attach_weather.py
=================
Point-in-time weather join for the leg-level dataset (Plan B2; Guide B Steps 6-7).

Reads (read-only, NEVER overwritten):
  - leg_level\leg_sample_nowx.csv.gz
  - weather\iem_legs\<STATION>_<YEAR>.csv.gz

Writes (new files in leg_level\):
  - leg_level\leg_level_all.csv.gz        22 base columns + 39 weather columns = 61 columns
  - leg_level\leg_weather_coverage.csv    coverage summary by year and label

Weather blocks joined via pandas.merge_asof (tolerance = 90 minutes):
  - wo_dep_* : Origin airport, latest observation at or before dep_utc (backward; forecast-feasible)
  - wd_dep_* : Dest airport,   latest observation at or before dep_utc (backward; forecast-feasible)
  - wd_arr_* : Dest airport,   nearest observation to arr_utc          (nearest; diagnostic conditions)

Usage:
  python attach_weather.py
  python attach_weather.py --tol 90min --in leg_level\leg_sample_nowx.csv.gz --out leg_level\leg_level_all.csv.gz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
EDA_DIR = BASE.parents[1]
WX_SCRIPTS = EDA_DIR / "weather" / "scripts"
if str(WX_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(WX_SCRIPTS))

from build_weather_features import add_flags, clean_iem

CSV_DIR = BASE.parent / "csv"
DEFAULT_IN = CSV_DIR / "leg_sample_nowx.csv.gz"
DEFAULT_WX_DIR = EDA_DIR / "weather" / "csv" / "iem_legs"
DEFAULT_OUT = CSV_DIR / "leg_level_all.csv.gz"
DEFAULT_COV = CSV_DIR / "leg_weather_coverage.csv"

WCOLS: list[str] = [
    "vsby",
    "wind_eff",
    "gustiness",
    "ceiling_ft",
    "tmpf",
    "dew_spread",
    "ts",
    "fz",
    "snow",
    "rain",
    "flight_cat",
    "icing_proxy",
]

PROTECTED_FILENAMES = {
    "leg_sample_nowx.csv.gz",
    "ntsb_leg_matches.csv",
    "leg_clean_waterfall.csv",
    "leg_weather_requests.csv",
}


def check_non_overwrite_paths(in_path: Path, out_path: Path, cov_path: Path) -> None:
    """Ensure neither out_path nor cov_path can overwrite source Phase-1 files."""
    in_res = in_path.resolve()
    for label, p in (("--out", out_path), ("--cov-out", cov_path)):
        p_res = p.resolve()
        if p_res == in_res:
            raise SystemExit(f"Refusing to overwrite input file {in_path} with {label} ({p}).")
        name_low = p.name.lower()
        if name_low in PROTECTED_FILENAMES or name_low.startswith("leg_sample_nowx"):
            raise SystemExit(f"Refusing to overwrite protected Phase-1 file name with {label}: {p.name}")
    if out_path.resolve() == cov_path.resolve():
        raise SystemExit("--out and --cov-out must point to different files.")


def load_all_weather(wx_dir: Path) -> tuple[pd.DataFrame, int, int]:
    """
    Load, clean, flag, and globally deduplicate all <STATION>_<YEAR>.csv.gz files in wx_dir.
    Returns (wx_df, n_files_total, n_files_nonempty).
    """
    if not wx_dir.exists():
        raise FileNotFoundError(f"Weather directory not found: {wx_dir}")

    files = sorted(wx_dir.glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No .csv.gz files found in {wx_dir}")

    frames: list[pd.DataFrame] = []
    n_nonempty = 0
    keep = ["station", "valid"] + WCOLS

    for idx, fpath in enumerate(files, 1):
        try:
            raw = pd.read_csv(fpath, low_memory=False)
        except pd.errors.EmptyDataError:
            continue
        if len(raw) == 0:
            continue
        cleaned = clean_iem(raw)
        if len(cleaned) == 0:
            continue
        flagged = add_flags(cleaned)
        frames.append(flagged[keep])
        n_nonempty += 1
        if idx % 1000 == 0:
            print(f"  loaded {idx:,}/{len(files):,} weather files ...")

    if not frames:
        raise RuntimeError(f"All weather files in {wx_dir} were empty after cleaning.")

    wx = pd.concat(frames, ignore_index=True)
    wx["station"] = wx["station"].astype(str).str.strip().str.upper()
    wx["valid"] = pd.to_datetime(wx["valid"], utc=True, errors="coerce").dt.as_unit("ns")
    wx = wx.dropna(subset=["valid"])

    # Deduplicate (station, valid) across overlapping adjacent-year files, keeping fullest row
    n_before = len(wx)
    wx["_n"] = wx[WCOLS].notna().sum(axis=1)
    wx = (
        wx.sort_values(["station", "valid", "_n"])
        .drop_duplicates(["station", "valid"], keep="last")
        .drop(columns=["_n"])
    )
    n_dedup_dropped = n_before - len(wx)
    if n_dedup_dropped > 0:
        print(f"  deduplicated {n_dedup_dropped:,} cross-year overlapping (station, valid) rows")

    # merge_asof requires right frame sorted monotonically by 'valid'
    wx = wx.sort_values(["valid", "station"]).reset_index(drop=True)
    return wx, len(files), n_nonempty


def attach_weather(
    legs: pd.DataFrame,
    wx: pd.DataFrame,
    key_col: str,
    time_col: str,
    direction: str,
    prefix: str,
    cols: list[str],
    tol: str = "90min",
) -> pd.DataFrame:
    """
    Point-in-time join of nearest/latest airport observation via pandas.merge_asof.
    For direction='backward', asserts obs_age_min >= 0 (no future observation leakage).
    """
    left = legs[["leg_id", key_col, time_col]].dropna(subset=[time_col]).copy()
    left[key_col] = left[key_col].astype(str).str.strip().str.upper()
    left[time_col] = pd.to_datetime(left[time_col], utc=True).dt.as_unit("ns")
    left = left.sort_values(time_col).reset_index(drop=True)

    right = wx[["station", "valid"] + cols]
    merged = pd.merge_asof(
        left,
        right,
        left_on=time_col,
        right_on="valid",
        left_by=key_col,
        right_by="station",
        direction=direction,
        tolerance=pd.Timedelta(tol),
    )

    merged[f"{prefix}_obs_age_min"] = (merged[time_col] - merged["valid"]).dt.total_seconds() / 60.0
    if direction == "backward":
        ages = merged[f"{prefix}_obs_age_min"].dropna()
        if (ages < -1e-9).any():
            raise AssertionError(f"{prefix}: future observation leaked (min obs_age_min = {ages.min():.6f})")

    merged = merged.drop(columns=["valid", "station", key_col, time_col])
    return merged.rename(columns={c: f"{prefix}_{c}" for c in cols})


def qc_leg_dataset(df: pd.DataFrame, expected_rows: int, expected_cols: int) -> list[str]:
    """Run Plan B2 quality checks on the weather-attached leg dataset."""
    problems: list[str] = []

    if len(df) != expected_rows:
        problems.append(f"row count changed: got {len(df)}, expected {expected_rows}")
    if df.shape[1] != expected_cols:
        problems.append(f"column count mismatch: got {df.shape[1]}, expected {expected_cols}")

    if df["leg_id"].duplicated().any():
        problems.append(f"duplicate leg_id ({int(df['leg_id'].duplicated().sum())} rows)")

    dep_utc = pd.to_datetime(df["dep_utc"], utc=True, errors="coerce")
    arr_utc = pd.to_datetime(df["arr_utc"], utc=True, errors="coerce")
    if dep_utc.isna().any() or arr_utc.isna().any():
        problems.append("NaT values in dep_utc or arr_utc")
    elif (dep_utc >= arr_utc).any():
        problems.append(f"dep_utc >= arr_utc ({int((dep_utc >= arr_utc).sum())} rows)")

    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]

    if pos["ev_id"].fillna("").eq("").any():
        problems.append("positive row missing ev_id")
    if pos.duplicated(subset=["ev_id", "tail_norm"]).any():
        problems.append("duplicate (ev_id, tail_norm) among positives")
    if neg["ev_id"].fillna("").ne("").any():
        problems.append("negative row carries an ev_id")

    pos_dates = pd.to_datetime(pos["FlightDate"], errors="coerce").dt.normalize()
    neg_dates = pd.to_datetime(neg["FlightDate"], errors="coerce").dt.normalize()
    pos_days = set(zip(pos["tail_norm"], pos_dates))
    if any((t, d) in pos_days for t, d in zip(neg["tail_norm"], neg_dates)):
        problems.append("negative leg on a positive (tail_norm, FlightDate)")

    for col in ("wo_dep_obs_age_min", "wd_dep_obs_age_min"):
        if col in df.columns:
            bad = (df[col].dropna() < -1e-9).sum()
            if bad > 0:
                problems.append(f"{col}: {int(bad)} observations from the future")

    return problems


def build_coverage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Build per-(year, label) weather coverage summary DataFrame."""
    cov_flags = pd.DataFrame({
        "year": df["year"],
        "label": df["label"],
        "wo_dep_any": df["wo_dep_obs_age_min"].notna().astype(int),
        "wd_dep_any": df["wd_dep_obs_age_min"].notna().astype(int),
        "wd_arr_any": df["wd_arr_obs_age_min"].notna().astype(int),
        "forecast_both": (df["wo_dep_obs_age_min"].notna() & df["wd_dep_obs_age_min"].notna()).astype(int),
        "all_three_blocks": (
            df["wo_dep_obs_age_min"].notna()
            & df["wd_dep_obs_age_min"].notna()
            & df["wd_arr_obs_age_min"].notna()
        ).astype(int),
        "wo_dep_wind": df["wo_dep_wind_eff"].notna().astype(int),
        "wd_dep_wind": df["wd_dep_wind_eff"].notna().astype(int),
        "wd_arr_wind": df["wd_arr_wind_eff"].notna().astype(int),
    })

    metric_cols = [
        "wo_dep_any",
        "wd_dep_any",
        "wd_arr_any",
        "forecast_both",
        "all_three_blocks",
        "wo_dep_wind",
        "wd_dep_wind",
        "wd_arr_wind",
    ]
    by_yr = (
        cov_flags.groupby(["year", "label"])
        .agg(n_legs=("wo_dep_any", "size"), **{c: (c, "mean") for c in metric_cols})
        .reset_index()
    )
    for c in metric_cols:
        by_yr[c] = by_yr[c].round(4)
    return by_yr


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Attach point-in-time IEM weather to leg_sample_nowx.csv.gz.")
    ap.add_argument("--in", dest="in_path", default=str(DEFAULT_IN), help="Input pre-weather legs CSV.GZ (read-only)")
    ap.add_argument("--wx-dir", default=str(DEFAULT_WX_DIR), help="Folder of <STATION>_<YEAR>.csv.gz files")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output CSV.GZ (default: leg_level/leg_level_all.csv.gz)")
    ap.add_argument("--cov-out", default=str(DEFAULT_COV), help="Output coverage CSV (default: leg_level/leg_weather_coverage.csv)")
    ap.add_argument("--tol", default="90min", help="merge_asof tolerance window (default: 90min)")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    wx_dir = Path(args.wx_dir)
    out_path = Path(args.out)
    cov_path = Path(args.cov_out)

    check_non_overwrite_paths(in_path, out_path, cov_path)

    if not in_path.exists():
        sys.exit(f"Missing input file: {in_path}")

    print("=" * 68)
    print("Attach point-in-time leg weather (Plan B2)")
    print("=" * 68)
    print(f"Input legs (read-only) : {in_path}")
    print(f"Weather directory      : {wx_dir}")
    print(f"Output dataset         : {out_path}")
    print(f"Tolerance              : {args.tol}\n")

    legs = pd.read_csv(
        in_path,
        dtype={"ev_id": str, "tier": str, "match_method": str, "ev_highest_injury": str, "tail_norm": str},
        low_memory=False,
    )
    for str_col in ("ev_id", "tier", "match_method", "ev_highest_injury"):
        if str_col in legs.columns:
            legs[str_col] = legs[str_col].fillna("")

    n_base_rows, n_base_cols = legs.shape
    print(f"[1/4] Loaded pre-weather sample: {n_base_rows:,} rows x {n_base_cols} columns "
          f"({int((legs['label'] == 1).sum()):,} positives, {int((legs['label'] == 0).sum()):,} negatives)")

    # Prepare normalized UTC timestamps for joins while preserving original column formatting on `legs`
    join_legs = legs[["leg_id", "Origin", "Dest"]].copy()
    join_legs["dep_utc"] = pd.to_datetime(legs["dep_utc"], utc=True).dt.as_unit("ns")
    join_legs["arr_utc"] = pd.to_datetime(legs["arr_utc"], utc=True).dt.as_unit("ns")

    print("\n[2/4] Loading & cleaning weather files ...")
    wx, n_total_files, n_nonempty_files = load_all_weather(wx_dir)
    print(f"  Weather observations ready: {len(wx):,} rows across {wx['station'].nunique()} stations "
          f"({n_nonempty_files:,}/{n_total_files:,} non-empty files)")

    print("\n[3/4] Running point-in-time merge_asof joins ...")
    w_orig_dep = attach_weather(join_legs, wx, "Origin", "dep_utc", "backward", "wo_dep", WCOLS, tol=args.tol)
    w_dest_dep = attach_weather(join_legs, wx, "Dest",   "dep_utc", "backward", "wd_dep", WCOLS, tol=args.tol)
    w_dest_arr = attach_weather(join_legs, wx, "Dest",   "arr_utc", "nearest",  "wd_arr", WCOLS, tol=args.tol)

    final = (
        legs.merge(w_orig_dep, on="leg_id", how="left")
        .merge(w_dest_dep, on="leg_id", how="left")
        .merge(w_dest_arr, on="leg_id", how="left")
    )

    expected_cols = n_base_cols + 3 * (len(WCOLS) + 1)
    print(f"  Joined dataset shape: {final.shape[0]:,} rows x {final.shape[1]} columns (expected {expected_cols})")

    print("\n[4/4] Running quality checks & coverage diagnostics ...")
    problems = qc_leg_dataset(final, expected_rows=n_base_rows, expected_cols=expected_cols)
    if problems:
        raise RuntimeError(f"QC failed with {len(problems)} problem(s): {problems}")
    print("  QC PASSED: 0 problems (zero future observations in wo_dep_ / wd_dep_).")

    cov_df = build_coverage_report(final)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov_df.to_csv(cov_path, index=False)

    # Print concise overall coverage summary by label and tier
    overall_by_label = pd.DataFrame({
        "n_legs": final.groupby("label").size(),
        "wo_dep_cov": final["wo_dep_obs_age_min"].notna().groupby(final["label"]).mean().round(4),
        "wd_dep_cov": final["wd_dep_obs_age_min"].notna().groupby(final["label"]).mean().round(4),
        "wd_arr_cov": final["wd_arr_obs_age_min"].notna().groupby(final["label"]).mean().round(4),
        "forecast_both_cov": (
            final["wo_dep_obs_age_min"].notna() & final["wd_dep_obs_age_min"].notna()
        ).groupby(final["label"]).mean().round(4),
        "all_3_cov": (
            final["wo_dep_obs_age_min"].notna()
            & final["wd_dep_obs_age_min"].notna()
            & final["wd_arr_obs_age_min"].notna()
        ).groupby(final["label"]).mean().round(4),
        "wo_dep_wind_cov": final["wo_dep_wind_eff"].notna().groupby(final["label"]).mean().round(4),
    })
    print("\nOverall weather coverage by label:")
    print(overall_by_label.to_string())

    pos_only = final[final["label"] == 1]
    if len(pos_only):
        by_tier = pd.DataFrame({
            "n_pos": pos_only.groupby("tier").size(),
            "wo_dep_cov": pos_only["wo_dep_obs_age_min"].notna().groupby(pos_only["tier"]).mean().round(4),
            "wd_dep_cov": pos_only["wd_dep_obs_age_min"].notna().groupby(pos_only["tier"]).mean().round(4),
            "wd_arr_cov": pos_only["wd_arr_obs_age_min"].notna().groupby(pos_only["tier"]).mean().round(4),
            "all_3_cov": (
                pos_only["wo_dep_obs_age_min"].notna()
                & pos_only["wd_dep_obs_age_min"].notna()
                & pos_only["wd_arr_obs_age_min"].notna()
            ).groupby(pos_only["tier"]).mean().round(4),
        })
        print("\nPositive weather coverage by tier:")
        print(by_tier.to_string())

    print("\nObservation age summary (minutes; backward blocks must be >= 0):")
    age_cols = ["wo_dep_obs_age_min", "wd_dep_obs_age_min", "wd_arr_obs_age_min"]
    print(final[age_cols].describe().round(2).to_string())

    final.to_csv(out_path, index=False, compression="gzip")
    print(f"\nSaved merged dataset  -> {out_path}")
    print(f"Saved coverage report -> {cov_path}")
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
