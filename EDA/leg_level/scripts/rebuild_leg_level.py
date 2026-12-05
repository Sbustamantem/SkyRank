#!/usr/bin/env python3
"""
rebuild_leg_level.py
====================
Rebuild the NTSB x BTS matched dataset at the **flight-leg** level across
all available BTS years (Plan B1).

Paths resolve relative to ``BASE = Path(__file__).resolve().parent``:
  - ``<BASE>/safe_flights/bts_ontime/<year>/*.zip``
  - ``<BASE>/crash_incident/ntsb/ntsb_part121_schd_us_*.csv``
  - ``<BASE>/weather/noaa_isd/isd-history.csv``
  - ``<BASE>/leg_level/`` (default output folder)

Outputs (in ``--out-dir``):
  ntsb_leg_matches.csv           per-(ev_id, tail_norm) NTSB leg-matching audit
  leg_clean_waterfall.csv        per-year cleaning waterfall & missing-tz drops
  leg_sample_nowx_<year>.csv.gz  per-year pre-weather labelled leg sample
  leg_sample_nowx.csv.gz         combined pre-weather labelled leg sample
  leg_weather_requests.csv       (FlightDate, airports_visited) for download_weather.py
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

BASE = Path(__file__).resolve().parent
EDA_DIR = BASE.parents[1]
ROOT = BASE.parents[2]
AC_SCRIPTS = EDA_DIR / "aircraft_day" / "scripts"
if str(AC_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(AC_SCRIPTS))

from rebuild_aircraft_day import (
    BTS_DIR,
    ICAO_TO_IATA as BASE_ICAO_TO_IATA,
    discover_bts_years,
    find_default_ntsb_csv,
    get_excluded_carriers,
    is_faa_tail,
    load_bts_year,
    load_ntsb,
)

# ───────────────────────────────────────────── paths ─────────────────────────
ISD_CSV = EDA_DIR / "weather" / "csv" / "noaa_isd" / "isd-history.csv"
OUT_DIR = BASE.parent / "csv"

# ─────────────────────────────────────────── airport tz ──────────────────────
# Expanded ICAO -> IATA lookup covering Alaska (PA*), Hawaii (PH*),
# Puerto Rico / USVI (TJ*/TI*), Pacific territories (PG*/NSTU), and
# mismatched FAA/ICAO codes found in BTS.
ICAO_TO_IATA: dict[str, str] = {
    **BASE_ICAO_TO_IATA,
    # Alaska (PA*)
    "PABR": "BRW",
    "PACV": "CDV",
    "PADL": "DLG",
    "PADU": "DUT",
    "PAGS": "GST",
    "PAKT": "KTN",
    "PAPG": "PSG",
    "PASC": "SCC",
    "PASI": "SIT",
    "PAWG": "WRG",
    "PAYA": "YAK",
    # Hawaii (PH*)
    "PHTO": "ITO",
    # Puerto Rico & USVI (TJ*/TI*)
    "TJPS": "PSE",
    "TIST": "STT",
    "TISX": "STX",
    # Pacific territories
    "PGUM": "GUM",
    "PGSN": "SPN",
    "NSTU": "PPG",
    # Mismatched K-codes (used for norm_apt on NTSB ICAO codes)
    "KBBG": "BKG",
    "KCRQ": "CLD",
    "KGPI": "FCA",
    "KHXD": "HHH",
    "KUNV": "SCE",
    "KISN": "XWA",
}

# IANA fallback / direct overrides for mismatched K-codes and non-contiguous
# BTS airports so all 24 audited airports resolve cleanly.
EXTRA_TZ: dict[str, str] = {
    "BKG": "America/Chicago",
    "BRW": "America/Anchorage",
    "CDV": "America/Anchorage",
    "CLD": "America/Los_Angeles",
    "DLG": "America/Anchorage",
    "DUT": "America/Anchorage",
    "FCA": "America/Denver",
    "GST": "America/Juneau",
    "GUM": "Pacific/Guam",
    "HHH": "America/New_York",
    "ITO": "Pacific/Honolulu",
    "KTN": "America/Sitka",
    "PPG": "Pacific/Pago_Pago",
    "PSE": "America/Puerto_Rico",
    "PSG": "America/Sitka",
    "SCC": "America/Anchorage",
    "SCE": "America/New_York",
    "SIT": "America/Sitka",
    "SPN": "Pacific/Saipan",
    "STT": "America/St_Thomas",
    "STX": "America/St_Thomas",
    "WRG": "America/Sitka",
    "XWA": "America/Chicago",
    "YAK": "America/Yakutat",
}

EXPECTED_TZ: dict[str, str] = {
    "ATL": "America/New_York",
    "LAX": "America/Los_Angeles",
    "DEN": "America/Denver",
    "PHX": "America/Phoenix",
    "ANC": "America/Anchorage",
    "HNL": "Pacific/Honolulu",
    "SJU": "America/Puerto_Rico",
    "GUM": "Pacific/Guam",
}

AUDITED_24_AIRPORTS: tuple[str, ...] = (
    "BKG", "BRW", "CDV", "CLD", "DLG", "DUT", "FCA", "GST",
    "GUM", "HHH", "ITO", "KTN", "PPG", "PSE", "PSG", "SCC",
    "SCE", "SIT", "SPN", "STT", "STX", "WRG", "XWA", "YAK",
)

NOWX_COLUMNS: list[str] = [
    # Identifiers & labels
    "leg_id",
    "tail_norm",
    "FlightDate",
    "year",
    "carrier",
    "Origin",
    "Dest",
    "dep_utc",
    "arr_utc",
    "label",
    "tier",
    "match_method",
    "ev_id",
    "ev_highest_injury",
    # Pre-departure features
    "dep_hour_local",
    "crs_elapsed_min",
    "distance_mi",
    "month",
    "day_of_week",
    "leg_index_in_day",
    "sched_turn_min",
    "origin_dep_count",
]


def norm_apt_expanded(a: object) -> str:
    """Normalize ICAO/FAA airport code to 3-letter BTS IATA code."""
    if not isinstance(a, str):
        return ""
    a = a.strip().upper().rstrip("/")
    if a in ICAO_TO_IATA:
        return ICAO_TO_IATA[a]
    if len(a) == 4 and a.startswith("K"):
        return a[1:]
    return a


def build_airport_tz(isd_history_csv: Path) -> dict[str, str]:
    """Build IATA -> IANA timezone dictionary from NOAA ISD history + EXTRA_TZ."""
    if not isd_history_csv.exists():
        raise FileNotFoundError(f"ISD history CSV not found: {isd_history_csv}")

    h = pd.read_csv(isd_history_csv, dtype=str)
    h = h[h["ICAO"].notna()].copy()
    h["LAT"] = pd.to_numeric(h["LAT"], errors="coerce")
    h["LON"] = pd.to_numeric(h["LON"], errors="coerce")
    h = h.dropna(subset=["LAT", "LON"])
    h = h[(h["LAT"] != 0) | (h["LON"] != 0)]

    # Keep K-strip for standard US codes (BBG, CRQ, etc.), and use ICAO_TO_IATA for non-K codes
    k = h["ICAO"].str.startswith("K") & (h["ICAO"].str.len() == 4)
    h["iata"] = np.where(k, h["ICAO"].str[1:], h["ICAO"].map(ICAO_TO_IATA))
    h = h.dropna(subset=["iata"]).drop_duplicates("iata")

    tf = TimezoneFinder()
    h["tz"] = [tf.timezone_at(lat=a, lng=b) for a, b in zip(h["LAT"], h["LON"])]
    tz_map = {apt: tz for apt, tz in zip(h["iata"], h["tz"].fillna("")) if tz}

    # Overlay EXTRA_TZ for mismatched K-codes and any missing territories/AK/HI
    for apt, tz in EXTRA_TZ.items():
        if not tz_map.get(apt):
            tz_map[apt] = tz

    return tz_map


def validate_airport_tz(tz_map: dict[str, str]) -> None:
    """Validate required test airports and all 24 audited BTS airports."""
    for apt, exp in EXPECTED_TZ.items():
        got = tz_map.get(apt)
        if got != exp:
            raise SystemExit(f"Timezone validation failed for {apt}: got {got!r}, expected {exp!r}")
    missing_24 = [a for a in AUDITED_24_AIRPORTS if not tz_map.get(a)]
    if missing_24:
        raise SystemExit(f"Audited airports missing timezone: {missing_24}")


# ─────────────────────────────────── Stage B: cleaning & features ────────────
def clean_legs(bts: pd.DataFrame, excluded_carriers: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Apply the 7-step leg-level cleaning rules and return (clean_df, waterfall_counts).
    """
    wf: dict[str, int] = {"n_raw": int(len(bts))}

    df = bts[~bts["carrier"].isin(excluded_carriers)]
    wf["n_after_excl_carrier"] = int(len(df))

    df = df[df["faa_valid"] & (df["tail_norm"].str.len() >= 5)]
    wf["n_after_faa_tail"] = int(len(df))

    df = df[df["Cancelled"] == 0]
    wf["n_after_not_cancelled"] = int(len(df))

    df = df.dropna(subset=["FlightDate", "CRSDepTime", "CRSElapsedTime"])
    crs_arr = df["CRSArrTime"] if "CRSArrTime" in df.columns else pd.Series(np.nan, index=df.index)
    zero_sentinel = (df["CRSDepTime"] == 0) & (crs_arr.fillna(-1) == 0)
    wf["n_dropped_zero_sentinel"] = int(zero_sentinel.sum())
    valid_hhmm = df["CRSDepTime"].between(0, 2400) & ((df["CRSDepTime"] % 100) < 60)
    df = df[~zero_sentinel & valid_hhmm]
    wf["n_after_nonnull_times"] = int(len(df))

    df = df[df["Origin"].str.fullmatch(r"[A-Z]{3}") & df["Dest"].str.fullmatch(r"[A-Z]{3}")]
    df = df[df["Origin"] != df["Dest"]]
    wf["n_after_valid_od"] = int(len(df))

    df = df[df["CRSElapsedTime"].between(15, 1200)]
    wf["n_after_elapsed_range"] = int(len(df))

    df = df.drop_duplicates(["tail_norm", "FlightDate", "CRSDepTime", "Origin", "Dest"])
    wf["n_after_dedup"] = int(len(df))

    # Count same-minute collisions across different routes (leg_id keeps ORG_DST to stay unique)
    same_min = int(df.duplicated(["tail_norm", "FlightDate", "CRSDepTime"], keep=False).sum())
    wf["n_same_minute_collisions"] = same_min

    return df.reset_index(drop=True), wf


def add_day_context(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add leg_id, pre-departure calendar features, leg_index_in_day, and sched_turn_min.
    Uses only EARLIER legs on the same (tail_norm, FlightDate).
    """
    df = df.sort_values(
        ["tail_norm", "FlightDate", "CRSDepTime", "Origin", "Dest"]
    ).reset_index(drop=True)

    g = df.groupby(["tail_norm", "FlightDate"], sort=False)
    df["leg_index_in_day"] = (g.cumcount() + 1).astype(int)

    prev_dest = g["Dest"].shift(1)
    prev_arr = g["CRSArrTime"].shift(1)
    dep_min = (df["CRSDepTime"] // 100) * 60 + (df["CRSDepTime"] % 100)
    arr_min = (prev_arr // 100) * 60 + (prev_arr % 100)
    turn = dep_min - arr_min
    df["sched_turn_min"] = turn.where(prev_dest.eq(df["Origin"]) & (turn >= 0) & (turn <= 600))

    hhmm_str = df["CRSDepTime"].astype(int).astype(str).str.zfill(4)
    df["dep_hour_local"] = (df["CRSDepTime"].astype(int) // 100).astype(int)
    df["crs_elapsed_min"] = df["CRSElapsedTime"].astype(float)
    df["distance_mi"] = df["Distance"].astype(float) if "Distance" in df.columns else np.nan
    df["month"] = df["FlightDate"].dt.month.astype(int)
    df["day_of_week"] = (df["FlightDate"].dt.dayofweek + 1).astype(int)  # 1 = Monday .. 7 = Sunday
    df["year"] = df["FlightDate"].dt.year.astype(int)

    df["leg_id"] = (
        df["FlightDate"].dt.strftime("%Y%m%d")
        + "_"
        + df["tail_norm"]
        + "_"
        + hhmm_str
        + "_"
        + df["Origin"]
        + "_"
        + df["Dest"]
    )
    return df


def add_utc_times(df: pd.DataFrame, tz_by_airport: dict[str, str]) -> tuple[pd.DataFrame, int, list[str]]:
    """
    Compute dep_utc and arr_utc from local FlightDate + CRSDepTime + origin timezone.
    Returns (df_with_utc, n_unknown_origin_tz, missing_origin_airports).
    """
    hh = df["CRSDepTime"].astype(int)
    local = df["FlightDate"] + pd.to_timedelta((hh // 100) * 60 + (hh % 100), unit="m")
    tzname = df["Origin"].map(tz_by_airport).fillna("")

    unknown_mask = tzname.eq("")
    n_unknown_tz = int(unknown_mask.sum())
    missing_apts = sorted(df.loc[unknown_mask, "Origin"].unique().tolist())

    parts = [
        local.loc[idx]
        .dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
        .dt.tz_convert("UTC")
        for tz, idx in df.groupby(tzname).groups.items()
        if tz
    ]
    dep = pd.concat(parts).reindex(df.index) if parts else pd.Series(pd.NaT, index=df.index)

    out = df.copy()
    out["dep_utc"] = dep
    out["arr_utc"] = dep + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
    return out, n_unknown_tz, missing_apts


# ─────────────────────────────────── Stage B: NTSB matching ──────────────────
def event_datetime_utc(ev: pd.DataFrame, shift_days: int = 0) -> pd.Series:
    """Build UTC-localized NTSB event timestamp from ev_date + ev_time (HHMM)."""
    hh = pd.to_numeric(ev["ev_time"], errors="coerce")
    mins = (hh // 100) * 60 + (hh % 100)
    dt = (
        pd.to_datetime(ev["ev_date"]).dt.normalize()
        + pd.to_timedelta(mins, unit="m")
        + pd.Timedelta(days=shift_days)
    )
    return dt.dt.tz_localize("UTC")


def calibrate_time_shift(
    ev_date: pd.Series,
    ev_hhmm: pd.Series,
    leg_dep_utc: pd.Series,
    leg_arr_utc: pd.Series,
    win_min: int = 60,
) -> dict[int, int]:
    """Check which day shift (-1, 0, +1) places ev_time inside route-matched leg UTC windows."""
    hh = pd.to_numeric(ev_hhmm, errors="coerce")
    mins = (hh // 100) * 60 + (hh % 100)
    win = pd.Timedelta(minutes=win_min)
    counts: dict[int, int] = {}
    for s in (-1, 0, 1):
        t = (
            pd.to_datetime(ev_date).dt.normalize()
            + pd.to_timedelta(mins, unit="m")
            + pd.Timedelta(days=s)
        ).dt.tz_localize("UTC")
        counts[s] = int(((t >= leg_dep_utc - win) & (t <= leg_arr_utc + win)).sum())
    return counts


def identify_event_legs(events: pd.DataFrame, legs: pd.DataFrame, win_min: int = 60) -> pd.DataFrame:
    """
    Assign each (ev_id, tail_norm) row in `events` to a leg in `legs`.
    Supports cross-year pm1day_ matching when `legs` spans multiple years.
    """
    win = pd.Timedelta(minutes=win_min)
    by_tail = {k: g for k, g in legs.groupby("tail_norm", sort=False)}
    rows = []

    for _, ev in events.iterrows():
        rec = {
            "ev_id": ev.ev_id,
            "tail_norm": ev.tail_norm,
            "leg_id": None,
            "method": "no_tail_date_match",
            "tier": "drop",
            "n_candidates": 0,
        }
        g = by_tail.get(ev.tail_norm)
        if g is None:
            rows.append(rec)
            continue

        d0 = pd.Timestamp(ev.ev_date).normalize()
        cand = g[g["FlightDate"] == d0]
        shifted = ""
        if cand.empty:
            cand = g[(g["FlightDate"] - d0).abs() == pd.Timedelta(days=1)]
            shifted = "pm1day_"
        if cand.empty:
            rows.append(rec)
            continue

        rec["n_candidates"] = int(len(cand))
        dp = ev.dprt_norm or ""
        de = ev.dest_norm or ""
        has_t = pd.notna(ev.ev_dt_utc)

        def in_win(c: pd.DataFrame) -> pd.DataFrame:
            return c[(c["dep_utc"] - win <= ev.ev_dt_utc) & (ev.ev_dt_utc <= c["arr_utc"] + win)]

        chosen = None
        method = "ambiguous"
        tier = "drop"

        if dp and de:
            r = cand[(cand["Origin"] == dp) & (cand["Dest"] == de)]
            if len(r) == 1:
                chosen, method, tier = r.iloc[0], "route", "A"
            elif len(r) > 1 and has_t:
                r2 = in_win(r)
                if len(r2) == 1:
                    chosen, method, tier = r2.iloc[0], "route_time", "A"

        if chosen is None and len(cand) == 1:
            c = cand.iloc[0]
            conflict = bool((dp and dp != c["Origin"]) or (de and de != c["Dest"]))
            chosen = c
            method = "only_leg_route_conflict" if conflict else "only_leg"
            tier = "C" if conflict else "B"

        if chosen is None and has_t:
            r = in_win(cand)
            if len(r) == 1:
                chosen, method, tier = r.iloc[0], "time", "B"
            elif len(r) == 0:
                mid = cand["dep_utc"] + (cand["arr_utc"] - cand["dep_utc"]) / 2
                dist = (mid - ev.ev_dt_utc).abs()
                min_dist = dist.min()
                if min_dist <= pd.Timedelta(hours=3) and (dist == min_dist).sum() == 1:
                    chosen, method, tier = cand.loc[dist.idxmin()], "midpoint", "C"

        if chosen is not None:
            rec["leg_id"] = chosen["leg_id"]
            rec["method"] = shifted + method
            rec["tier"] = "C" if shifted else tier
        else:
            rec["method"] = "ambiguous"
        rows.append(rec)

    return pd.DataFrame(rows)


# ─────────────────────────────────── Stage B: sampling & requests ────────────
def sample_negative_legs(
    pool: pd.DataFrame,
    pos: pd.DataFrame,
    neg_per_pos: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample `neg_per_pos` negatives per positive within each year, stratified by carrier.
    Excludes all legs on any positive (tail_norm, FlightDate).
    """
    if len(pos) == 0:
        return pool.iloc[:0].copy()

    pos_days = set(zip(pos["tail_norm"], pos["FlightDate"].dt.normalize()))
    keep_mask = [(t, d) not in pos_days for t, d in zip(pool["tail_norm"], pool["FlightDate"].dt.normalize())]
    clean_pool = pool[keep_mask]

    frames = []
    for yr, p in pos.groupby("year", sort=True):
        py = clean_pool[clean_pool["year"] == yr]
        taken = []
        for car, count in p["carrier"].value_counts().sort_index().items():
            target = int(count) * neg_per_pos
            cp = py[py["carrier"] == car]
            if len(cp) > 0 and target > 0:
                taken.append(cp.sample(n=min(target, len(cp)), random_state=seed))
        got = pd.concat(taken) if taken else py.iloc[:0]
        short = len(p) * neg_per_pos - len(got)
        if short > 0:
            rest = py.drop(got.index)
            if len(rest) > 0:
                got = pd.concat([got, rest.sample(n=min(short, len(rest)), random_state=seed + 1)])
        frames.append(got)

    return pd.concat(frames, ignore_index=True) if frames else pool.iloc[:0].copy()


def build_leg_weather_requests(legs: pd.DataFrame) -> pd.DataFrame:
    """Build deduplicated (FlightDate, airports_visited) manifest covering leg date and +1 day."""
    if len(legs) == 0:
        return pd.DataFrame(columns=["FlightDate", "airports_visited"])
    a = pd.DataFrame({
        "FlightDate": legs["FlightDate"],
        "airports_visited": legs["Origin"] + "," + legs["Dest"],
    })
    b = a.assign(FlightDate=a["FlightDate"] + pd.Timedelta(days=1))
    out = pd.concat([a, b], ignore_index=True).drop_duplicates().sort_values(
        ["FlightDate", "airports_visited"]
    )
    return out.reset_index(drop=True)


# ─────────────────────────────────── Stage C: quality checks ─────────────────
def qc_nowx_dataset(df: pd.DataFrame) -> list[str]:
    """Run built-in integrity checks on leg_sample_nowx; return list of problems."""
    problems: list[str] = []

    if df["leg_id"].duplicated().any():
        n_dup = int(df["leg_id"].duplicated().sum())
        problems.append(f"duplicate leg_id ({n_dup} duplicates)")

    for col in ("dep_utc", "arr_utc", "origin_dep_count", "leg_index_in_day"):
        if df[col].isna().any():
            problems.append(f"NaN/NaT values in {col} ({int(df[col].isna().sum())} rows)")

    if (df["dep_utc"] >= df["arr_utc"]).any():
        n_bad = int((df["dep_utc"] >= df["arr_utc"]).sum())
        problems.append(f"dep_utc >= arr_utc ({n_bad} rows)")

    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]

    if pos["ev_id"].fillna("").eq("").any():
        problems.append("positive row missing ev_id")
    if pos.duplicated(subset=["ev_id", "tail_norm"]).any():
        problems.append("duplicate (ev_id, tail_norm) among positives")
    if neg["ev_id"].fillna("").ne("").any():
        problems.append("negative row carries an ev_id")

    pos_days = set(zip(pos["tail_norm"], pos["FlightDate"].dt.normalize()))
    if any((t, d) in pos_days for t, d in zip(neg["tail_norm"], neg["FlightDate"].dt.normalize())):
        problems.append("negative leg on a positive (tail_norm, FlightDate)")

    return problems


def print_qc_summary(df: pd.DataFrame, matches: pd.DataFrame, waterfall: pd.DataFrame) -> None:
    """Print dataset diagnostics required before modeling."""
    print("\n=== QUALITY CHECK SUMMARY ===")
    print("Positives & negatives by year and tier:")
    tier_col = df["tier"].replace("", "(neg)")
    tab = pd.crosstab(df["year"], tier_col)
    for col in ["A", "B", "C", "(neg)"]:
        if col not in tab.columns:
            tab[col] = 0
    tab = tab[["A", "B", "C", "(neg)"]]
    tab["pos_total"] = tab["A"] + tab["B"] + tab["C"]
    tab["neg_ratio"] = np.where(tab["pos_total"] > 0, (tab["(neg)"] / tab["pos_total"]).round(1), 0.0)
    print(tab.to_string())

    print("\nMatching waterfall per year (eligible NTSB -> tail-date match -> assigned A/B/C):")
    if len(matches):
        m_summary = pd.DataFrame({
            "ntsb_eligible": matches.groupby("ev_year")["ev_id"].count(),
            "tail_date_match": matches.groupby("ev_year")["n_candidates"].apply(lambda s: int((s > 0).sum())),
            "assigned_ABC": matches.groupby("ev_year")["tier"].apply(lambda s: int((s != "drop").sum())),
        }).fillna(0).astype(int)
        print(m_summary.to_string())

    print("\nleg_index_in_day distribution by label (share):")
    idx_tab = pd.crosstab(df["leg_index_in_day"].clip(upper=6), df["label"], normalize="columns").round(4)
    print(idx_tab.to_string())

    print("\nsched_turn_min non-null share by label:")
    turn_share = df.groupby("label")["sched_turn_min"].apply(lambda s: float(s.notna().mean())).round(4)
    print(turn_share.to_string())

    if len(waterfall):
        tot_dedup = int(waterfall["n_after_dedup"].sum())
        tot_drop_tz = int(waterfall["n_dropped_dep_utc_nat"].sum())
        share = (tot_drop_tz / tot_dedup) if tot_dedup else 0.0
        print(f"\nMissing-dep_utc drops overall: {tot_drop_tz:,} / {tot_dedup:,} ({share:.4%})")


# ─────────────────────────────────── main ────────────────────────────────────
def main() -> None:
    t_start = time.time()
    ap = argparse.ArgumentParser(description="Rebuild Plan B leg-level dataset across BTS years.")
    ap.add_argument("--bts-dir", default=str(BTS_DIR), help="BTS root folder (default: safe_flights/bts_ontime)")
    ap.add_argument("--ntsb-csv", default="", help="Filtered NTSB CSV (default: auto-detect under crash_incident/ntsb/)")
    ap.add_argument("--isd-csv", default=str(ISD_CSV), help="NOAA ISD history CSV (default: weather/noaa_isd/isd-history.csv)")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="Output folder (default: leg_level/)")
    ap.add_argument("--years", nargs="+", type=int, help="Explicit years to process")
    ap.add_argument("--min-year", type=int, default=1995)
    ap.add_argument("--max-year", type=int, default=2030)
    ap.add_argument("--neg-per-pos", type=int, default=50)
    ap.add_argument("--shift-days", type=int, default=None, help="Optional UTC day-shift override (-1, 0, or 1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bts_dir = Path(args.bts_dir)
    out_dir = Path(args.out_dir)
    isd_csv = Path(args.isd_csv)
    ntsb_csv = Path(args.ntsb_csv) if args.ntsb_csv else find_default_ntsb_csv()
    out_dir.mkdir(parents=True, exist_ok=True)

    years = (
        sorted(set(args.years))
        if args.years
        else [y for y in discover_bts_years(bts_dir) if args.min_year <= y <= args.max_year]
    )
    if not years:
        raise SystemExit(f"No BTS year directories with .zip files found in {bts_dir}")

    print("=" * 68)
    print("Leg-level dataset rebuild (Plan B1)")
    print("=" * 68)
    print(f"Years ({len(years)}): {years[0]}..{years[-1]} -> {years}")

    # Stage A: Timezone Dictionary
    print("\n[Stage A] Building airport timezone dictionary ...")
    tz_map = build_airport_tz(isd_csv)
    validate_airport_tz(tz_map)
    print(f"  Timezone map validated ({len(tz_map):,} airports mapped).")

    # Load NTSB & deduplicate strictly on composite key (ev_id, tail_norm) after FAA tail check
    print("\n[Stage B] Loading NTSB events ...")
    ntsb = load_ntsb(ntsb_csv)
    ntsb["dprt_norm"] = ntsb["dprt_apt_id"].apply(norm_apt_expanded)
    ntsb["dest_norm"] = ntsb["dest_apt_id"].apply(norm_apt_expanded)
    ntsb_valid_all = ntsb[ntsb["tail_norm"].apply(is_faa_tail) & ntsb["ev_date"].notna()].copy()
    n_before_dedup = len(ntsb_valid_all)
    ntsb_valid_all = ntsb_valid_all.drop_duplicates(subset=["ev_id", "tail_norm"]).reset_index(drop=True)
    if len(ntsb_valid_all) < n_before_dedup:
        print(f"  Dropped {n_before_dedup - len(ntsb_valid_all)} duplicate (ev_id, tail_norm) NTSB rows.")
    print(f"  Valid FAA-tail NTSB (ev_id, tail_norm) rows: {len(ntsb_valid_all):,}")

    all_ntsb_tails = set(ntsb_valid_all["tail_norm"])

    # Exclude (tail_norm, ev_date +/- 1 day) from negative pools across all NTSB events
    ntsb_tail_dates_excl: set[tuple[str, pd.Timestamp]] = set()
    for t, d in zip(ntsb_valid_all["tail_norm"], ntsb_valid_all["ev_date"].dt.normalize()):
        for offset in (-1, 0, 1):
            ntsb_tail_dates_excl.add((t, d + pd.Timedelta(days=offset)))

    # Determine safe per-(year, carrier) reservoir cap above neg_per_pos * max_year_events
    yr_event_counts = ntsb_valid_all[ntsb_valid_all["ev_year"].isin(years)].groupby("ev_year").size()
    max_ntsb_yr_events = int(yr_event_counts.max()) if len(yr_event_counts) else 1
    reservoir_cap = max(200, (args.neg_per_pos + 10) * max(max_ntsb_yr_events, 1))
    print(f"  Per-(year, carrier) negative reservoir cap: {reservoir_cap:,} (max year events={max_ntsb_yr_events})")

    ev_tail_leg_frames: list[pd.DataFrame] = []
    neg_reservoir_frames: list[pd.DataFrame] = []
    eligible_event_frames: list[pd.DataFrame] = []
    waterfall_rows: list[dict[str, object]] = []

    # Year-by-year cleaning, context, UTC conversion, and reservoir extraction
    for yr in years:
        print(f"\n{'─'*54}  {yr}  {'─'*10}")
        bts = load_bts_year(yr, bts_dir)
        bts_min = bts["FlightDate"].min()
        bts_max = bts["FlightDate"].max()
        excl_map = get_excluded_carriers(bts, yr)
        excl_set = set(excl_map.keys())
        print(f"  Excluded carriers ({len(excl_set)}): {sorted(excl_set)}")

        ntsb_yr = ntsb_valid_all[
            (ntsb_valid_all["ev_year"] == yr)
            & (ntsb_valid_all["ev_date"] >= bts_min)
            & (ntsb_valid_all["ev_date"] <= bts_max)
            & (~ntsb_valid_all["bts_carrier"].isin(excl_set))
        ].copy()
        eligible_event_frames.append(ntsb_yr)
        print(f"  Eligible NTSB (ev_id, tail_norm) in BTS window: {len(ntsb_yr)}")

        clean_df, wf = clean_legs(bts, excl_set)
        del bts
        gc.collect()

        # Full-year origin_dep_count BEFORE negative sampling
        clean_df["origin_dep_count"] = clean_df.groupby("Origin")["Origin"].transform("count").astype(int)
        clean_df = add_day_context(clean_df)
        clean_df, n_unknown_tz, missing_apts = add_utc_times(clean_df, tz_map)

        n_dep_nat = int(clean_df["dep_utc"].isna().sum())
        n_dst_ambig = n_dep_nat - n_unknown_tz
        miss_share = (n_dep_nat / wf["n_after_dedup"]) if wf["n_after_dedup"] else 0.0

        clean_df = clean_df.dropna(subset=["dep_utc"]).reset_index(drop=True)
        wf["bts_min_date"] = bts_min.strftime("%Y-%m-%d")
        wf["bts_max_date"] = bts_max.strftime("%Y-%m-%d")
        wf["excl_carriers"] = ",".join(sorted(excl_set))
        wf["n_unknown_origin_tz"] = n_unknown_tz
        wf["n_dst_ambiguous_nat"] = n_dst_ambig
        wf["n_dropped_dep_utc_nat"] = n_dep_nat
        wf["missing_dep_utc_share"] = round(miss_share, 6)
        wf["n_final_clean"] = int(len(clean_df))
        wf["missing_origin_airports"] = ",".join(missing_apts)
        waterfall_rows.append({"year": yr, **wf})

        print(
            f"  Clean legs: {wf['n_after_dedup']:,} -> dropped dep_utc NaT: {n_dep_nat:,} "
            f"({miss_share:.4%}; unknown_tz={n_unknown_tz:,}, dst_ambig={n_dst_ambig:,}), "
            f"same-min collisions={wf['n_same_minute_collisions']:,}"
        )
        if missing_apts:
            print(f"  Airports without timezone ({len(missing_apts)}): {missing_apts[:20]}")

        keep_cols = [c for c in NOWX_COLUMNS if c not in {"label", "tier", "match_method", "ev_id", "ev_highest_injury"}]

        # Collect all clean legs for NTSB tails (for global cross-year matching)
        ev_legs_yr = clean_df[clean_df["tail_norm"].isin(all_ntsb_tails)][keep_cols].copy()
        ev_tail_leg_frames.append(ev_legs_yr)

        # Build negative reservoir excluding (tail_norm, ev_date +/- 1 day)
        neg_cand = clean_df[
            [
                (t, d) not in ntsb_tail_dates_excl
                for t, d in zip(clean_df["tail_norm"], clean_df["FlightDate"].dt.normalize())
            ]
        ][keep_cols]

        yr_res_parts = []
        for car in sorted(neg_cand["carrier"].unique()):
            cp = neg_cand[neg_cand["carrier"] == car]
            if len(cp) > reservoir_cap:
                cp = cp.sample(n=reservoir_cap, random_state=args.seed + yr)
            yr_res_parts.append(cp)
        if yr_res_parts:
            neg_reservoir_frames.append(pd.concat(yr_res_parts, ignore_index=True))

        print(
            f"  Event-tail legs kept: {len(ev_legs_yr):,}; "
            f"negative reservoir kept: {sum(len(p) for p in yr_res_parts):,}"
        )

        del clean_df, neg_cand, ev_legs_yr, yr_res_parts
        gc.collect()

    waterfall_df = pd.DataFrame(waterfall_rows)
    waterfall_path = out_dir / "leg_clean_waterfall.csv"
    waterfall_df.to_csv(waterfall_path, index=False)
    print(f"\nSaved waterfall -> {waterfall_path}")

    events = pd.concat(eligible_event_frames, ignore_index=True) if eligible_event_frames else ntsb_valid_all.iloc[:0].copy()
    ev_tail_legs = pd.concat(ev_tail_leg_frames, ignore_index=True) if ev_tail_leg_frames else pd.DataFrame()
    neg_pool = pd.concat(neg_reservoir_frames, ignore_index=True) if neg_reservoir_frames else pd.DataFrame()

    if len(ev_tail_legs) and ev_tail_legs["leg_id"].duplicated().any():
        raise RuntimeError("Duplicate leg_id detected in ev_tail_legs!")

    # Calibrate time shift on Tier-A route matches (merging strictly on ["ev_id", "tail_norm"])
    events["ev_dt_utc"] = event_datetime_utc(events, shift_days=0)
    m0 = identify_event_legs(events, ev_tail_legs)
    route_m = m0[m0["method"] == "route"].merge(
        events[["ev_id", "tail_norm", "ev_date", "ev_time"]],
        on=["ev_id", "tail_norm"],
        how="left",
    )
    route_m = route_m.merge(ev_tail_legs[["leg_id", "dep_utc", "arr_utc"]], on="leg_id", how="left")
    cal = calibrate_time_shift(
        route_m["ev_date"], route_m["ev_time"], route_m["dep_utc"], route_m["arr_utc"]
    )
    best_shift = max([0, -1, 1], key=lambda s: cal.get(s, 0))
    print(f"\nTime-shift calibration on {len(route_m)} Tier-A route matches: {cal} (best={best_shift})")

    shift_days = best_shift if args.shift_days is None else args.shift_days
    print(f"Using shift_days = {shift_days}")

    # Final global event-to-leg assignment across all years (supports cross-year pm1day_)
    events["ev_dt_utc"] = event_datetime_utc(events, shift_days=shift_days)
    raw_matches = identify_event_legs(events, ev_tail_legs)
    matches = events[
        [
            "ev_id",
            "ev_year",
            "tail_norm",
            "ev_date",
            "ev_dt_utc",
            "dprt_norm",
            "dest_norm",
            "oper_name",
            "bts_carrier",
            "ev_highest_injury",
        ]
    ].merge(raw_matches, on=["ev_id", "tail_norm"], how="left")

    match_cols = [
        "ev_id",
        "ev_year",
        "tail_norm",
        "ev_date",
        "ev_dt_utc",
        "dprt_norm",
        "dest_norm",
        "oper_name",
        "bts_carrier",
        "ev_highest_injury",
        "n_candidates",
        "leg_id",
        "method",
        "tier",
    ]
    matches = matches[match_cols].copy()
    matches["leg_id"] = matches["leg_id"].fillna("")
    matches_path = out_dir / "ntsb_leg_matches.csv"
    matches.to_csv(matches_path, index=False)
    print(f"Saved NTSB leg matches ({len(matches):,} rows) -> {matches_path}")
    print("\nTier counts:")
    print(matches["tier"].value_counts().reindex(["A", "B", "C", "drop"], fill_value=0).to_string())
    print("\nMethod counts:")
    print(matches["method"].value_counts().to_string())

    # Build positive rows, resolving any duplicate leg_id deterministically (prefer A > B > C)
    assigned = matches[matches["tier"] != "drop"].copy()
    if len(assigned):
        tier_rank = {"A": 0, "B": 1, "C": 2}
        assigned["_tier_rank"] = assigned["tier"].map(tier_rank).fillna(9)
        assigned = assigned.sort_values(["_tier_rank", "method", "ev_id", "tail_norm"]).drop(columns=["_tier_rank"])
        dup_mask = assigned["leg_id"].duplicated(keep="first")
        if dup_mask.any():
            print(f"\nWARNING: {int(dup_mask.sum())} duplicate leg_id collisions among positives; keeping highest tier:")
            print(assigned[assigned["leg_id"].isin(assigned.loc[dup_mask, "leg_id"])][
                ["ev_id", "tail_norm", "leg_id", "tier", "method"]
            ].to_string(index=False))
            assigned = assigned[~dup_mask].copy()

        pos = ev_tail_legs.merge(
            assigned[["leg_id", "ev_id", "ev_highest_injury", "tier", "method"]].rename(
                columns={"method": "match_method"}
            ),
            on="leg_id",
            how="inner",
        )
        pos["label"] = 1
    else:
        pos = pd.DataFrame(columns=NOWX_COLUMNS)

    # Sample exact carrier-stratified negatives from the per-year reservoir
    neg = sample_negative_legs(neg_pool, pos, neg_per_pos=args.neg_per_pos, seed=args.seed)
    neg["label"] = 0
    neg["tier"] = ""
    neg["match_method"] = ""
    neg["ev_id"] = ""
    neg["ev_highest_injury"] = ""

    all_df = pd.concat([pos, neg], ignore_index=True)
    all_df = all_df[NOWX_COLUMNS].sort_values(["year", "label", "leg_id"], ascending=[True, False, True]).reset_index(drop=True)

    # Stage C: Quality checks
    problems = qc_nowx_dataset(all_df)
    print_qc_summary(all_df, matches, waterfall_df)
    if problems:
        raise RuntimeError(f"QC failed with {len(problems)} problem(s): {problems}")
    print("\nQC PASSED: 0 problems.")

    # Save per-year and combined leg_sample_nowx files
    for yr in years:
        yr_df = all_df[all_df["year"] == yr]
        yr_path = out_dir / f"leg_sample_nowx_{yr}.csv.gz"
        yr_df.to_csv(yr_path, index=False, compression="gzip")

    all_path = out_dir / "leg_sample_nowx.csv.gz"
    all_df.to_csv(all_path, index=False, compression="gzip")
    print(f"Saved combined sample ({len(all_df):,} rows; {int(all_df['label'].sum()):,} pos) -> {all_path}")

    req_df = build_leg_weather_requests(all_df)
    download_dir = ROOT / "download"
    download_dir.mkdir(parents=True, exist_ok=True)
    req_path = download_dir / "leg_weather_requests.csv"
    req_df.to_csv(req_path, index=False)
    print(f"Saved weather requests ({len(req_df):,} rows) -> {req_path}")
    print(f"\nDone in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
