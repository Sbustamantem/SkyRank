#!/usr/bin/env python3
"""
check_leg_yield.py
==================
Fast dry-run of Plan B (Steps 1-3 in plans/implementation_B_leg_level_design.md)
across all available BTS years (1995..latest) to measure how many positives
survive leg-level cleaning and event-to-leg assignment (Tiers A, B, C).

Optimization: after computing carrier-year exclusions on the full year, we
filter BTS legs to tail numbers appearing in NTSB events before running
clean_legs / add_day_context / add_utc_times / identify_event_legs. This
produces identical leg assignments in ~3-4 minutes instead of ~45 minutes.

Usage:  python check_leg_yield.py [--years 2019 2024 ...]
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

BASE = Path(__file__).resolve().parent
EDA_DIR = BASE.parents[1]
AC_SCRIPTS = EDA_DIR / "aircraft_day" / "scripts"
if str(AC_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(AC_SCRIPTS))

from rebuild_aircraft_day import (
    BTS_DIR,
    ICAO_TO_IATA,
    discover_bts_years,
    find_default_ntsb_csv,
    get_excluded_carriers,
    is_faa_tail,
    load_bts_year,
    load_ntsb,
)

ISD_CSV = EDA_DIR / "weather" / "csv" / "noaa_isd" / "isd-history.csv"
OUT_DIR = BASE.parent / "csv"
PILOT_YEARS = {2000, 2005, 2010, 2016, 2019}


def build_airport_tz(isd_history_csv: Path) -> dict[str, str]:
    h = pd.read_csv(isd_history_csv, dtype=str)
    h = h[h["ICAO"].notna()].copy()
    h["LAT"] = pd.to_numeric(h["LAT"], errors="coerce")
    h["LON"] = pd.to_numeric(h["LON"], errors="coerce")
    h = h.dropna(subset=["LAT", "LON"])
    h = h[(h["LAT"] != 0) | (h["LON"] != 0)]
    k = h["ICAO"].str.startswith("K") & (h["ICAO"].str.len() == 4)
    h["iata"] = np.where(k, h["ICAO"].str[1:], h["ICAO"].map(ICAO_TO_IATA))
    h = h.dropna(subset=["iata"]).drop_duplicates("iata")
    tf = TimezoneFinder()
    h["tz"] = [tf.timezone_at(lat=a, lng=b) for a, b in zip(h["LAT"], h["LON"])]
    return dict(zip(h["iata"], h["tz"].fillna("")))


def clean_legs(bts: pd.DataFrame, excluded_carriers: set[str]) -> pd.DataFrame:
    df = bts[~bts["carrier"].isin(excluded_carriers)]
    df = df[df["faa_valid"] & (df["tail_norm"].str.len() >= 5)]
    df = df[df["Cancelled"] == 0]
    df = df.dropna(subset=["FlightDate", "CRSDepTime", "CRSElapsedTime"])
    df = df[df["Origin"].str.fullmatch(r"[A-Z]{3}") & df["Dest"].str.fullmatch(r"[A-Z]{3}")]
    df = df[df["Origin"] != df["Dest"]]
    df = df[df["CRSElapsedTime"].between(15, 1200)]
    df = df.drop_duplicates(["tail_norm", "FlightDate", "CRSDepTime", "Origin", "Dest"])
    return df.reset_index(drop=True)


def add_day_context(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["tail_norm", "FlightDate", "CRSDepTime"]).reset_index(drop=True)
    df["leg_id"] = (
        df["FlightDate"].dt.strftime("%Y%m%d")
        + "_"
        + df["tail_norm"]
        + "_"
        + df["CRSDepTime"].astype(int).astype(str).str.zfill(4)
    )
    return df


def add_utc_times(df: pd.DataFrame, tz_by_airport: dict[str, str]) -> pd.DataFrame:
    hh = df["CRSDepTime"].astype(int)
    local = df["FlightDate"] + pd.to_timedelta((hh // 100) * 60 + hh % 100, unit="m")
    tzname = df["Origin"].map(tz_by_airport).fillna("")
    parts = [
        local.loc[idx].dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
        for tz, idx in df.groupby(tzname).groups.items()
        if tz
    ]
    dep = pd.concat(parts).reindex(df.index) if parts else pd.Series(pd.NaT, index=df.index)
    out = df.copy()
    out["dep_utc"] = dep
    out["arr_utc"] = dep + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
    return out


def event_datetime_utc(ev: pd.DataFrame, shift_days: int = 0) -> pd.Series:
    hh = pd.to_numeric(ev["ev_time"], errors="coerce")
    mins = (hh // 100) * 60 + (hh % 100)
    dt = pd.to_datetime(ev["ev_date"]).dt.normalize() + pd.to_timedelta(mins, unit="m") + pd.Timedelta(days=shift_days)
    return dt.dt.tz_localize("UTC")


def calibrate_time_shift(ev_date, ev_hhmm, leg_dep_utc, leg_arr_utc, win_min: int = 60) -> dict[int, int]:
    hh = pd.to_numeric(ev_hhmm, errors="coerce")
    mins = (hh // 100) * 60 + (hh % 100)
    win = pd.Timedelta(minutes=win_min)
    counts = {}
    for s in (-1, 0, 1):
        t = (
            pd.to_datetime(ev_date).dt.normalize()
            + pd.to_timedelta(mins, unit="m")
            + pd.Timedelta(days=s)
        ).dt.tz_localize("UTC")
        counts[s] = int(((t >= leg_dep_utc - win) & (t <= leg_arr_utc + win)).sum())
    return counts


def identify_event_legs(events: pd.DataFrame, legs: pd.DataFrame, win_min: int = 60) -> pd.DataFrame:
    win = pd.Timedelta(minutes=win_min)
    by_tail = {k: g for k, g in legs.groupby("tail_norm")}
    rows = []
    for _, ev in events.iterrows():
        rec = dict(ev_id=ev.ev_id, leg_id=None, method="no_tail_date_match", tier="drop", n_candidates=0)
        g = by_tail.get(ev.tail_norm)
        if g is None:
            rows.append(rec)
            continue
        d0 = pd.Timestamp(ev.ev_date).normalize()
        cand, shifted = g[g.FlightDate == d0], ""
        if cand.empty:
            cand, shifted = g[(g.FlightDate - d0).abs() == pd.Timedelta(days=1)], "pm1day_"
        if cand.empty:
            rows.append(rec)
            continue
        rec["n_candidates"] = len(cand)
        dp, de = ev.dprt_norm or "", ev.dest_norm or ""
        has_t = pd.notna(ev.ev_dt_utc)

        def in_win(c):
            return c[(c.dep_utc - win <= ev.ev_dt_utc) & (ev.ev_dt_utc <= c.arr_utc + win)]

        chosen, method, tier = None, "ambiguous", "drop"
        if dp and de:
            r = cand[(cand.Origin == dp) & (cand.Dest == de)]
            if len(r) == 1:
                chosen, method, tier = r.iloc[0], "route", "A"
            elif len(r) > 1 and has_t:
                r2 = in_win(r)
                if len(r2) == 1:
                    chosen, method, tier = r2.iloc[0], "route_time", "A"
        if chosen is None and len(cand) == 1:
            c = cand.iloc[0]
            conflict = (dp and dp != c.Origin) or (de and de != c.Dest)
            chosen, method, tier = c, ("only_leg_route_conflict" if conflict else "only_leg"), ("C" if conflict else "B")
        if chosen is None and has_t:
            r = in_win(cand)
            if len(r) == 1:
                chosen, method, tier = r.iloc[0], "time", "B"
            elif len(r) == 0:
                mid = cand.dep_utc + (cand.arr_utc - cand.dep_utc) / 2
                dist = (mid - ev.ev_dt_utc).abs()
                if dist.min() <= pd.Timedelta(hours=3) and (dist == dist.min()).sum() == 1:
                    chosen, method, tier = cand.loc[dist.idxmin()], "midpoint", "C"
        if chosen is not None:
            rec.update(leg_id=chosen.leg_id, method=shifted + method, tier=("C" if shifted else tier))
        else:
            rec["method"] = "ambiguous"
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Plan B leg-level positive yield across all BTS years.")
    ap.add_argument("--years", nargs="+", type=int, help="Optional subset of years")
    args = ap.parse_args()

    if not ISD_CSV.exists():
        raise SystemExit(f"Missing {ISD_CSV}")
    print("Building airport timezone map from isd-history.csv ...")
    tz_map = build_airport_tz(ISD_CSV)
    expected = {
        "ATL": "America/New_York", "LAX": "America/Los_Angeles", "DEN": "America/Denver",
        "PHX": "America/Phoenix", "ANC": "America/Anchorage", "HNL": "Pacific/Honolulu",
    }
    for a, z in expected.items():
        if tz_map.get(a) != z:
            raise SystemExit(f"Timezone validation failed for {a}: got {tz_map.get(a)!r}, expected {z!r}")
    print(f"  Timezone map OK ({sum(bool(v) for v in tz_map.values())} airports mapped).")

    ntsb = load_ntsb(find_default_ntsb_csv())
    years = sorted(set(args.years)) if args.years else discover_bts_years(BTS_DIR)
    print(f"Processing {len(years)} years: {years[0]}..{years[-1]}")

    all_events = []
    all_legs = []
    missing_tz_total = 0
    cand_legs_total = 0

    for yr in years:
        bts = load_bts_year(yr, BTS_DIR)
        bts_min, bts_max = bts["FlightDate"].min(), bts["FlightDate"].max()
        excl_set = set(get_excluded_carriers(bts, yr).keys())

        ntsb_yr = ntsb[
            (ntsb["ev_year"] == yr)
            & (ntsb["ev_date"] >= bts_min)
            & (ntsb["ev_date"] <= bts_max)
            & (~ntsb["bts_carrier"].isin(excl_set))
            & (ntsb["tail_norm"].apply(is_faa_tail))
        ].copy()

        tails_yr = set(ntsb_yr["tail_norm"])
        bts_sub = bts[bts["tail_norm"].isin(tails_yr)].copy()
        del bts
        gc.collect()

        legs_yr = clean_legs(bts_sub, excl_set)
        legs_yr = add_day_context(legs_yr)
        legs_yr = add_utc_times(legs_yr, tz_map)
        cand_legs_total += len(legs_yr)
        missing_tz_total += int(legs_yr["dep_utc"].isna().sum())
        legs_yr = legs_yr.dropna(subset=["dep_utc"]).copy()

        all_events.append(ntsb_yr)
        all_legs.append(legs_yr[["leg_id", "tail_norm", "FlightDate", "Origin", "Dest", "dep_utc", "arr_utc"]])

    events = pd.concat(all_events, ignore_index=True)
    legs = pd.concat(all_legs, ignore_index=True)
    print(f"\nCandidate event-tail legs: {cand_legs_total:,} (dropped for missing tz: {missing_tz_total:,})")
    print(f"Total eligible NTSB events in BTS windows: {len(events):,}")

    # Pass 1: shift_days=0 to calibrate ev_time vs leg UTC window
    events["ev_dt_utc"] = event_datetime_utc(events, shift_days=0)
    m0 = identify_event_legs(events, legs)
    route_m = m0[m0["method"] == "route"].merge(events[["ev_id", "ev_date", "ev_time"]], on="ev_id")
    route_m = route_m.merge(legs[["leg_id", "dep_utc", "arr_utc"]], on="leg_id")
    cal = calibrate_time_shift(route_m["ev_date"], route_m["ev_time"], route_m["dep_utc"], route_m["arr_utc"])
    print(f"\nTime-shift calibration on {len(route_m)} route-matched Tier-A events: {cal}")
    best_shift = max(cal, key=cal.get)
    print(f"Using best shift_days = {best_shift}")

    # Pass 2: run with calibrated shift
    events["ev_dt_utc"] = event_datetime_utc(events, shift_days=best_shift)
    matches = identify_event_legs(events, legs)
    matches = matches.merge(
        events[["ev_id", "ev_year", "tail_norm", "ev_date", "oper_name", "ev_highest_injury"]],
        on="ev_id",
        how="left",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "ntsb_leg_matches_preview.csv"
    matches.to_csv(out_csv, index=False)

    print("\n=== OVERALL TIER COUNTS (1995-2026) ===")
    print(matches["tier"].value_counts().reindex(["A", "B", "C", "drop"], fill_value=0).to_string())
    assigned = matches[matches["tier"] != "drop"]
    print(f"Total assigned positives (Tiers A+B+C): {len(assigned)} of {len(matches)} eligible events")
    print(f"  Tiers A+B only: {int(matches['tier'].isin(['A', 'B']).sum())}")
    print(f"  Non-pilot years assigned (A+B+C): {int(assigned[~assigned['ev_year'].isin(PILOT_YEARS)].shape[0])}")
    print(f"  Non-pilot years Tiers A+B:        {int(matches[~matches['ev_year'].isin(PILOT_YEARS) & matches['tier'].isin(['A', 'B'])].shape[0])}")

    inj = matches["ev_highest_injury"].fillna("")
    inj_mask = ~inj.isin(["NONE", "UNK", ""])
    print(f"  Injury-only (FATL/SERS/MINR) assigned A+B+C: {int(matches[inj_mask & (matches['tier'] != 'drop')].shape[0])}")
    print(f"  Injury-only (FATL/SERS/MINR) Tiers A+B:      {int(matches[inj_mask & matches['tier'].isin(['A', 'B'])].shape[0])}")

    print("\n=== BY METHOD ===")
    print(matches["method"].value_counts().to_string())

    print("\n=== BY YEAR x TIER ===")
    tab = pd.crosstab(matches["ev_year"], matches["tier"])
    for c in ["A", "B", "C", "drop"]:
        if c not in tab.columns:
            tab[c] = 0
    tab = tab[["A", "B", "C", "drop"]]
    tab["assigned_ABC"] = tab["A"] + tab["B"] + tab["C"]
    print(tab.to_string())
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
