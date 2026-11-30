#!/usr/bin/env python3
"""
download_weather.py
Download hourly airport weather (METAR/ASOS) from the Iowa Environmental Mesonet (IEM)
for the airports and dates that appear in aircraft_day_all.csv.gz.

For every aircraft-day, the window kept is FlightDate 00:00 UTC up to FlightDate + 36 h.
That always contains the local operating day anywhere in the US (UTC-4 to UTC-10),
at the price of some extra hours at the edges. Exact times come later (leg-level design).

Usage
  python download_weather.py --test        one small request; shows what came back
  python download_weather.py --dry-run     counts airports and requests, downloads nothing
  python download_weather.py --limit 5     download only the first 5 station-years (timing test)
  python download_weather.py               download everything (resumable: existing files are skipped)
  python download_weather.py --retry-empty second pass: retry airport-years that came back empty, using alternative station IDs

Needs: pip install requests pandas
Paths are relative to the folder that contains this script (aircraft_day\\ is read from there).
Output: weather\\iem\\<STATION>_<YEAR>.csv.gz  (filtered), plus weather\\weather_download_log.csv
"""
import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent   # folder that holds this script; aircraft_day\ and weather\ live under it
SERVICE = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
VARS = ["tmpf", "dwpf", "drct", "sknt", "gust", "vsby",
        "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4",
        "wxcodes", "p01i"]
SLEEP_BETWEEN = 1.0   # seconds; IEM rate-limits by IP, be polite

# Alternative IEM station IDs for airports that came back empty under their 3-letter BTS code.
# Alaska, Hawaii and the territories: IEM keeps the 4-letter ICAO id (my assumption for each one; a wrong id just stays empty).
# A few contiguous airports whose FAA code differs from the ICAO code (also unverified).
ALT_IDS = {
    "ANC": ["PANC"], "FAI": ["PAFA"], "JNU": ["PAJN"], "ADQ": ["PADQ"], "AKN": ["PAKN"], "BET": ["PABE"],
    "BRW": ["PABR"], "CDV": ["PACV"], "DUT": ["PADU"], "GST": ["PAGS"], "KTN": ["PAKT"], "OME": ["PAOM"],
    "OTZ": ["PAOT"], "PSG": ["PAPG"], "SCC": ["PASC"], "SIT": ["PASI"], "WRG": ["PAWG"], "YAK": ["PAYA"],
    "HNL": ["PHNL"], "ITO": ["PHTO"], "KOA": ["PHKO"], "LIH": ["PHLI"], "OGG": ["PHOG"],
    "BQN": ["TJBQ"], "SJU": ["TJSJ"], "PSE": ["TJPS"], "STT": ["TIST"], "GUM": ["PGUM"],
    "FCA": ["GPI", "KGPI"], "MQT": ["SAW", "KSAW"], "SCE": ["UNV", "KUNV"], "CLD": ["CRQ", "KCRQ"],
    "YUM": ["NYL", "KNYL"], "PBI": ["KPBI"],
}


def candidate_ids(station):
    ids = list(ALT_IDS.get(station, []))
    if station not in ALT_IDS:
        ids.append("K" + station)
    return ids


def write_log(log, out_dir):
    log_path = out_dir.parent / "weather_download_log.csv"
    new = pd.DataFrame(log)
    if log_path.exists():
        new = pd.concat([pd.read_csv(log_path), new]).drop_duplicates(["station", "year"], keep="last")
    new.to_csv(log_path, index=False)
    return log_path


def retry_empty(need, out_dir):
    """Second pass: for airport-years whose file is empty, try the alternative ids and store results under the 3-letter code."""
    log = []
    for _, row in need.iterrows():
        station, year, dates = row["station"], int(row["year"]), row["FlightDate"]
        out = out_dir / f"{station}_{year}.csv.gz"
        if not out.exists():
            continue
        try:
            n_existing = len(pd.read_csv(out))
        except pd.errors.EmptyDataError:
            n_existing = 0
        if n_existing > 0:
            continue
        sts, ets = f"{year}-01-01T00:00:00Z", f"{year + 1}-01-03T00:00:00Z"
        status, via, rows = "no_rows", "", 0
        for cid in candidate_ids(station):
            df = parse(fetch(cid, sts, ets))
            time.sleep(SLEEP_BETWEEN)
            if df is None or df.empty:
                continue
            df["station"] = station
            kept = keep_needed(df, dates)
            if len(kept):
                kept.to_csv(out, index=False, compression="gzip")
                status, via, rows = "ok", cid, len(kept)
                break
        print(f"{station} {year}: {status}" + (f" via {via}, {rows} rows kept" if via else ""))
        log.append({"station": station, "year": year, "status": status, "rows": rows, "via": via})
    return log


def fetch(station, sts, ets, use_all=False, attempts=5):
    """Return the CSV text for one station and time range, or None after repeated failures."""
    # report_type 3 = routine METAR, 4 = special. The default ("all") also returns type 1, the 5-minute
    # high-frequency reports, which exist only in recent years and would make observation density differ by year.
    params = [("station", station), ("sts", sts), ("ets", ets), ("tz", "Etc/UTC"),
              ("format", "onlycomma"), ("latlon", "no"), ("missing", "empty"), ("trace", "empty"),
              ("report_type", "3"), ("report_type", "4")]
    params += [("data", "all")] if use_all else [("data", v) for v in VARS]
    for k in range(attempts):
        try:
            r = requests.get(SERVICE, params=params, timeout=180)
            if r.status_code == 200:
                return r.text
            wait = 30 * (k + 1) if r.status_code in (429, 503) else 5 * (k + 1)
            print(f"    HTTP {r.status_code} for {station}; retrying in {wait}s")
        except requests.RequestException as e:
            wait = 5 * (k + 1)
            print(f"    {type(e).__name__} for {station}; retrying in {wait}s")
        time.sleep(wait)
    return None


def parse(text):
    """Parse IEM CSV text into a DataFrame, or None if it is not a valid data response."""
    if not text or not text.strip():
        return None
    try:
        df = pd.read_csv(io.StringIO(text), comment="#", na_values=["M"], low_memory=False)
    except Exception:
        return None
    if "valid" not in df.columns:
        return None
    df["valid"] = pd.to_datetime(df["valid"], errors="coerce", utc=True)
    return df.dropna(subset=["valid"])


def keep_needed(df, need_dates):
    """Keep rows inside [date 00:00 UTC, date + 36 h) for any needed date."""
    need = pd.DatetimeIndex(sorted(need_dates))
    d0 = df["valid"].dt.tz_convert(None).dt.normalize()
    d1 = (df["valid"] - pd.Timedelta(hours=12)).dt.tz_convert(None).dt.normalize()
    return df[d0.isin(need) | d1.isin(need)]


def get_station_year(station, year, use_all):
    sts, ets = f"{year}-01-01T00:00:00Z", f"{year + 1}-01-03T00:00:00Z"
    df = parse(fetch(station, sts, ets, use_all=use_all))
    if df is None and not use_all:           # variable list rejected? retry once with data=all
        df = parse(fetch(station, sts, ets, use_all=True))
        if df is not None:
            return df, True
    return df, use_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ac-csv", default=str(BASE / "aircraft_day" / "aircraft_day_all.csv.gz"))
    ap.add_argument("--out", default=str(BASE / "weather" / "iem"))
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retry-empty", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out)

    if args.test:
        print("Test request: ATL, 2000-03-01 to 2000-03-02 (UTC)")
        text = fetch("ATL", "2000-03-01T00:00:00Z", "2000-03-02T00:00:00Z")
        df = parse(text)
        if df is None:
            print("Variable list not accepted or no data; trying data=all")
            df = parse(fetch("ATL", "2000-03-01T00:00:00Z", "2000-03-02T00:00:00Z", use_all=True))
        if df is None:
            print("FAILED: no valid CSV came back. Check your internet connection or open this page in a browser:")
            print("  https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help")
            sys.exit(1)
        print(f"OK: {len(df)} rows, columns = {list(df.columns)}")
        print(df.head(3).to_string(index=False))
        return

    ac = pd.read_csv(args.ac_csv, usecols=["FlightDate", "airports_visited"], parse_dates=["FlightDate"])
    pairs = ac.assign(station=ac["airports_visited"].fillna("").str.split(",")).explode("station")
    pairs = pairs[pairs["station"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    pairs["year"] = pairs["FlightDate"].dt.year
    need = (pairs.groupby(["station", "year"])["FlightDate"]
            .apply(lambda s: set(s.dt.normalize())).reset_index())

    n_st = pairs["station"].nunique()
    print(f"Aircraft-days: {len(ac):,} | airports: {n_st} | (airport, date) pairs: "
          f"{len(pairs.drop_duplicates(['station', 'FlightDate'])):,} | station-year requests: {len(need):,}")
    if args.dry_run:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.retry_empty:
        log = retry_empty(need, out_dir)
        if log:
            print("\nRetry results:", pd.DataFrame(log)["status"].value_counts().to_dict(), "| log:", write_log(log, out_dir))
        return
    log, done, use_all = [], 0, False
    for i, row in need.iterrows():
        station, year, dates = row["station"], int(row["year"]), row["FlightDate"]
        out = out_dir / f"{station}_{year}.csv.gz"
        if out.exists():
            continue
        if args.limit and done >= args.limit:
            print(f"Stopped at --limit {args.limit}")
            break
        t0 = time.time()
        df, use_all = get_station_year(station, year, use_all)
        if df is None:
            print(f"[{i + 1}/{len(need)}] {station} {year}: FAILED (will retry on next run)")
            log.append({"station": station, "year": year, "status": "failed", "rows": 0})
        else:
            kept = keep_needed(df, dates)
            kept.to_csv(out, index=False, compression="gzip")
            status = "ok" if len(kept) else "no_rows"
            print(f"[{i + 1}/{len(need)}] {station} {year}: {status}, {len(df):,} downloaded, "
                  f"{len(kept):,} kept ({time.time() - t0:.1f}s)")
            log.append({"station": station, "year": year, "status": status, "rows": len(kept)})
        done += 1
        time.sleep(SLEEP_BETWEEN)

    if log:
        print("\nThis run:", pd.DataFrame(log)["status"].value_counts().to_dict())
        print(f"Log: {write_log(log, out_dir)}")
    print("Done.")


if __name__ == "__main__":
    main()
