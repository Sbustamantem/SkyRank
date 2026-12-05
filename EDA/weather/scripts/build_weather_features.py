#!/usr/bin/env python3
"""
build_weather_features.py
Adds airport weather features to the aircraft-day dataset.

Input  (relative to the folder that holds this script):
    aircraft_day\\aircraft_day_all.csv.gz        28 columns, one row per tail number per date
    weather\\iem\\<AIRPORT>_<YEAR>.csv.gz        hourly observations downloaded by download_weather.py
Output (in aircraft_day\\):
    aircraft_day_weather.csv.gz                  original columns + 32 weather columns
    weather_coverage_report.csv                  share of aircraft-days with weather, by year, label and carrier
    weather_missing_airports.csv                 first-leg airports without weather, with the aircraft-days affected

Usage:  python build_weather_features.py
Needs:  pip install pandas numpy
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
EDA_DIR = BASE.parents[1]
AC_CSV = EDA_DIR / "aircraft_day" / "csv" / "aircraft_day_all.csv.gz"
WX_DIR = BASE.parent / "csv" / "iem"
OUT_DIR = EDA_DIR / "aircraft_day" / "csv"

NUM = ["tmpf","dwpf","drct","sknt","gust","vsby","skyl1","skyl2","skyl3","skyl4","p01i"]

RANGES = {"tmpf":(-80,130),"dwpf":(-90,100),"drct":(0,360),"sknt":(0,150),"gust":(0,200),
          "vsby":(0,100),"p01i":(0,10),"skyl1":(0,60000),"skyl2":(0,60000),"skyl3":(0,60000),"skyl4":(0,60000)}

def clean_iem(df):
    df = df.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    df = df.dropna(subset=["valid"])
    for c in NUM:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c, (lo, hi) in RANGES.items():
        if c in df.columns:
            df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
    if "gust" in df.columns and "sknt" in df.columns:
        df.loc[df["gust"].notna() & df["sknt"].notna() & (df["gust"] < df["sknt"]), "gust"] = np.nan
    if "dwpf" in df.columns and "tmpf" in df.columns:
        df.loc[df["dwpf"] > df["tmpf"] + 2, "dwpf"] = np.nan
    if "wxcodes" not in df.columns:
        df["wxcodes"] = ""
    df["wxcodes"] = df["wxcodes"].fillna("").astype(str).str.upper()
    df["_n"] = df.notna().sum(axis=1)
    df = (df.sort_values(["station", "valid", "_n"])
            .drop_duplicates(["station", "valid"], keep="last").drop(columns="_n"))
    return df.reset_index(drop=True)

def add_flags(df):
    df = df.copy()
    ceil = np.full(len(df), np.inf)
    have_sky = np.zeros(len(df), dtype=bool)
    for i in range(1, 5):
        c, l = f"skyc{i}", f"skyl{i}"
        if c in df.columns and l in df.columns:
            cover = df[c].fillna("").astype(str).str.upper()
            have_sky |= cover.ne("").values
            layer = cover.isin(["BKN", "OVC", "VV"]) & df[l].notna()
            ceil = np.fmin(ceil, df[l].where(layer, np.nan).values)
    df["ceiling_ft"] = np.where(np.isinf(ceil), np.where(have_sky, 99999.0, np.nan), ceil)
    wx = df["wxcodes"]
    df["ts"] = wx.str.contains("TS").astype(int)
    df["fz"] = wx.str.contains("FZ").astype(int)
    df["snow"] = wx.str.contains("SN|SG|PL").astype(int)
    p01 = df["p01i"].fillna(0) if "p01i" in df.columns else 0
    df["rain"] = (wx.str.contains("RA|DZ") | (p01 > 0)).astype(int)
    vis, ce = df["vsby"], df["ceiling_ft"]
    cat = np.select([(vis < 1) | (ce < 500), (vis < 3) | (ce < 1000), (vis <= 5) | (ce <= 3000)],
                    [3, 2, 1], default=0).astype(float)
    cat[(vis.isna() & ce.isna()).values] = np.nan
    df["flight_cat"] = cat
    df["ifr"] = np.where(np.isnan(cat), np.nan, (cat >= 2).astype(float))
    df["dew_spread"] = df["tmpf"] - df["dwpf"]
    df["icing_proxy"] = (df["tmpf"].between(14, 36) &
                         ((df["dew_spread"] <= 5) | (df["rain"] == 1) | (df["snow"] == 1))).astype(int)
    df["wind_eff"] = df[["sknt", "gust"]].max(axis=1)
    g = (df["gust"] - df["sknt"]).clip(lower=0)
    df["gustiness"] = g.where(df["gust"].notna(), 0).where(df["sknt"].notna())
    return df

def summarize_window(obs):
    if len(obs) == 0:
        return None
    return dict(n_obs=len(obs), min_vsby=obs.vsby.min(), max_wind=obs.wind_eff.max(),
                max_gustiness=obs.gustiness.max(), min_ceiling=obs.ceiling_ft.min(),
                frac_ifr=obs.ifr.mean(), any_ts=int(obs.ts.max()), any_fz=int(obs.fz.max()),
                any_snow=int(obs.snow.max()), any_rain=int(obs.rain.max()),
                min_tmpf=obs.tmpf.min(), max_tmpf=obs.tmpf.max(),
                min_spread=obs.dew_spread.min(), any_icing=int(obs.icing_proxy.max()))

def airport_day_summaries(wx, pairs, hours=36):
    """wx: cleaned+flagged obs. pairs: DataFrame(station, date). Returns {(station, date): dict}."""
    out = {}
    for st, g in wx.groupby("station"):
        g = g.sort_values("valid").reset_index(drop=True)
        t = g["valid"].values
        for d in pairs.loc[pairs.station == st, "date"].unique():
            lo = np.datetime64(pd.Timestamp(d).tz_localize(None))
            hi = lo + np.timedelta64(hours, "h")
            i, j = np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "left")
            s = summarize_window(g.iloc[i:j])
            if s is not None:
                out[(st, pd.Timestamp(d).normalize())] = s
    return out

AGG = {"n_obs": "sum", "min_vsby": "min", "max_wind": "max", "max_gustiness": "max", "min_ceiling": "min",
       "any_ts": "max", "any_fz": "max", "any_snow": "max", "any_rain": "max", "min_tmpf": "min",
       "max_tmpf": "max", "min_spread": "min", "any_icing": "max"}

def combine_airports(summ, stations, date, prefix):
    rec = [summ[(s, date)] for s in stations if (s, date) in summ]
    out = {f"{prefix}_n_airports_wx": len(rec)}
    if not rec:
        return out
    for k, how in AGG.items():
        vals = [r[k] for r in rec if pd.notna(r[k])]
        out[f"{prefix}_{k}"] = ({"sum": sum, "min": min, "max": max}[how](vals)) if vals else np.nan
    pr = [(r["frac_ifr"], r["n_obs"]) for r in rec if pd.notna(r["frac_ifr"])]
    out[f"{prefix}_frac_ifr"] = np.average([a for a, _ in pr], weights=[b for _, b in pr]) if pr else np.nan
    return out

def build_weather_dataset(ac, wx_dir, return_summaries=False):
    """ac: aircraft-day DataFrame with FlightDate parsed as datetime. wx_dir: folder of <STATION>_<YEAR>.csv.gz."""
    ac = ac.copy()
    ac["_date"] = ac["FlightDate"].dt.normalize()
    ok = lambda s: isinstance(s, str) and len(s) == 3 and s.isalpha()
    ac["_day"] = ac["airports_visited"].fillna("").str.split(",").apply(lambda L: [s for s in L if ok(s)])
    ac["_first"] = [[s for s in (a, b) if ok(s)] for a, b in zip(ac["first_origin"], ac["first_dest"])]
    both = [sorted(set(a) | set(b)) for a, b in zip(ac["_day"], ac["_first"])]   # day airports plus first-leg airports
    pairs = pd.DataFrame({"station": [s for L in both for s in L],
                          "date": [d for L, d in zip(both, ac["_date"]) for _ in L]}).drop_duplicates()
    frames = []
    for f in sorted(Path(wx_dir).glob("*.csv.gz")):
        try:
            w = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        if len(w):
            frames.append(add_flags(clean_iem(w)))
    wx = pd.concat(frames, ignore_index=True)
    summ = airport_day_summaries(wx, pairs)
    rows = []
    for day_st, first_st, d in zip(ac["_day"], ac["_first"], ac["_date"]):
        r = combine_airports(summ, first_st, d, "fl")
        r["fl_n_airports_total"] = len(first_st)
        r.update(combine_airports(summ, day_st, d, "day"))
        r["day_n_airports_total"] = len(day_st)
        rows.append(r)
    base = ac.drop(columns=["_date", "_day", "_first"]).reset_index(drop=True)
    result = pd.concat([base, pd.DataFrame(rows)], axis=1)
    return (result, summ) if return_summaries else result

REQUIRED = ["FlightDate", "airports_visited", "first_origin", "first_dest", "label", "year", "carrier"]


def main():
    if not AC_CSV.exists():
        sys.exit(f"Missing {AC_CSV}")
    if not WX_DIR.exists() or not any(WX_DIR.glob("*.csv.gz")):
        sys.exit(f"No weather files in {WX_DIR}. Run download_weather.py first.")
    ac = pd.read_csv(AC_CSV, parse_dates=["FlightDate"])
    missing = [c for c in REQUIRED if c not in ac.columns]
    if missing:
        sys.exit(f"Columns missing from {AC_CSV.name}: {missing}. Re-run rebuild_aircraft_day.py with the first_* columns.")

    out, summ = build_weather_dataset(ac, WX_DIR, return_summaries=True)
    out.to_csv(OUT_DIR / "aircraft_day_weather.csv.gz", index=False, compression="gzip")
    print(f"Rows: {len(out):,}   columns: {out.shape[1]}   (expect {len(ac.columns) + 32})")

    # ---- coverage report ----
    out["fl_full"] = (out["fl_n_airports_wx"] == 2).astype(int)
    out["day_any"] = (out["day_n_airports_wx"] > 0).astype(int)
    by_year = out.groupby(["year", "label"])[["fl_full", "day_any"]].mean().round(3)
    by_carrier = (out.groupby(["carrier", "label"])["fl_full"].agg(["mean", "count"]).round(3)
                    .rename(columns={"mean": "fl_full_share", "count": "aircraft_days"}))
    by_year.to_csv(OUT_DIR / "weather_coverage_report.csv")
    print("\nShare of aircraft-days with weather at BOTH first-leg airports (fl_full) and at any airport (day_any):")
    print(by_year.to_string())
    print("\nBy label overall:")
    print(out.groupby("label")[["fl_full", "day_any"]].mean().round(3).to_string())
    print("\nBy carrier (largest 10 by aircraft-days):")
    top = by_carrier.groupby("carrier")["aircraft_days"].sum().nlargest(10).index
    print(by_carrier.loc[top].to_string())

    # ---- first-leg airports with no weather on the date ----
    rows = []
    for fo, fd, d, lab in zip(out["first_origin"], out["first_dest"], out["FlightDate"].dt.normalize(), out["label"]):
        for s in (fo, fd):
            if isinstance(s, str) and len(s) == 3 and (s, d) not in summ:
                rows.append((s, lab))
    miss = pd.DataFrame(rows, columns=["airport", "label"])
    if len(miss):
        tab = (miss.groupby("airport")["label"].agg(aircraft_days="count", positives="sum").reset_index()
                   .sort_values("aircraft_days", ascending=False))
        tab["negatives"] = tab["aircraft_days"] - tab["positives"]
    else:
        tab = pd.DataFrame(columns=["airport", "aircraft_days", "positives", "negatives"])
    tab.to_csv(OUT_DIR / "weather_missing_airports.csv", index=False)
    if len(tab):
        print(f"\nFirst-leg airports without weather: {len(tab)} airports; top 15 by aircraft-days:")
        print(tab.head(15).to_string(index=False))
    else:
        print("\nEvery first-leg airport has weather on its dates (weather_missing_airports.csv is empty).")
    print("\nDone.")


if __name__ == "__main__":
    main()
