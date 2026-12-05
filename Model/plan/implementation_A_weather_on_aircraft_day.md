# Implementation Guide A: Weather on the Aircraft-Day Dataset

Last updated: 2026-11-30

**Purpose.** Decide whether weather adds real predictive value to the current aircraft-day dataset (whose whole-day structure features are probably contaminated), and, if it does, harden the result so it can be trusted. This guide covers: inputs, cleaning rules, feature construction, the exact output columns, the signal tests with pass/fail rules, and the steps to take after a pass or a fail.

**Status of the code in this guide.** Every function was run on small synthetic data (fake hourly weather files and fake aircraft-days) and behaved as described. None of it has been run on your real files yet. The raw IEM column names and units are the standard ones as far as I know; confirm them with the output of `python download_weather.py --test` and the header of one downloaded file before running anything.

---

## 1. The question and the logic

- The current aircraft-day dataset has 113 positives and 5,650 negatives (50 per positive, same year, same carrier mix).
- Whole-day features (`n_legs`, distances, airports visited) may carry after-the-event information. First-leg features carried no signal (ROC-AUC about 0.50).
- Weather is external: an event cannot change it. So if weather separates positives from negatives, that signal is not an aftermath artifact.
- Two weather scopes are built:
  - **`fl_` (first-leg scope, primary):** the first leg's origin and destination only, always at most 2 airports.
  - **`day_` (whole-day scope, secondary):** every airport in `airports_visited`. This one is biased (section 6), so it is only a diagnostic.

---

## 2. Files and paths

Base folder: `C:\Users\ItsAz\.gemini\antigravity\scratch\aviation-datasets\`. **All `.py` files live directly in this folder and use paths relative to their own location** (`aircraft_day\`, `weather\` and the other data folders are its subfolders), so nothing in the code contains `C:\`.

| File | Path under the base folder | Rows | Role |
|---|---|---|---|
| `aircraft_day_all.csv.gz` | `aircraft_day\` | 5,763 | Input |
| `<AIRPORT>_<YEAR>.csv.gz` | `weather\iem\` | Hourly observations kept for that airport-year | Input |
| `weather_download_log.csv` | `weather\` | One per airport-year | Download quality check |
| `build_weather_features.py` | base folder | n/a | Script to create (code in section 5) |
| `aircraft_day_weather.csv.gz` | `aircraft_day\` | 5,763 (same rows) | Output: 28 original + 32 weather = 60 columns |
| `weather_coverage_report.csv` | `aircraft_day\` | One per year and label | Output |
| `bucket_tables.csv`, `weather_signal_results.csv` | `aircraft_day\` | n/a | Outputs of the signal tests |

---

## 3. Input column dictionaries

### 3.1 `aircraft_day_all.csv.gz` (28 columns, one row per tail number per date)

The four `first_*` columns were added in the latest rebuild; their names are assumed, so confirm with `df.columns`.

| Column | Type | Meaning | Use in this guide |
|---|---|---|---|
| `tail_norm` | text | Normalized FAA N-number | Key only |
| `FlightDate` | date | Local date of the flights | Key; defines the weather window |
| `year` | int | 2000, 2005, 2010, 2016 or 2019 | Split key |
| `carrier` | text | BTS carrier code | Matched between classes; not a feature here |
| `month` | int 1 to 12 | Month of the flight date | Feature |
| `day_of_week` | int 1 to 7 | 1 is Monday | Feature |
| `min_crs_dep` | int, HHMM | Scheduled departure of the first leg (local) | Feature after conversion to minutes |
| `first_origin` | text | Origin airport of the first leg | Defines `fl_` scope |
| `first_dest` | text | Destination airport of the first leg | Defines `fl_` scope |
| `first_distance` | miles | Distance of the first leg | Feature |
| `first_crs_elapsed` | minutes | Scheduled duration of the first leg | Feature |
| `first_crs_arr` | int, HHMM | Scheduled arrival of the first leg (local) | Feature after conversion |
| `n_legs` | int | Legs flown that aircraft-day | **Contaminated**; sensitivity check only |
| `total_distance`, `mean_distance`, `max_distance` | miles | Whole-day distances | **Contaminated** |
| `has_longhaul` | 0/1 | 1 if `max_distance` exceeds 1,000 | **Contaminated** |
| `max_crs_arr` | int, HHMM | Scheduled arrival of the last leg | **Contaminated** |
| `last_dest` | text | Destination of the last leg | **Contaminated** |
| `mean_crs_elapsed` | minutes | Mean scheduled leg time | **Contaminated** |
| `airports_visited` | text | Sorted, comma-separated airport codes | Defines `day_` scope |
| `n_unique_airports` | int | Count of those airports | **Contaminated** |
| `n_cancelled`, `n_diverted` | int | Cancelled and diverted legs that day | Diagnostics only, never features |
| `label` | 0/1 | 1 means an NTSB event matched this tail and date | Target |
| `route_matched` | bool | True if the NTSB route appears as a leg that day | Diagnostic; True only for positives, so using it leaks the answer |
| `ev_id` | text | NTSB event ID (blank for negatives) | Key only |
| `ev_highest_injury` | text | FATL, SERS, MINR, NONE or UNK (blank for negatives) | Used only for the injury-only robustness check |

### 3.2 Raw IEM files `weather\iem\<AIRPORT>_<YEAR>.csv.gz`

One row per observation (routine or special report only, report types 3 and 4), already filtered by `download_weather.py` to the windows you need. Empty cell means missing. Roughly 10,000 rows per airport-year before filtering is the expected size; a file with tens of thousands of rows means 5-minute reports slipped in.

| Column | Type and unit | Meaning |
|---|---|---|
| `station` | text | Three-letter airport ID |
| `valid` | timestamp, UTC | Observation time |
| `tmpf` | degrees F | Air temperature |
| `dwpf` | degrees F | Dew point |
| `drct` | degrees | Wind direction (not used: cross-wind needs runway headings) |
| `sknt` | knots | Sustained wind speed |
| `gust` | knots | Gust speed; empty means no gust reported |
| `vsby` | statute miles | Visibility (reports are capped around 10) |
| `skyc1` to `skyc4` | text | Cloud cover per layer: CLR, SKC, FEW, SCT, BKN, OVC, VV |
| `skyl1` to `skyl4` | feet above ground | Cloud base height of each layer |
| `wxcodes` | text | Present-weather codes separated by spaces, such as `TSRA`, `-SN`, `FZRA BR` |
| `p01i` | inches | Precipitation in the last hour |

### 3.3 `weather\weather_download_log.csv`

| Column | Meaning |
|---|---|
| `station` | Airport ID |
| `year` | Year requested |
| `status` | `ok`, `no_rows` (no data in the windows) or `failed` (to be retried) |
| `rows` | Observations kept |

---

## 4. Cleaning rules (what the code does, and why)

| # | Rule | Reason |
|---|---|---|
| 0 | Download only IEM report types 3 (routine) and 4 (special) | IEM's default also returns type 1, 5-minute high-frequency reports, in recent years. In your first test, ABE returned about 10,500 rows for 2000, 2005 and 2010 but 80,835 and 114,301 for 2016 and 2019. More observations per window makes minimum and maximum statistics more extreme, so features would shift by year for reasons unrelated to weather |
| 1 | Parse `valid` as UTC; drop rows that fail | Time alignment is everything |
| 2 | Convert all numeric columns to numbers | Text sneaks in as `M` or blanks |
| 3 | Set to missing when outside plausible ranges: temperature -80 to 130, dew point -90 to 100, direction 0 to 360, wind 0 to 150, gust 0 to 200, visibility 0 to 100, precipitation 0 to 10, cloud base 0 to 60,000 | Sensor and transcription errors; IEM's historical archive gets little quality control |
| 4 | If gust is below sustained wind, set gust to missing | Physically impossible |
| 5 | If dew point exceeds temperature by more than 2 degrees, set dew point to missing | Impossible beyond rounding |
| 6 | One row per (station, time): keep the row with the most non-missing values | Routine and special reports can share a timestamp |
| 7 | Upper-case `wxcodes`; blank becomes empty text | Reliable substring flags |
| 8 | Ceiling is the lowest cloud base among layers with cover BKN, OVC or VV. If sky was reported and no such layer exists, the ceiling is 99,999 (unlimited). If no sky data, it is missing | Standard aviation definition |
| 9 | Flags per observation: thunderstorm (`TS` in codes), freezing (`FZ`), snow (`SN`, `SG` or `PL`), rain (`RA`, `DZ`, or precipitation above 0) | Present-weather coding |
| 10 | Flight category from visibility and ceiling: LIFR (3) if visibility under 1 mile or ceiling under 500 ft; IFR (2) if under 3 miles or under 1,000 ft; MVFR (1) if up to 5 miles or up to 3,000 ft; otherwise VFR (0). Missing if both are missing | Standard US categories |
| 11 | Effective wind is the larger of sustained wind and gust. Gustiness is gust minus sustained wind, 0 when no gust was reported, missing if wind is missing | Gust spread matters more than the average |
| 12 | Icing proxy: temperature between 14 and 36 degrees F and (dew-point spread at most 5, or rain, or snow) | **Crude** stand-in for visible moisture near freezing. Treat as weak |
| 13 | Window per aircraft-day: from 00:00 UTC on `FlightDate` for 36 hours | Always contains the local operating day anywhere in the US (UTC-4 to UTC-10); adds some adjacent hours |
| 14 | Airport-years with `no_rows` or `failed` status are left as missing weather | Never fill invented values |

### Code A1: constants, cleaning and flags

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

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
```

---

## 5. Building the weather features

Steps:

1. For every (airport, date) pair that appears in the dataset, summarize the observations in the 36-hour window (`airport_day_summaries`).
2. For each aircraft-day, combine the airports of each scope into one set of worst-case features (`combine_airports`): minimum visibility, maximum wind, lowest ceiling, any thunderstorm, and so on.
3. Attach the result to the 28 original columns (`build_weather_dataset`).

### Code A2: summaries, combination, and dataset builder

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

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
```

### Code A3: minimal main block

The ready-made `build_weather_features.py` already contains A1, A2 and a fuller main block that also writes `weather_coverage_report.csv` (by year, label and carrier) and `weather_missing_airports.csv` (first-leg airports with no weather, with the aircraft-days affected). The block below is only the minimal version for reference.

```python
if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent     # the folder that holds this script
    ac = pd.read_csv(BASE / "aircraft_day" / "aircraft_day_all.csv.gz", parse_dates=["FlightDate"])
    out = build_weather_dataset(ac, BASE / "weather" / "iem")
    out.to_csv(BASE / "aircraft_day" / "aircraft_day_weather.csv.gz", index=False, compression="gzip")
    print("rows:", len(out), "columns:", out.shape[1])           # expect 5,763 and 60
    cov = (out.assign(fl_full=(out["fl_n_airports_wx"] == 2), day_any=(out["day_n_airports_wx"] > 0))
              .groupby(["year", "label"])[["fl_full", "day_any"]].mean().round(3))
    cov.to_csv(BASE / "aircraft_day" / "weather_coverage_report.csv")
    print(cov.to_string())
```

Run it from the base folder: `python build_weather_features.py`.

### Quality checks to read before modeling

- `rows` is 5,763 and `columns` is 60. If the base file does not have 28 columns, the count shifts accordingly.
- **Coverage by label.** The share of aircraft-days with both first-leg airports observed (`fl_full`) should be similar for positives and negatives. Small airports without weather stations may differ by class, and regional carriers fly them more. If positives and negatives differ by more than a few points, results on the full set are biased. Use only rows with `fl_n_airports_wx == 2` and report the counts per class.
- **Row counts by status** in `weather_download_log.csv`: how many `failed` and `no_rows`. Rerun the download for failures before building. Airports in Alaska, Hawaii and the territories, and a few contiguous ones, came back empty under their 3-letter code; `python download_weather.py --retry-empty` retries them with alternative IDs.
- **`weather_missing_airports.csv`:** the first-leg airports that still have no weather, sorted by aircraft-days affected. If they concentrate in one carrier (Alaska or Hawaiian, for example), dropping those rows changes the carrier mix of the primary subset, so report it.
- Spot-check three aircraft-days by hand: pick an airport and date, open its file, and compare the minimum visibility and maximum wind with the output.

---

## 6. Output column dictionary: the 32 new columns of `aircraft_day_weather.csv.gz`

Each measure exists twice: with prefix `fl_` (first-leg scope) and `day_` (whole-day scope).

| Column (with prefix) | Type and unit | Definition | Missing when |
|---|---|---|---|
| `n_airports_wx` | int | Airports in the scope with at least one observation in the window | Never missing (0 if none) |
| `n_obs` | int | Total observations used (summed across airports) | No observations |
| `min_vsby` | miles | Lowest visibility | No visibility reports |
| `max_wind` | knots | Highest effective wind (sustained or gust) | No wind reports |
| `max_gustiness` | knots | Largest gust minus sustained wind | No wind reports |
| `min_ceiling` | feet | Lowest BKN/OVC/VV cloud base; 99,999 means none | No sky reports |
| `frac_ifr` | 0 to 1 | Share of observations in IFR or LIFR (weighted by observations) | No usable visibility or ceiling |
| `any_ts` | 0/1 | Thunderstorm reported | No observations |
| `any_fz` | 0/1 | Freezing precipitation or fog reported | No observations |
| `any_snow` | 0/1 | Snow, snow grains or ice pellets reported | No observations |
| `any_rain` | 0/1 | Rain or drizzle reported, or precipitation above 0 | No observations |
| `min_tmpf`, `max_tmpf` | degrees F | Temperature extremes | No temperature reports |
| `min_spread` | degrees F | Smallest temperature minus dew point | Missing temperature or dew point |
| `any_icing` | 0/1 | Crude icing proxy (rule 12) | No observations |
| `n_airports_total` (columns `fl_n_airports_total`, `day_n_airports_total`) | int | Airports in the scope (denominator for coverage) | Never missing |

Total: 15 measures times 2 scopes, plus 2 totals, gives 32 columns.

**Important bias in the `day_` scope.** Worst-case statistics get more extreme as the number of airports grows, and positive days are shorter (fewer airports) because the event cuts the day. So `day_` features mix real weather with day length. Use `fl_` for the primary test and treat `day_` only as a diagnostic. The `fl_` scope also has a limit: the event may have happened on a later leg whose airports are not in the first leg.

---

## 7. Signal tests

### 7.1 Which rows

- Primary subset: `fl_n_airports_wx == 2`. Print positives and negatives per year.
- Use the same rows for every model compared. A model trained on a different subset is not comparable.

### 7.2 The bucket check (before any model)

For each main variable (`fl_min_vsby`, `fl_max_wind`, `fl_min_ceiling`, `fl_frac_ifr`), split rows into quintiles and compare the share of positives in each. Because negatives are sampled at 50 per positive, the shares are not real event rates, but ratios between buckets are valid evidence of relative risk. For binary flags (`fl_any_ts`, `fl_any_fz`, `fl_any_icing`), compare the share of positives among flagged rows with unflagged rows.

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def bucket_table(df, col, q=5):
    b = pd.qcut(df[col], q=q, duplicates="drop")
    g = df.groupby(b, observed=True)["label"].agg(pos="sum", n="count").reset_index()
    base = df["label"].mean()
    g["pos_share"] = g.pos / g.n
    g["ratio_to_overall"] = g.pos_share / base
    ci = [wilson(k, n) for k, n in zip(g.pos, g.n)]
    g["lo95"], g["hi95"] = [c[0] for c in ci], [c[1] for c in ci]
    return g

def paired_auc_diff(y, s_new, s_base, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); d = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() in (0, len(b)):
            continue
        d.append(roc_auc_score(y[b], s_new[b]) - roc_auc_score(y[b], s_base[b]))
    return float(np.mean(d)), np.percentile(d, [2.5, 97.5])
```

Usage:

```python
df = pd.read_csv("aircraft_day/aircraft_day_weather.csv.gz")      # relative to the base folder
df = df[df["fl_n_airports_wx"] == 2].copy()
df["fl_min_ceiling_cap"] = df["fl_min_ceiling"].clip(upper=12000)   # many ceilings are 99,999 = none
df["fl_min_vsby_cap"] = df["fl_min_vsby"].clip(upper=10)
tables = [bucket_table(df, c).assign(variable=c) for c in ["fl_min_vsby_cap", "fl_max_wind", "fl_min_ceiling_cap", "fl_frac_ifr"]]
pd.concat(tables).to_csv("aircraft_day/bucket_tables.csv", index=False)
```

Read it as: `ratio_to_overall` should rise toward the bad-weather buckets (low visibility, low ceiling, high wind, high IFR share). A flat or zig-zag pattern is no signal. Wilson intervals (`lo95`, `hi95`) are wide with 113 positives, so only large differences mean anything.

### 7.3 Feature sets

| Set | Features | Purpose |
|---|---|---|
| `B` | `month`, `day_of_week`, `dep_min`, `first_distance`, `first_crs_elapsed`, `first_arr_min` | Baseline (no signal before) |
| `W_compact` | `fl_min_vsby_cap`, `fl_max_wind`, `fl_min_ceiling_cap`, `fl_any_ts`, `fl_any_fz`, `fl_any_icing` | Weather only, 6 features |
| `W_full` | `W_compact` plus `fl_max_gustiness`, `fl_frac_ifr`, `fl_any_snow`, `fl_any_rain`, `fl_min_tmpf`, `fl_min_spread` | Weather only, 12 features (about 9 positives per feature, so regularize) |
| `BW` | `B` plus `W_compact` | Main model to report |
| `A` | The full scheduled set from `baseline_model.py` | Contaminated reference |
| `AW` | `A` plus `W_compact` | Diagnostic only |

`dep_min` and `first_arr_min` are `min_crs_dep` and `first_crs_arr` converted from HHMM to minutes after midnight, as in `baseline_model.py`.

### 7.4 The ready-made script `baseline_weather.py`

`baseline_weather.py` implements sections 7.1 to 7.5: it keeps the rows with full first-leg weather, writes `bucket_tables.csv`, runs the six feature sets with leave-one-year-out logistic and gradient-boosting models, writes `weather_signal_results.csv` and `weather_signal_paired.csv`, prints the logistic coefficients, runs the injury-only check and the permutation test, and ends with an automated PASS/FAIL summary for tests 2, 3, 4, 6 and 7. Tests 1 (bucket pattern) and 5 (coefficient signs) still need your eyes. Run it with `python baseline_weather.py` (add `--boot 200 --perm 50` for a quick trial). The manual changes below describe what it does, in case you want to adapt `baseline_model.py` yourself.

### 7.4b Changes to the baseline script (manual version)

Copy `baseline_model.py` to `baseline_weather.py` and make these changes:

```python
# 1. load the new file and restrict to the primary subset
path = sys.argv[1] if len(sys.argv) > 1 else str(BASE / "aircraft_day" / "aircraft_day_weather.csv.gz")
df = pd.read_csv(path)
df = df[df["fl_n_airports_wx"] == 2].reset_index(drop=True)
df["fl_min_ceiling_cap"] = df["fl_min_ceiling"].clip(upper=12000)
df["fl_min_vsby_cap"] = df["fl_min_vsby"].clip(upper=10)

# 2. replace FEATURE_SETS with the table above, for example
B = ["month", "day_of_week", "dep_min", "first_distance", "first_crs_elapsed", "first_arr_min"]
W_COMPACT = ["fl_min_vsby_cap", "fl_max_wind", "fl_min_ceiling_cap", "fl_any_ts", "fl_any_fz", "fl_any_icing"]
W_FULL = W_COMPACT + ["fl_max_gustiness", "fl_frac_ifr", "fl_any_snow", "fl_any_rain", "fl_min_tmpf", "fl_min_spread"]
A = FEATURE_SETS["A_all_scheduled"]          # keep the old set under this name before overwriting
FEATURE_SETS = {"B": B, "W_compact": W_COMPACT, "W_full": W_FULL, "BW": B + W_COMPACT, "A": A, "AW": A + W_COMPACT}

# 3. keep out-of-fold scores: before the loops add  oof = {}
#    and right after scores are computed for each (fs_name, kind):  oof[(fs_name, kind)] = scores.copy()

# 4. after the loops: paired comparison against the baseline
for kind in ["logistic", "gbm"]:
    for new in ["W_compact", "BW"]:
        d, ci = paired_auc_diff(y_all, oof[(new, kind)], oof[("B", kind)])
        print(f"{new} minus B ({kind}): delta ROC-AUC {d:+.3f}  95% CI {ci[0]:+.3f} to {ci[1]:+.3f}")
```

(`paired_auc_diff` is in code A3; paste it into the baseline file or import it.) Because the rows with full weather coverage are a subset, the old baseline numbers (0.50 for `B`) will shift slightly. Always compare within this subset.

### 7.5 Pass or fail gate

| # | Test | Passes if |
|---|---|---|
| 1 | Bucket check | At least one primary variable has a clear monotone rise of `ratio_to_overall` toward bad weather, and the worst bucket's interval excludes the best bucket's estimate |
| 2 | `W_compact` ROC-AUC (logistic) | The bootstrap 95% interval lower bound is above 0.5 |
| 3 | Paired difference `BW` minus `B` | The 95% interval for the difference is entirely above 0 |
| 4 | Years | The held-out ROC-AUC is above 0.5 in at least 4 of the 5 years |
| 5 | Direction | Coefficients point the physically plausible way: lower visibility, lower ceiling, stronger wind, thunderstorms, freezing conditions, all raise the score |
| 6 | Subsets | Same conclusion with only injury positives (`ev_highest_injury` in FATL, SERS, MINR) and with only rows where both airports have observations |
| 7 | Optional permutation check | Shuffle labels within year 200 times; the observed ROC-AUC exceeds the 95th percentile of shuffled results |

| Outcome | Meaning | Next |
|---|---|---|
| Tests 1 to 6 pass | A weather signal exists in this data | Section 8, then Guide B to sharpen it |
| Some pass, some fail | Weak or fragile evidence | Do not report it as a result; go to Guide B with the weather already downloaded |
| All fail | No signal is detectable here. This could mean none exists, or that this design dilutes it (the event may not be on the first leg) | Section 9 |

---

## 8. If the gate passes: hardening steps

1. **Report only `BW` or `W_compact`.** Do not report `A` or `AW`; they contain contaminated features.
2. **Check against day length.** Add `n_legs` to `BW` as a control. If the weather coefficients stay about the same, the effect is not just day length. If they collapse, weather and shortened days are entangled, so go to Guide B before drawing conclusions.
3. **Remove the "windy airport" effect.** For each airport and month, compute the percentile of that day's `max_wind` (and `min_vsby`) among all downloaded airport-days. Use the percentiles as features (`fl_wind_pctile`, `fl_vsby_pctile`) and rerun. If the signal vanishes, the model was learning which airports are windy, not which days are bad.
4. **Check airport concentration.** Tabulate `first_origin` for positives versus negatives. If a few airports hold a large share of positives, rerun leaving each of them out in turn.
5. **Check time stability.** Train on 2000, 2005 and 2010, then test on 2016 and 2019.
6. **Check by carrier.** The sample is matched on carrier, but report ROC-AUC for the three or four largest carriers separately.
7. **Write it up** as an association between conditions and events, with the confidence intervals and the sample sizes. The scores rank aircraft-days; they are not probabilities, because the sample has 50 safe aircraft-days per event.
8. **Freeze the data.** Keep a copy of `aircraft_day_weather.csv.gz` and the scripts used, so the result can be reproduced.

---

## 9. If the gate fails or is ambiguous

- Keep the weather files; Guide B reuses them (for the same five years, airports that appear in the positives are already covered).
- Record the result as "no weather signal detected at the aircraft-day level with 113 positives; first-leg scope may dilute the effect."
- Move to Guide B. It aligns weather with the exact leg and removes the whole-day leakage.

---

## 10. Execution checklist

1. `python download_weather.py` (version with report types 3 and 4) finished; `weather_download_log.csv` has few `failed` rows.
2. Confirm raw columns and units against section 3.2.
3. Create `build_weather_features.py` from A1, A2 and A3; run it.
4. Read the coverage report; decide the row subset.
5. Run the bucket check and save `bucket_tables.csv`.
6. Create `baseline_weather.py`; run it; save `weather_signal_results.csv`.
7. Apply the gate in 7.5.
8. Pass: section 8. Fail or ambiguous: section 9 and Guide B.

## 11. Known limitations

- The 36-hour window includes adjacent hours, which dilutes weather effects somewhat.
- The first-leg scope misses events on later legs; the day scope is biased by airport count.
- Airports without a weather station have no data, and regional carriers use them more.
- The icing proxy is crude, and cross-wind is not computed.
- IEM's historical archive has little quality control, and I have not verified station coverage for 2000.
- With 113 positives, only moderate effects can be detected (about plus or minus 0.056 in ROC-AUC).
- Scores rank aircraft-days and are not calibrated probabilities.
