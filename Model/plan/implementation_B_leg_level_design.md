# Implementation Guide B: Leg-Level, Point-in-Time Design

Last updated: 2026-11-30

**Purpose.** Rebuild the dataset so that each row is one flight leg described only by what was known before it departed, with the event assigned to the specific leg where it happened. This removes the whole-day contamination by construction and lets weather line up exactly with the event.

**Status of the code in this guide.** The functions for cleaning legs, adding day context, UTC times, event-to-leg matching, negative sampling, weather joins and quality checks were run on small synthetic data and behaved as described. Not tested: the airport timezone builder (needs the `timezonefinder` package and your `isd-history.csv`), the driver script as a whole, and anything on your real files. The BTS, NTSB and IEM column names are the ones used in your existing scripts or the standard ones as far as I know; verify the unverified ones listed in section 2.

---

## 1. Design decisions

| # | Decision | Choice | Why |
|---|---|---|---|
| D1 | Unit | One flight leg (tail, date, origin, destination, scheduled departure) | The event happened on one leg |
| D2 | Population | Legs that actually departed (`Cancelled == 0`), clean FAA tails, carrier-years not excluded | A pre-departure score is for flights that depart |
| D3 | Label | 1 if the NTSB event is assigned to that leg | Accident or incident, as before |
| D4 | Positive confidence tiers | A: route match (or route plus time); B: time window or only leg that day; C: nearest midpoint, one-day date shift, or route conflict | Lets you test results at several levels of label certainty |
| D5 | Negatives | 50 per positive, same year, carrier-stratified, from legs not on any positive aircraft-day | Same matching as before; avoids same-day contamination |
| D6 | Features | Known before departure only (own scheduled leg, earlier legs that day, airport size, weather) | Removes after-the-event information by construction |
| D7 | Weather | Observation at origin at departure (latest at or before); destination latest before departure; destination nearest arrival | The third variant is not forecast-feasible: it describes conditions, not a forecast |
| D8 | Evaluation | Leave-one-year-out, bootstrap intervals, tier and severity sensitivity checks | Small sample |

**Expected positives.** The aircraft-day data had 61 route-matched positives in 5 years (about 12 a year), so expect roughly 60 tier A positives plus more from tiers B and C. These are my estimates until you run it. Approximate 95% intervals on ROC-AUC (Hanley-McNeil, assuming an AUC near 0.6): about plus or minus 0.076 at 61 positives, 0.056 at 113, 0.035 at 300.

---

## 2. Inputs and column dictionaries

### 2.1 BTS monthly files (`safe_flights\bts_ontime\<year>\*.zip`)

Loaded by the existing `load_bts_year` in `rebuild_aircraft_day.py`. No change is needed for the columns below. Print `raw_cols` for one file of each year to confirm the names; older years may use different names.

| Column | Type | Meaning | Used for |
|---|---|---|---|
| `FlightDate` | date | Local flight date | Key; matching to NTSB |
| `IATA_CODE_Reporting_Airline` (older: `UniqueCarrier`) | text | Carrier code, stored as `carrier` | Stratification; exclusions |
| `Tail_Number` | text | Aircraft registration as reported (stored as `tail_norm`) | Matching |
| `Origin`, `Dest` | text | Three-letter airport codes | Route; weather join |
| `CRSDepTime`, `CRSArrTime` | int, HHMM local | Scheduled departure and arrival | Features; time conversion |
| `CRSElapsedTime` | minutes | Scheduled duration | Arrival time; feature |
| `Distance` | miles | Leg distance | Feature |
| `Cancelled`, `Diverted` | 0/1 | Flags | `Cancelled` filters the population; neither is a feature |
| `DayOfWeek` | int | BTS day of week | Not used (recomputed) |

Optional: the flight number column (`Flight_Number_Reporting_Airline`, or `FlightNum` in older files, unverified) is useful for audits.

### 2.2 NTSB filtered table (`crash_incident\ntsb\ntsb_part121_schd_us_1995_2019.csv`)

| Column | Meaning | Needed for |
|---|---|---|
| `ev_id` | Event ID | Key |
| `ev_date` | Event date | Matching legs by day |
| `ev_time` | Event time as HHMM, reported as UTC (per the earlier audit) | Time tiebreaker |
| `ev_tmzn` | Time zone code of `ev_time` | Confirm it is `UTC` |
| `regis_no` | Aircraft registration | Tail match |
| `dprt_apt_id`, `dest_apt_id` | Departure and destination airports | Route match |
| `oper_name` | Operator name | Carrier audit |
| `ev_highest_injury` | FATL, SERS, MINR, NONE, UNK | Severity (never a feature) |

**Check first.** The filtered CSV may not contain `ev_time` and `ev_tmzn` (the rebuild script only reads seven columns, and the rest were never inspected). Run `pd.read_csv(path, nrows=0).columns`. If they are missing, re-export them from the MDB when the filtered table is regenerated.

### 2.3 NOAA `isd-history.csv` (airport coordinates for timezones)

Standard layout as far as I know (verify against your copy): `USAF`, `WBAN`, `STATION NAME`, `CTRY`, `STATE`, `ICAO`, `LAT`, `LON`, `ELEV(M)`, `BEGIN`, `END`. US airports appear with a four-letter code such as `KATL`; stripping the leading K gives the three-letter code used by BTS. Alaska, Hawaii and territories use other prefixes (PA, PH, TJ and so on) and need the small lookup table `ICAO_TO_IATA` from `rebuild_aircraft_day.py`.

### 2.4 IEM weather

Same columns as in Guide A section 3.2, in a **separate folder** `weather\iem_legs\` (section 4, step 5).

### 2.5 FAA aircraft registry (optional, phase 2)

Standard layout as far as I know (confirm with `ardata.pdf`): `MASTER.txt` has the N-number, manufacturer model code, year manufactured, engine type and status. `ACFTREF.txt` maps the model code to manufacturer, model, number of seats, number of engines and weight class. Download it manually in a browser. Warning: tail numbers are reused over time, and aircraft retired long ago may be missing from the current registry, so aircraft age is unreliable for 2000 to 2010.

---

## 3. Output files and column dictionaries

Output folder: `leg_level\` under the base folder.

### 3.1 `ntsb_leg_matches.csv` (audit file, one row per NTSB event)

| Column | Meaning |
|---|---|
| `ev_id` | NTSB event ID |
| `n_candidates` | Legs of that tail on that day (or the adjacent day) |
| `leg_id` | Assigned leg, empty if none |
| `method` | `route`, `route_time`, `only_leg`, `time`, `midpoint`, `only_leg_route_conflict`, `ambiguous`, `no_tail_date_match`; prefixed `pm1day_` when the adjacent day was used |
| `tier` | A, B, C or `drop` |

Add `year`, `tail_norm`, `ev_date`, `ev_dt_utc`, `oper_name` and `ev_highest_injury` by merging with the event table before saving, so the file reads on its own.

### 3.2 `leg_weather_requests.csv` (two columns)

| Column | Meaning |
|---|---|
| `FlightDate` | UTC-safe date (each leg's date and the next day) |
| `airports_visited` | `"<Origin>,<Dest>"` of the leg |

This lets `download_weather.py` be reused without changes.

### 3.3 `leg_sample_nowx.csv.gz` (sample before weather)

Identifiers and labels:

| Column | Type | Meaning |
|---|---|---|
| `leg_id` | text | `YYYYMMDD_tail_HHMM`, unique |
| `tail_norm` | text | FAA N-number |
| `FlightDate` | date | Local date |
| `year` | int | Year of `FlightDate` |
| `carrier` | text | BTS carrier code |
| `Origin`, `Dest` | text | Airport codes |
| `dep_utc`, `arr_utc` | timestamp UTC | Scheduled departure; scheduled arrival (departure plus scheduled elapsed time) |
| `label` | 0/1 | 1 if an NTSB event is assigned to this leg |
| `tier` | text | A, B or C for positives; empty for negatives |
| `match_method` | text | How the event was assigned (see 3.1) |
| `ev_id` | text | Event ID (positives only) |
| `ev_highest_injury` | text | Severity (positives only); never a feature |

Pre-departure features:

| Column | Type | Meaning |
|---|---|---|
| `dep_hour_local` | int 0 to 24 | `CRSDepTime // 100` |
| `crs_elapsed_min` | minutes | Scheduled duration |
| `distance_mi` | miles | Leg distance |
| `month`, `day_of_week` | int | Calendar |
| `leg_index_in_day` | int | 1 for the aircraft's first leg of the day; counts only earlier scheduled legs |
| `sched_turn_min` | minutes | Scheduled time on the ground since the previous leg arrived at this airport; missing when the previous leg did not arrive here or the gap is outside 0 to 600 |
| `origin_dep_count` | int | Legs departing this origin that year in the cleaned BTS data (airport size) |

### 3.4 `leg_level_all.csv.gz` (final: 3.3 plus weather)

Weather columns come in three blocks, each with the same 12 measures plus the age of the observation:

| Prefix | Observation used | Forecast-feasible? |
|---|---|---|
| `wo_dep_` | Origin airport, latest observation at or before `dep_utc` (at most 90 minutes old) | Yes |
| `wd_dep_` | Destination airport, latest observation at or before `dep_utc` | Yes (persistence) |
| `wd_arr_` | Destination airport, nearest observation to `arr_utc` (within 90 minutes) | **No**: conditions on arrival, not known at departure |

| Suffix | Unit | Meaning |
|---|---|---|
| `vsby` | statute miles | Visibility |
| `wind_eff` | knots | Larger of sustained wind and gust |
| `gustiness` | knots | Gust minus sustained wind |
| `ceiling_ft` | feet | Lowest BKN/OVC/VV base; 99,999 means none |
| `tmpf` | degrees F | Temperature |
| `dew_spread` | degrees F | Temperature minus dew point |
| `ts`, `fz`, `snow`, `rain` | 0/1 | Thunderstorm, freezing, snow, rain in the report |
| `flight_cat` | 0 to 3 | VFR, MVFR, IFR, LIFR |
| `icing_proxy` | 0/1 | Crude icing stand-in |
| `obs_age_min` | minutes | Observation time versus the leg time (non-negative for the `dep` blocks) |

Total weather columns: 3 blocks times 13 = 39.

**Compact modeling set (10 features, for 60 to 120 positives):** `dep_hour_local`, `distance_mi`, `leg_index_in_day`, `month`, `origin_dep_count`, `wo_dep_flight_cat`, `wo_dep_wind_eff`, `wo_dep_ts`, `wd_arr_flight_cat`, `wd_arr_wind_eff`. For a forecast-feasible variant, replace the two `wd_arr_` columns with `wd_dep_flight_cat` and `wd_dep_wind_eff`.

---

## 4. Pipeline and exact cleaning steps

All code blocks go into scripts in the base folder that sit next to `rebuild_aircraft_day.py`, so you can import its functions (`load_bts_year`, `get_excluded_carriers`, `load_ntsb`, `is_faa_tail`). Use paths relative to the script folder, for example `BASE = Path(__file__).resolve().parent` and `BASE / "leg_level"`. In `rebuild_aircraft_day.py` itself, replace the hard-coded `BASE = Path(r"C:\...")` line with `BASE = Path(__file__).resolve().parent` so that its `BASE` is relative too.

### Step 1: airport timezones (not tested)

BTS departure times are local, NTSB event times are UTC, and weather is UTC, so every airport needs a timezone. This uses the coordinates in `isd-history.csv`.

```python
# pip install timezonefinder
import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder
from rebuild_aircraft_day import ICAO_TO_IATA

def build_airport_tz(isd_history_csv):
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

# validation: stop if any of these is wrong
expected = {"ATL": "America/New_York", "LAX": "America/Los_Angeles", "DEN": "America/Denver",
            "PHX": "America/Phoenix", "ANC": "America/Anchorage", "HNL": "Pacific/Honolulu"}
# tz = build_airport_tz(ISD_HISTORY)
# for a, z in expected.items(): print(a, tz.get(a), "OK" if tz.get(a) == z else "<-- CHECK")
```

Print the share of legs whose origin has no timezone; those legs get no UTC time and are dropped. Add the missing airports by hand if the share exceeds about 1%.

### Step 2: clean the legs of one year

Rules applied by `clean_legs` (in this order):

| # | Rule | Reason |
|---|---|---|
| 1 | Drop excluded carrier-years | Unusable tail codes |
| 2 | Keep only FAA-pattern tails of at least 5 characters | Removes placeholders and truncated codes |
| 3 | Keep `Cancelled == 0` | Only flights that departed |
| 4 | Drop rows missing date, scheduled departure or scheduled duration | Times are needed |
| 5 | Keep origin and destination that are three capital letters and differ | Removes malformed rows |
| 6 | Keep scheduled duration from 15 to 1,200 minutes | Removes garbage values |
| 7 | Drop duplicates on tail, date, departure time, origin, destination | One row per leg |

Print `len(df)` before and after each rule for each year, and keep that waterfall in your notes. A rule that removes an unexpected share (for example more than 3% for rule 6) means something is wrong with that year's file.

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

def clean_legs(bts, excluded_carriers):
    """bts: output of load_bts_year (has carrier, tail_norm, faa_valid, Cancelled, ...)."""
    df = bts[~bts["carrier"].isin(excluded_carriers)]
    df = df[df["faa_valid"] & (df["tail_norm"].str.len() >= 5)]
    df = df[df["Cancelled"] == 0]                                  # only flights that departed
    df = df.dropna(subset=["FlightDate", "CRSDepTime", "CRSElapsedTime"])
    df = df[df["Origin"].str.fullmatch(r"[A-Z]{3}") & df["Dest"].str.fullmatch(r"[A-Z]{3}")]
    df = df[df["Origin"] != df["Dest"]]
    df = df[df["CRSElapsedTime"].between(15, 1200)]               # minutes; drops garbage
    df = df.drop_duplicates(["tail_norm", "FlightDate", "CRSDepTime", "Origin", "Dest"])
    return df.reset_index(drop=True)

def add_day_context(df):
    """Adds leg_id, leg_index_in_day and sched_turn_min. Uses only EARLIER legs of the same tail-day."""
    df = df.sort_values(["tail_norm", "FlightDate", "CRSDepTime"]).reset_index(drop=True)
    g = df.groupby(["tail_norm", "FlightDate"])
    df["leg_index_in_day"] = g.cumcount() + 1
    prev_dest, prev_arr = g["Dest"].shift(1), g["CRSArrTime"].shift(1)
    dep_min = (df["CRSDepTime"] // 100) * 60 + df["CRSDepTime"] % 100
    arr_min = (prev_arr // 100) * 60 + prev_arr % 100
    turn = dep_min - arr_min                                       # same airport => same local clock
    df["sched_turn_min"] = turn.where(prev_dest.eq(df["Origin"]) & (turn >= 0) & (turn <= 600))
    df["leg_id"] = (df["FlightDate"].dt.strftime("%Y%m%d") + "_" + df["tail_norm"] + "_"
                    + df["CRSDepTime"].astype(int).astype(str).str.zfill(4))
    return df

def add_utc_times(df, tz_by_airport):
    """dep_utc / arr_utc from LOCAL scheduled departure + elapsed minutes. Rows with unknown airport tz get NaT."""
    hh = df["CRSDepTime"].astype(int)
    local = df["FlightDate"] + pd.to_timedelta((hh // 100) * 60 + hh % 100, unit="m")   # 2400 rolls to next day
    tzname = df["Origin"].map(tz_by_airport)
    parts = [local.loc[idx].dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
             for tz, idx in df.groupby(tzname).groups.items()]
    dep = pd.concat(parts).reindex(df.index) if parts else pd.Series(pd.NaT, index=df.index)
    out = df.copy()
    out["dep_utc"] = dep
    out["arr_utc"] = dep + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
    return out
```

### Step 3: assign NTSB events to legs

Preparation of the events (use the existing `load_ntsb`):

1. Keep events of that year with an FAA-pattern tail whose carrier is not in the excluded set.
2. Build `ev_dt_utc` with `event_datetime_utc`. The time convention is uncertain: `ev_date` may be the local date while `ev_time` is UTC, so a day shift of -1, 0 or +1 may be needed. Run with `shift_days=0` first, then read the calibration printout below, and rerun with the best shift.
3. Run `identify_event_legs` on the legs that have UTC times.

How `identify_event_legs` decides:

| Order | Situation | Result | Tier |
|---|---|---|---|
| 1 | Exactly one leg of that tail that day has the NTSB origin and destination | `route` | A |
| 2 | Several legs have that route and exactly one contains the event time (60 minutes of margin each side) | `route_time` | A |
| 3 | Only one leg that day, and it does not contradict the airports that NTSB lists | `only_leg` | B |
| 4 | Several legs, and exactly one contains the event time | `time` | B |
| 5 | No leg contains the time, but one midpoint is within 3 hours | `midpoint` | C |
| 6 | Only one leg, but it contradicts the NTSB airports | `only_leg_route_conflict` | C |
| 7 | No same-day candidate, but one exists on the adjacent day | prefix `pm1day_` | C |
| 8 | Anything else | `ambiguous` or `no_tail_date_match` | dropped |

Ambiguous events are **dropped, never guessed.** Report the count per method and year.

**Calibration of the time convention.** After a first run, take the tier A events matched by `route` (no time used) and run `calibrate_time_shift` on them. It returns how many of those events fall inside their leg's window for a shift of -1, 0 and +1 days. Use the shift with the highest count, and expect the other two to be low. If no shift reaches most events, `ev_time` is not UTC and the time-based tiers (B and C by time) should not be trusted.

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

def event_datetime_utc(ev, shift_days=0):
    """NTSB event date + ev_time (HHMM, UTC) as a timezone-aware datetime. shift_days comes from calibrate_time_shift."""
    hh = pd.to_numeric(ev["ev_time"], errors="coerce")
    mins = (hh // 100) * 60 + (hh % 100)
    dt = pd.to_datetime(ev["ev_date"]).dt.normalize() + pd.to_timedelta(mins, unit="m") + pd.Timedelta(days=shift_days)
    return dt.dt.tz_localize("UTC")

def calibrate_time_shift(ev_date, ev_hhmm, leg_dep_utc, leg_arr_utc, win_min=60):
    """Which day shift (-1, 0, +1) puts date+HHMM(UTC) inside the route-matched leg's window?"""
    hh = pd.to_numeric(ev_hhmm, errors="coerce")
    mins = (hh // 100) * 60 + (hh % 100)
    win = pd.Timedelta(minutes=win_min)
    counts = {}
    for s in (-1, 0, 1):
        t = (pd.to_datetime(ev_date).dt.normalize() + pd.to_timedelta(mins, unit="m")
             + pd.Timedelta(days=s)).dt.tz_localize("UTC")
        counts[s] = int(((t >= leg_dep_utc - win) & (t <= leg_arr_utc + win)).sum())
    return counts

def identify_event_legs(events, legs, win_min=60):
    """events: ev_id, tail_norm, ev_date, ev_dt_utc (may be NaT), dprt_norm, dest_norm
       legs:   leg_id, tail_norm, FlightDate, Origin, Dest, dep_utc, arr_utc"""
    win = pd.Timedelta(minutes=win_min)
    by_tail = {k: g for k, g in legs.groupby("tail_norm")}
    rows = []
    for _, ev in events.iterrows():
        rec = dict(ev_id=ev.ev_id, leg_id=None, method="no_tail_date_match", tier="drop", n_candidates=0)
        g = by_tail.get(ev.tail_norm)
        if g is None:
            rows.append(rec); continue
        d0 = pd.Timestamp(ev.ev_date).normalize()
        cand, shifted = g[g.FlightDate == d0], ""
        if cand.empty:
            cand, shifted = g[(g.FlightDate - d0).abs() == pd.Timedelta(days=1)], "pm1day_"
        if cand.empty:
            rows.append(rec); continue
        rec["n_candidates"] = len(cand)
        rec["method"] = "ambiguous"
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
        rows.append(rec)
    return pd.DataFrame(rows)
```

### Step 4: build positives and negatives

- Positives: the legs assigned in Step 3, with their `tier`, `method`, `ev_id` and `ev_highest_injury`.
- Negatives: `sample_negative_legs` draws 50 per positive from the year's clean legs, carrier-stratified in proportion to the positives, and excludes every leg on a positive aircraft-day.
- Compute `origin_dep_count` on the full clean year **before** sampling.

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

def sample_negative_legs(pool, pos, neg_per_pos=50, seed=42):
    """pool: all clean legs (unique index). pos: positive legs. Same-year, carrier-stratified; positive aircraft-days excluded."""
    pos_days = set(zip(pos["tail_norm"], pos["FlightDate"]))
    keep = [(t, d) not in pos_days for t, d in zip(pool["tail_norm"], pool["FlightDate"])]
    pool = pool[keep]
    frames = []
    for yr, p in pos.groupby(pos["FlightDate"].dt.year):
        py = pool[pool["FlightDate"].dt.year == yr]
        taken = []
        for car, n in (p["carrier"].value_counts() * neg_per_pos).items():
            cp = py[py["carrier"] == car]
            if len(cp):
                taken.append(cp.sample(min(int(n), len(cp)), random_state=seed))
        got = pd.concat(taken) if taken else py.iloc[:0]
        short = len(p) * neg_per_pos - len(got)
        if short > 0:
            rest = py.drop(got.index)
            got = pd.concat([got, rest.sample(min(short, len(rest)), random_state=seed + 1)])
        frames.append(got)
    return pd.concat(frames)

def leg_weather_requests(legs):
    """Two columns (FlightDate, airports_visited) so download_weather.py can be reused for leg-level weather."""
    a = pd.DataFrame({"FlightDate": legs["FlightDate"], "airports_visited": legs["Origin"] + "," + legs["Dest"]})
    b = a.assign(FlightDate=a["FlightDate"] + pd.Timedelta(days=1))
    return pd.concat([a, b]).drop_duplicates().reset_index(drop=True)
```

### Step 5: weather download (separate folder)

1. Save `leg_weather_requests(legs_sample)` as `leg_level\leg_weather_requests.csv`.
2. Run the existing script with a different output folder, **not the old one**: the script skips airport-year files that already exist, so reusing `weather\iem` would silently skip the new dates.

```powershell
python download_weather.py --ac-csv leg_level\leg_weather_requests.csv --out weather\iem_legs --dry-run
python download_weather.py --ac-csv leg_level\leg_weather_requests.csv --out weather\iem_legs
```

The script keeps 36 hours from 00:00 UTC of each requested date. Requesting both the leg date and the next day makes the windows contiguous, which covers long overnight flights.

### Step 6: attach weather (three point-in-time joins)

Clean and flag the downloaded files with `clean_iem` and `add_flags` (Guide A, code A1), concatenate them into one frame `wx`, then:

```python
WCOLS = ["vsby", "wind_eff", "gustiness", "ceiling_ft", "tmpf", "dew_spread",
         "ts", "fz", "snow", "rain", "flight_cat", "icing_proxy"]
w1 = attach_weather(legs, wx, "Origin", "dep_utc", "backward", "wo_dep", WCOLS)
w2 = attach_weather(legs, wx, "Dest",   "dep_utc", "backward", "wd_dep", WCOLS)
w3 = attach_weather(legs, wx, "Dest",   "arr_utc", "nearest",  "wd_arr", WCOLS)
final = legs.merge(w1, on="leg_id", how="left").merge(w2, on="leg_id", how="left").merge(w3, on="leg_id", how="left")
```

Rules: a backward join never uses an observation from after the leg time (the function asserts this); a missing observation within 90 minutes stays missing (no filling here). If `merge_asof` complains about mismatched time types, cast both time columns to `datetime64[ns, UTC]`.

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

def attach_weather(legs, wx, key_col, time_col, direction, prefix, cols, tol="90min"):
    """Point-in-time join of the nearest observation per airport.
       direction='backward' = latest observation at or before time_col."""
    left = legs[["leg_id", key_col, time_col]].dropna(subset=[time_col]).sort_values(time_col)
    right = wx[["station", "valid"] + cols].sort_values("valid")
    m = pd.merge_asof(left, right, left_on=time_col, right_on="valid", left_by=key_col,
                      right_by="station", direction=direction, tolerance=pd.Timedelta(tol))
    m[f"{prefix}_obs_age_min"] = (m[time_col] - m["valid"]).dt.total_seconds() / 60
    if direction == "backward":
        assert (m[f"{prefix}_obs_age_min"].dropna() >= -1e-9).all(), "future observation leaked"
    m = m.drop(columns=["valid", "station", key_col, time_col])
    return m.rename(columns={c: f"{prefix}_{c}" for c in cols})

def qc_leg_dataset(df):
    """Returns a list of problems; an empty list means every check passed."""
    problems = []
    if df["leg_id"].duplicated().any():
        problems.append("duplicate leg_id")
    if (df["dep_utc"] >= df["arr_utc"]).any():
        problems.append("dep_utc >= arr_utc")
    pos, neg = df[df["label"] == 1], df[df["label"] == 0]
    if pos["ev_id"].duplicated().any():
        problems.append("one event attached to more than one leg")
    if neg["ev_id"].fillna("").ne("").any():
        problems.append("negative row carries an ev_id")
    pos_days = set(zip(pos["tail_norm"], pos["FlightDate"]))
    if any((t, d) in pos_days for t, d in zip(neg["tail_norm"], neg["FlightDate"])):
        problems.append("negative leg on a positive aircraft-day")
    for c in [c for c in df.columns if c.endswith("_obs_age_min")]:
        if c.startswith(("wo_dep", "wd_dep")) and (df[c].dropna() < -1e-9).any():
            problems.append(f"{c}: observation from the future")
    return problems
```

### Step 7: quality checks before modeling

Run `qc_leg_dataset(final)`; an empty list means all checks passed. It tests: unique leg IDs; departure before arrival; each event attached to one leg; no event ID on negatives; no negative on a positive aircraft-day; no observation from the future in the forecast-feasible blocks. Also print and keep:

- positives and negatives per year and tier;
- the share of rows with missing weather by label, for each block (if they differ, results are biased: restrict to rows with weather and report counts);
- the matching waterfall: events in NTSB, events with a tail-date match, events assigned, per year;
- the distribution of `leg_index_in_day` by label.

### Step 8: modeling

- **Feature budget:** at most about 10 features for fewer than 100 positives; regularized logistic regression first, then shallow gradient boosting.
- **Sets:** schedule only; schedule plus `wo_dep_` and `wd_arr_` weather (conditions); schedule plus `wo_dep_` and `wd_dep_` (forecast-feasible).
- **Split:** leave-one-year-out; also train on early years and test on 2016 and 2019.
- **Report:** ROC-AUC and PR-AUC with bootstrap intervals, and the paired difference between weather and schedule-only models (`paired_auc_diff` from Guide A).
- **Sensitivity:** tier A only; tiers A and B; all tiers; positives with injury only (FATL, SERS, MINR); rows with weather in all blocks only.
- **Imputation policy:** only for genuinely missing weather values (median and a missing-value flag, fit inside the training folds). Never impute events or legs.
- **Calibration:** the sample has 50 safe legs per event, so scores rank flights and are not real probabilities.

---

## 5. Scaling to more years

1. Run the five existing years first and read the quality checks.
2. Add years in this order: those with cleaner tails (my guess is 2003 to 2019), then the 1995 to 2002 years, whose tail quality and match rates were worse in the pilot (14.6% route match in 2000 against 42.9% in 2019).
3. Per year, run Steps 2 to 4, append to the sample, then download only the new airport-years in Step 5.
4. Expect roughly 200 to 300 positives across 1995 to 2019 (an estimate, not tested). Check the per-year counts before continuing to older years.
5. Process one year at a time and release memory between years; each BTS year has 5 to 7 million rows.
6. BTS zips run about 25 to 30 MB per month (per the earlier pipeline report), so budget the download time.

## 6. Pitfalls

- **Swapped aircraft:** an airline may substitute a plane after an incident, so the schedule under the event tail can be incomplete. The design uses only earlier legs, so this does not enter the features, but it can cause missed matches.
- **Diverted legs:** `Dest` is the planned destination; `arr_utc` is scheduled, not actual.
- **Ground events:** an event on the ground just before departure or after arrival may sit outside the leg window; the 60-minute margin and tier C cover some of it.
- **Same route flown twice:** needs the event time, which is why a wrong time convention hurts.
- **Daylight saving:** ambiguous local times become missing and are dropped; count them.
- **Midnight:** a scheduled time of 2400 rolls to 00:00 the next day (handled in `add_utc_times`).
- **Alaska, Hawaii, territories:** timezones and weather stations need the extra lookups; check coverage by state.
- **Non-reporting carriers:** their events cannot match and stay out; this is a population limit, not a bug.
- **Hubs:** negatives are sampled from legs, so busy airports are over-represented, as in reality.
- **Reporting changes over time:** keep the severity column and check results on injury events only.

## 7. Execution checklist

1. Confirm `ev_time` and `ev_tmzn` exist in the filtered NTSB CSV (section 2.2).
2. Build and validate the airport timezone table (Step 1).
3. Run Steps 2 to 4 for the five years with `shift_days=0`; read the calibration printout; rerun with the best shift.
4. Review `ntsb_leg_matches.csv`: counts by method and tier.
5. Download weather into `weather\iem_legs` (Step 5).
6. Attach weather and run the quality checks (Steps 6 and 7).
7. Fit the models (Step 8) and compare weather against schedule-only with the paired difference.
8. Only then add more years.
