# Implementation Plan B1: Leg-Level Dataset Rebuilder (`rebuild_leg_level.py`)

**Parent Design:** [implementation_B_leg_level_design.md](file:///C:/Users/ItsAz/OneDrive/Desktop/Universidad/Semestre-9/Analitica_De_Datos/SkyRank/plans/implementation_B_leg_level_design.md)  
**Target Script:** `rebuild_leg_level.py` (in repository root, alongside `rebuild_aircraft_day.py`)  
**Written:** 2026-12-03

---

## 1. Scope & Key Decisions Locked In

This plan implements **Steps 1–4 of Guide B** across all available BTS years (`1995–2026`, `381` monthly zips) to produce the pre-weather leg-level sample (`leg_sample_nowx.csv.gz`), NTSB leg-matching audit (`ntsb_leg_matches.csv`), and weather download request manifest (`leg_weather_requests.csv`).

### Decisions Confirmed From Pre-Checks
1. **Multi-aircraft NTSB events (`(ev_id, tail_norm)` policy):**
   - Keep **both aircraft separately** whenever an NTSB `ev_id` involves two scheduled U.S. Part 121 aircraft.
   - Composite positive event key = `(ev_id, tail_norm)`.
   - Verification on `ntsb_part121_schd_us_1995_latest.csv` (`1,730` rows, `1,647` unique `ev_id`): all `1,727` unique `(ev_id, tail_norm)` pairs are distinct for valid FAA tails (the only `3` duplicates are `UNK`/blank tails, which `is_faa_tail` already drops).
   - **Never** merge matches back onto `events` solely by `ev_id` (always merge on `["ev_id", "tail_norm"]`), avoiding many-to-many inflation.
2. **Unique `leg_id` format:**
   - Format: `YYYYMMDD_tail_HHMM_ORG_DST` (e.g., `20190315_N12345_0830_ATL_ORD`).
   - Including `ORG_DST` guarantees uniqueness even if a malformed BTS file contains two flights for the same tail at the same minute on different routes.
   - If two positive `(ev_id, tail_norm)` rows ever map to the same `leg_id` (e.g., two incidents on one leg), keep the higher-confidence tier / first event or log explicitly; check uniqueness of `leg_id` in `leg_sample_nowx.csv.gz`.
3. **Calibrated NTSB UTC time shift:**
   - Already calibrated on `307` route-matched Tier-A events: `{-1: 0, 0: 276, 1: 3}`.
   - Default `shift_days = 0`, while still running and printing `calibrate_time_shift` on Tier-A `route` matches as a runtime verification check (and allowing `--shift-days` override).
4. **Year-boundary `pm1day_` handling (`Dec 31` / `Jan 1`):**
   - `9` NTSB events fall on Dec 31 or Jan 1. Retain a tiny boundary buffer (`Dec 31` legs from year `Y-1` and `Jan 1` legs from year `Y+1` for NTSB-event tails, or run event matching across concatenated event-tail legs) so `pm1day_` works seamlessly across year boundaries.
5. **Expanded airport timezone map (`ICAO_TO_IATA` + `EXTRA_TZ`):**
   - Audit showed `25` airports in `aircraft_day` were missing from the basic `K`-strip + 19-code `ICAO_TO_IATA` lookup (mostly Alaska `PA*`, Hawaii `PHTO`, territories `TJPS`/`TIST`/`TISX`/`PGUM`/`PGSN`/`NSTU`, and mismatched FAA/ICAO codes `BKG`, `CLD`, `FCA`, `HHH`, `SCE`, `XWA`).
   - Expand `ICAO_TO_IATA` with `PA*`/`PH*`/`TJ*`/`TI*`/`PG*` mappings and add an `EXTRA_TZ` IANA fallback dictionary after `isd-history.csv` lookup so missing-timezone drops fall well below `0.1%`.
6. **Memory-bounded year-by-year execution:**
   - Process one BTS year at a time (`~5–7M` rows/year), freeing full-year DataFrames with `del` + `gc.collect()` after computing `origin_dep_count`, matching positives, and sampling negatives.

---

## 2. Inputs & Relative Paths

All paths resolve relative to `BASE = Path(__file__).resolve().parent`:
- **BTS zips:** `BASE / "safe_flights" / "bts_ontime" / "<YYYY>" / "*.zip"` (via `discover_bts_years` and `load_bts_year` imported from `rebuild_aircraft_day.py`).
- **NTSB CSV:** `find_default_ntsb_csv()` → `BASE / "crash_incident" / "ntsb" / "ntsb_part121_schd_us_1995_latest.csv"` (must include `ev_time`, `ev_tmzn`).
- **NOAA ISD catalog:** `BASE / "weather" / "noaa_isd" / "isd-history.csv"`.
- **Output folder:** `BASE / "leg_level"` (overridable via `--out-dir`).

---

## 3. Output Artifacts & Schemas

### 3.1 `leg_level/ntsb_leg_matches.csv`
One row per eligible `(ev_id, tail_norm)` NTSB event inside BTS date spans:
- `ev_id`, `ev_year`, `tail_norm`, `ev_date`, `ev_dt_utc`, `dprt_norm`, `dest_norm`, `oper_name`, `bts_carrier`, `ev_highest_injury`
- `n_candidates`, `leg_id`, `method`, `tier` (`A`, `B`, `C`, `drop`)

### 3.2 `leg_level/leg_sample_nowx_<YYYY>.csv.gz` & `leg_level/leg_sample_nowx.csv.gz`
One row per sampled leg (`50` carrier-stratified negatives per assigned positive within each year, excluding all legs on any positive `(tail_norm, FlightDate)` aircraft-day):
- **Identifiers & Labels:**
  - `leg_id` (`YYYYMMDD_tail_HHMM_ORG_DST`)
  - `tail_norm`, `FlightDate`, `year`, `carrier`, `Origin`, `Dest`
  - `dep_utc`, `arr_utc` (ISO/UTC timestamps)
  - `label` (`1` or `0`)
  - `tier` (`A`, `B`, `C` for positives; `""` for negatives)
  - `match_method` (for positives; `""` for negatives)
  - `ev_id`, `ev_highest_injury` (positives only; `""` for negatives)
- **Pre-Departure Features (strictly known before departure):**
  - `dep_hour_local` (`int`, `CRSDepTime // 100`, `0..24`)
  - `crs_elapsed_min` (`float`, scheduled duration in minutes)
  - `distance_mi` (`float`, leg distance in miles)
  - `month` (`int`, `1..12`)
  - `day_of_week` (`int`, `1..7`, `1 = Monday`)
  - `leg_index_in_day` (`int`, `1`-based order among clean departed legs on `(tail_norm, FlightDate)`)
  - `sched_turn_min` (`float`, scheduled ground turn since previous clean leg's `CRSArrTime` when `prev_dest == Origin` and `0 <= turn <= 600`; else `NaN`)
  - `origin_dep_count` (`int`, total clean departed legs at `Origin` in that `year`, computed on the full clean year **before** negative sampling)

### 3.3 `leg_level/leg_weather_requests.csv`
Two columns (`FlightDate`, `airports_visited`) containing `(FlightDate, "<Origin>,<Dest>")` and `(FlightDate + 1 day, "<Origin>,<Dest>")` deduplicated across all rows in `leg_sample_nowx.csv.gz` so `download_weather.py` can be reused directly.

### 3.4 `leg_level/leg_clean_waterfall.csv`
Per-year row counts through every `clean_legs` rule + missing-timezone drop count, so data drops (e.g., `2001` carrier exclusions, `2026` Jan–Sep span, DST ambiguous drops) are audited.

---

## 4. Pipeline Architecture (Two-Pass or Single-Pass with Boundary Buffer)

Because `pm1day_` matching only inspects candidate legs for NTSB-event tails (and `Dec 31`/`Jan 1` across year boundaries), a **clean two-stage per-year design** keeps peak RAM low while remaining exact:

### Stage A: Timezone Dictionary (`build_airport_tz`)
1. Read `isd-history.csv`, filter non-zero `(LAT, LON)`, map `Kxxx` → `xxx` and extended `ICAO_TO_IATA` → `iata`.
2. Compute IANA timezone via `TimezoneFinder().timezone_at(lat=LAT, lng=LON)`.
3. Overlay `EXTRA_TZ` for any missing non-contiguous/mismatched airports (`BKG`, `CLD`, `FCA`, `HHH`, `SCE`, `XWA`, `GUM`, `SPN`, `PPG`, `PSE`, `STT`, `STX`, etc.).
4. Assert expected test airports (`ATL`, `LAX`, `DEN`, `PHX`, `ANC`, `HNL`, `SJU`, `GUM`) match expected IANA zones.

### Stage B: Year-by-Year Cleaning, Context, Matching & Sampling
For each year `yr` in `years`:
1. Load raw BTS via `load_bts_year(yr, BTS_DIR)`; record `[bts_min, bts_max]`.
2. Compute `excl_set = set(get_excluded_carriers(bts, yr).keys())`.
3. Run `clean_legs(bts, excl_set)` logging row counts after each of the 7 rules:
   - Drop excluded carriers
   - Keep `faa_valid & (tail_norm.str.len() >= 5)`
   - Keep `Cancelled == 0`
   - Drop missing `FlightDate`, `CRSDepTime`, `CRSElapsedTime`, plus missing-time sentinels `(CRSDepTime == 0) & (CRSArrTime == 0)` and out-of-range `HHMM` (`CRSDepTime < 0`, `> 2400`, or `CRSDepTime % 100 >= 60`) — audit showed `1995–2000` BTS files use `0/0` as a missing-time sentinel (e.g., `114,567` rows in `1995`, mostly `AA`) which would otherwise corrupt `dep_utc` and `sched_turn_min`
   - Keep `[A-Z]{3}` `Origin` & `Dest` with `Origin != Dest`
   - Keep `CRSElapsedTime` in `[15, 1200]`
   - Deduplicate on `["tail_norm", "FlightDate", "CRSDepTime", "Origin", "Dest"]`
   - *(Also resolve same-minute collisions on `["tail_norm", "FlightDate", "CRSDepTime"]` if any exist, logging count.)*
4. Compute `origin_dep_count = df.groupby("Origin")["Origin"].transform("count")` on the full clean year before sampling.
5. Run `add_day_context(df)` (sort by `["tail_norm", "FlightDate", "CRSDepTime"]`, compute `leg_index_in_day`, `sched_turn_min`, `dep_hour_local`, `month`, `day_of_week`, and `leg_id`).
6. Run `add_utc_times(df, tz_map)` and log/drop rows with missing `dep_utc` (`NaT` from unknown tz or DST ambiguous hour).
7. **Defer cross-year boundary matching vs per-year matching cleanly:**
   - Extract `ev_tail_legs` (all clean legs whose `tail_norm` is in that year's eligible NTSB tails—or all NTSB tails across all years! Since there are only `~1,000` distinct NTSB tails across 32 years, keeping `ev_tail_legs` in a small list across years uses negligible RAM and allows exact `pm1day_` matching across `Dec 31` / `Jan 1`!).
   - Simultaneously save or cache a per-year **non-event-tail negative candidate pool** or hold only a pre-sampled carrier-stratified reserve per `(year, carrier)`?
   - **Even cleaner & simpler:**
     - **Pass 1 (fast, low RAM):** Iterate years `yr` in `years`: load & clean `yr`, compute `origin_dep_count`, `add_day_context`, `add_utc_times`, collect `ev_tail_legs_yr` (legs matching ANY NTSB `tail_norm`, ~`35K` rows/yr total across 32 yrs ≈ ~`1.1M` rows total, <150 MB!), and save a lightweight temporary clean-pool feather/parquet/csv.gz? NO — writing/reading 150M rows twice wastes I/O!
     - **Wait — we already know `pos_days` per year if we match `ev_tail_legs` FIRST or sample per-year!** Look:
       - If we pre-extract `ntsb_all` tails (`~1,000` unique tails), then for each year `yr`:
         - Match `ntsb_yr` against `(prev_yr_dec31_ev_legs + current_yr_ev_legs + next_yr_jan1_ev_legs)`? Actually, **99.5% of matches are same-year**; only `9` events are on `Dec 31` / `Jan 1`.
         - To handle `Dec 31` / `Jan 1` with **zero extra disk I/O** and **only 1 pass**:
           - For `yr`, keep `pos_cand_yr = assign positives using current year` — OR run a fast lightweight Pass 1 (just like `check_leg_yield.py` did in ~12 min, reading only 8 columns!) to generate `ntsb_leg_matches.csv` across all 32 years simultaneously (including `Dec 31`/`Jan 1` boundaries!).
           - Wait: once `ntsb_leg_matches.csv` (with `leg_id`, `ev_id`, `ev_year`, `tail_norm`, `FlightDate`, `tier`, `method`) is built, Pass 2 (or single-pass if we pass `--years` for testing!) knows EVERY exact `pos_leg_id` and `pos_days` for every year BEFORE sampling negatives, so each year only loads BTS **once** per pass, or in `--years 2019` test mode runs in ~1.5 min!
           - Even better: during a single pass over `years`, almost all `pos` for year `yr` come from `yr` (and at most 1–2 from `Dec 31`/`Jan 1` boundary). If we keep `prev_dec31_legs` and peek/defer only `Dec 31` events? Actually, a 2-stage script (`match_only` -> `sample_legs`, or keeping a single pass that builds `pos` from `ev_tail_legs` across `years` if small, wait: if `rebuild_leg_level.py` loads each year once to clean + extract `ev_tail_legs` + `sample_negative_pool`? No, you don't know `n_pos` per `(year, carrier)` until `identify_event_legs` finishes!).
           - **Best 1-pass-per-year trick (zero wasted I/O!):**
             Wait: how many `(year, carrier)` positives can there ever be? We already know from `ntsb_leg_matches_preview.csv`! Or in general, for each `(year, carrier)`, `sample_negative_legs` only needs **at most `50 * n_ntsb_events_in_year_carrier`** random rows!
             Wait — if you pre-sample up to `min(len(cp), 50 * n_ntsb_events_yr + buffer)` per `(year, carrier)` during Pass 1 (excluding ALL `(tail_norm, FlightDate)` that appear in `ntsb` within ±1 day!), you only carry `~50–100K` candidate negative rows total across all 32 years, then run global `identify_event_legs` (with exact cross-year `pm1day_`!) on all `ev_tail_legs`, and finally subsample exact `50:1` carrier-stratified negatives from the clean pre-sampled pool!
             Let's double check that!
             - Does excluding `(tail_norm, ev_date ± 1 day)` from the negative pool guarantee no negative ever sits on a positive aircraft-day? **YES**, it's even stricter (excludes ±1 day of any NTSB event for that tail)!
             - Is uniform random subsampling from a uniform random sample (`seed=42`) mathematically identical to uniform random sampling from the full pool? **YES!** (Wait: just sample a deterministic fraction or fixed large cap per `(year, carrier)`, e.g. `50 * n_ntsb_yr_total` or `3,000` per carrier-year, so it never hits the cap!).
             - Total memory across all 32 years: `< 300 MB`, **1 single pass over the 381 BTS zips (~12–15 minutes total for all 32 years, or ~90s for `--years 2019`)!**

Let's double-check that single-pass design — it is SO clean, exact, fast, and memory-safe!
Let's verify every detail of the single-pass trick:
- For year `yr`:
  1. Clean all legs of `yr`, compute `origin_dep_count`, `add_day_context`, `add_utc_times`, drop `dep_utc.isna()`.
  2. Append all legs whose `tail_norm` is in `all_ntsb_tails` to `ev_tail_legs`.
  3. Compute `ntsb_tail_dates_excl` = set of `(tail_norm, d)` for `d in {ev_date - 1d, ev_date, ev_date + 1d}` across all NTSB events.
  4. Exclude `ntsb_tail_dates_excl` from the negative pool of `yr`.
  5. For each `carrier` in `yr`, take a reproducible random sample of size `min(len(cp), max(200, 60 * n_ntsb_events_in_yr))` (`random_state=42 + yr`) — at `~25–80` NTSB events/year, `60 * 80 = 4,800` per carrier-year (at most ~`60K` rows/yr, ~`1.8M` rows? Even tighter: `60 * max(5, n_ntsb_in_yr_for_carrier_plus_unmapped)` or `50 * n_ntsb_yr_total`, where `n_ntsb_yr_total <= 91`, so `55 * 91 = 5,005` per carrier-year, or simply save `leg_pool_yr` / sample exact `50:1` after Pass 1!). Wait: if `50 * 91 = 4,550` per carrier × 15 carriers = `68K` rows/yr × 32 yrs = `2.1M` rows × 20 cols ≈ ~350 MB! Totally tiny in RAM, and we never run short on any carrier!
  6. After all years finish, run `identify_event_legs` globally across `ev_tail_legs` (with `calibrate_time_shift` verification and cross-year `pm1day_` support!), deduplicate if two `ev_id`s somehow hit the same `leg_id` (logging any collision), then run `sample_negative_legs` (`50:1` carrier-stratified per year) from the clean per-year negative reservoir!

### Stage C: Built-In Quality Checks (`qc_nowx_dataset`)
Before saving `leg_sample_nowx.csv.gz`:
- No duplicate `leg_id`
- `dep_utc < arr_utc` on all rows
- Unique `(ev_id, tail_norm)` among positives; `ev_id == ""` on all negatives
- Zero negatives on any positive `(tail_norm, FlightDate)`
- No `NaN` in `dep_utc`, `arr_utc`, `origin_dep_count`, `leg_index_in_day`
- Print distributions: positives & negatives by year and tier, matching waterfall, `leg_index_in_day` by label, and `sched_turn_min` non-null share by label.

---

## 5. Verification Plan

After writing `rebuild_leg_level.py`:
1. **Syntax & unit/smoke test on `--years 2019`:**
   - Run `python rebuild_leg_level.py --years 2019 --out-dir leg_level_test` (or test dir) so it finishes in ~1–2 minutes.
   - Verify:
     - Airport timezone validation passes and missing-tz drop share is `< 0.1%`.
     - `qc_nowx_dataset` passes with `0` problems.
     - `leg_sample_nowx.csv.gz`, `ntsb_leg_matches.csv`, `leg_weather_requests.csv`, and `leg_clean_waterfall.csv` are created with all expected columns and `50:1` negative-to-positive ratio.
     - Verify multi-aircraft `(ev_id, tail_norm)` handling and `leg_id` uniqueness.
2. **Do not launch the full 32-year rebuild inside the smoke test** unless requested after test verification (or verify 1–2 years including a `2001` or `1995` edge year like `--years 1995 2019` to prove both `DL_SelectFields` and `PREZIP` schemas work!). Testing `--years 1995 2019` verifies both schemas, timezone coverage, multi-aircraft keys, and `qc_nowx_dataset` in ~2 minutes!
