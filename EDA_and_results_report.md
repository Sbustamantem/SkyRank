# Flight-Risk Project: EDA and Results Report

Last updated: 2026-12-04

## 0. What this document is

"EDA" stands for **exploratory data analysis**: looking at the data (counts, distributions, quality problems, leaks) before and while modeling. That is one part of this document (section 6). The document also covers the data pipeline, the baseline models and the formal tests, so it is closer to a **project report** with an EDA section inside. That is why the file is called `EDA_and_results_report.md`. See [EDA/eda_overview.md](EDA/eda_overview.md) for a folder-by-folder logic companion guide.

---

## 1. Summary

- **Goal:** build and test a model that ranks scheduled US airline flights by accident or incident risk, using NTSB events as positives, BTS flights as safe examples, and airport weather as extra information.
- **Original aircraft-day stage (Sections 2–9):** one row per aircraft-day (`aircraft_day\aircraft_day_all.csv.gz`), 1995 to 2026, with 682 positives and 34,100 negatives.
  1. A feature that looked predictive (`n_legs`, ROC-AUC about 0.66) is **contaminated**: positive days are shorter and have many more cancelled and diverted legs, which are consequences of the event.
  2. Features known when the day starts (first-leg schedule) carry **no detectable signal** (ROC-AUC about 0.50).
  3. A **pre-specified confirmatory test** on the 27 non-pilot years (570 positives) found a **small but robust association with wind**: positives sit at the 54.4th percentile of wind on average (shift +0.0440, 95% CI +0.020 to +0.068, one-sided p = 0.0002).
  4. **Post-hoc seasonality checks (`S7`, `S8`):** stratifying by `year x carrier x season` (`S7`: shift +0.0400, 95% CI +0.0166 to +0.0635, `p_mc = 0.0004`) and ranking wind relative to the airport's usual seasonal wind (`S8`: shift +0.0415, 95% CI +0.0164 to +0.0666, `p_mc = 0.0008`) retained over 90% of the shift, showing the wind link is not merely a seasonal or airport artifact.
- **Leg-level point-in-time stage (Plan B, Section 10):** rebuilt at the flight-leg level (`leg_level\leg_level_all.csv.gz`, copied to `dataset_main.csv` at the repository root) with **33,558 legs** (658 positives across 629 unique NTSB `ev_id`s and 32,900 negatives at 50:1) from 166,958,921 clean BTS legs (1995–2026) and point-in-time IEM METAR weather attached within a 90-minute window.
  1. **Point-in-time schedule (`S_core`, 6 cols)** achieves 32-year leave-one-year-out (LOYO) ROC-AUC **0.5710** (95% CI 0.5491–0.5931) with logistic regression (`0.6431` on route-verified Tier A events), driven primarily by longer stage length (`log_distance_mi`), departure time-of-day (`dep_hour_sin` / `dep_hour_cos`), and seasonality.
  2. **Adding origin & destination weather (`SW_dep`, `SW_arr`) significantly improves ranking over `S_core`:** `SW_arr` reaches LOYO ROC-AUC **0.5896** (95% CI 0.5684–0.6113, `delta_ROC_AUC = +0.0186`, 95% CI `+0.0045` to `+0.0338`; GBM `+0.0174`, 95% CI `+0.0027` to `+0.0320`), and reaches **0.6661** (`delta = +0.0230`, 95% CI `+0.0073` to `+0.0410`) on Tier A events. Within-year permutation tests give `p = 0.0050` for both `SW_dep` and `SW_arr`, and `p = 0.0100` for `W_wind_only` alone.
  3. **Known bias flagged in `leg_index_in_day`:** adding `leg_index_in_day` (`S_full` 0.6274 GBM; `SW_dep_legidx` 0.6309 GBM) boosts all-row AUC because fallback matching in Tiers B/C (`only_leg`) selects `leg_index_in_day == 1` (`46.8%` Tier B, `48.5%` Tier C vs `24.0%` negatives), and `SW_dep_legidx - S_full` adds no significant gain (`+0.0016` logistic / `+0.0034` GBM, CIs cross zero).
- **What is not claimed:** causation, calibrated risk probabilities (data is 50:1 case-control), or high-precision per-flight forecasting (`SW_arr` PR-AUC is `0.0283` vs `0.0196` baseline prevalence). Note also that Tier A (`only route matches`) carries survivorship/matching sensitivity on `log_distance_mi`.

---

## 2. Question, definitions and design decisions

| Term | Meaning here |
|---|---|
| Accident or incident | Any NTSB event for a scheduled US Part 121 air carrier, of any injury level (none, minor, serious, fatal). Fatal-only was dropped because only 59 of 2,112 events (1987 to October 2026) were fatal |
| Aircraft-day | One tail number on one local date, with the legs it flew that day summed up |
| Positive / negative | Aircraft-day matched to an NTSB event / not matched |
| Pilot years | 2000, 2005, 2010, 2016, 2019. Used for exploration. Excluded from the confirmatory test |
| Leakage | A feature that contains information not available when a real prediction would be made, usually because it is a consequence of the outcome |

| Decision | Choice | Why |
|---|---|---|
| Label | Accident or incident | Too few fatal events |
| Unit | Aircraft-day | Matching individual legs gave too few positives |
| Population | US scheduled airlines that report to BTS | Crash and safe-flight sources must describe the same kind of flight |
| Features | Scheduled BTS values only | Actual times, delays, cancellations and diversions can be caused by the event |
| Exclusions | Carrier-years with unusable tail codes, removed from both classes | Otherwise the model learns "the tail join failed" |
| Negatives | About 50 per positive, same year, stratified by carrier | Keeps year and carrier mix identical between classes |
| Validation | Leave-one-year-out | Random splits leak information across time |

The original Kaggle crash dataset (about 6,000 rows) was **not** used: it contains only crashes, mixes operation types and eras, has free-text locations, and has no matching safe flights.

---

## 3. Data sources

| Source | What it contains | Rows | Used for |
|---|---|---|---|
| NTSB aviation database (`avall`, `Pre2008`, `PRE1982` Access files) | One row per event, plus aircraft rows | 2,112 events (Part 121 scheduled US, 1987 to October 2026), 2,211 aircraft rows | Positives |
| Filtered NTSB CSV | Part 121 scheduled US events | 1,451 (1995 to 2019); 1,730 (1995 to latest) | Positives |
| BTS On-Time Performance monthly zips | One row per scheduled airline flight leg | About 5.6 to 7.4 million per year (pilot years: 5,683,047; 7,140,596; 6,450,117; 5,617,658; 7,422,037). 381 monthly zips for 1995 to 2026 (2026 has January to September) | Safe flights, schedule features |
| IEM (Iowa Environmental Mesonet) hourly airport weather | Routine and special weather reports | Pilot: 1,039 airport-year requests (326 airports). Extended: 6,255 airport-year requests (378 airports, 130,986 airport-date pairs) | Weather features |
| NOAA `isd-history.csv`, GHCNh station list | Station catalogs | n/a | Downloaded; reserved for airport time zones in the leg-level design |
| World Bank `IS.AIR.DPRT`, Our World in Data accident rates | Departures and fatal accident rates | Small | Sanity checks only |
| OpenSky (Zenodo 7923702) | Global flight lists 2019 to 2022 | Metadata only downloaded | Not used |
| Kaggle crash dataset, ASN, FAA registry, ERA5 | n/a | Not downloaded | Not used |

---

## 4. How the dataset was built

Script: `EDA\aircraft_day\scripts\rebuild_aircraft_day.py`. For each year:

1. **Load BTS** (12 monthly files) keeping only scheduled columns plus `Cancelled` and `Diverted` (diagnostics).
2. **Exclude carrier-years** with unusable tail codes: AA in all five pilot years, 9E in 2010, G4 in 2019, WN in 2000, plus any carrier with at least 100 rows and fewer than 50% FAA-format tails. In the extended run, 2001 lost 11 carriers this way and kept one positive.
3. **Filter tails:** keep only FAA-format tails (`N` plus 1 to 5 digits plus up to 2 letters) of at least 5 characters. This removed blank, `UNKNOW` and truncated codes (one earlier run showed fake aircraft-days with 92 and 159 legs).
4. **Aggregate** to one row per tail and date, using only scheduled values (sorted by scheduled departure).
5. **Label:** an aircraft-day is positive if an NTSB event has the same normalized tail and the same date. `route_matched` records whether the NTSB route appears as a leg that day.
6. **Sample negatives:** 50 per positive, same year, split by carrier in proportion to the positives.
7. **Save** per-year files and the combined `aircraft_day_all.csv.gz`.

Then `build_weather_features.py` adds 32 weather columns from the IEM files (section 5.2).

**Pilot dataset:** 5,763 rows (113 positives).

| Year | Negatives | Positives |
|---:|---:|---:|
| 2000 | 1,100 | 22 |
| 2005 | 1,050 | 21 |
| 2010 | 1,450 | 29 |
| 2016 | 850 | 17 |
| 2019 | 1,200 | 24 |

**Extended dataset (1995 to 2026):** 34,782 rows (682 positives, 34,100 negatives). Outside the pilot years: 29,070 rows, 570 positives, with 1 to 36 positives per year (1995: 25, 1996: 22, 1997: 27, 1998: 21, 1999: 27, 2001: 1, 2002: 8, 2003: 24, 2004: 16, 2006: 27, 2007: 27, 2008: 22, 2009: 21, 2011: 33, 2012: 13, 2013: 8, 2014: 16, 2015: 15, 2017: 24, 2018: 22, 2020: 10, 2021: 19, 2022: 22, 2023: 30, 2024: 34, 2025: 36, 2026: 20).

---

## 5. Column dictionary

### 5.1 `aircraft_day_all.csv.gz` (28 columns, one row per tail number per date)

Columns grouped by the kind of information they carry:

**Identifiers and keys (never features)**

| Column | Type | Meaning |
|---|---|---|
| `tail_norm` | text | Normalized FAA N-number |
| `FlightDate` | date | Local date of the flights |
| `year` | int | Year of `FlightDate`; used for leave-one-year-out splits |
| `ev_id` | text | NTSB event ID (blank for negatives) |

**Calendar and carrier**

| Column | Type | Meaning |
|---|---|---|
| `carrier` | text | BTS carrier code (DL, UA, WN ...). The sample is matched on it, so it carries no risk signal |
| `month` | int 1 to 12 | Month |
| `day_of_week` | int 1 to 7 | 1 is Monday |

**First leg of the day (known when the day starts: safe features)**

| Column | Type | Meaning |
|---|---|---|
| `min_crs_dep` | int, HHMM | Scheduled departure of the first leg, local time |
| `first_origin` | text | Origin airport of the first leg |
| `first_dest` | text | Destination airport of the first leg |
| `first_distance` | miles | Distance of the first leg |
| `first_crs_elapsed` | minutes | Scheduled duration of the first leg |
| `first_crs_arr` | int, HHMM | Scheduled arrival of the first leg, local time |

**Whole-day structure (possibly contaminated by the event's aftermath)**

| Column | Type | Meaning |
|---|---|---|
| `n_legs` | int | Legs flown that aircraft-day |
| `total_distance`, `mean_distance`, `max_distance` | miles | Distance sums and statistics over the legs |
| `has_longhaul` | 0/1 | 1 if `max_distance` exceeds 1,000 miles |
| `max_crs_arr` | int, HHMM | Scheduled arrival of the last leg (the name is misleading) |
| `last_dest` | text | Destination of the last leg |
| `mean_crs_elapsed` | minutes | Mean scheduled leg duration |
| `airports_visited` | text | Sorted, comma-separated airport codes |
| `n_unique_airports` | int | Number of those airports |

**Diagnostics (never features)**

| Column | Type | Meaning |
|---|---|---|
| `n_cancelled` | int | Cancelled legs on that aircraft-day (only those that kept a valid tail) |
| `n_diverted` | int | Diverted legs on that aircraft-day |
| `route_matched` | bool | True if the NTSB route appears as a leg that day. True only for positives, so using it as a feature would leak the answer |

**Target and severity**

| Column | Type | Meaning |
|---|---|---|
| `label` | 0/1 | 1 means an NTSB event matched this tail and date |
| `ev_highest_injury` | text | FATL, SERS, MINR, NONE or UNK (blank for negatives). Used only for the injury-only checks |

Times are HHMM integers (710 means 07:10) and are converted to minutes after midnight for modeling (`dep_min`, `last_arr_min`, `first_arr_min`).

### 5.2 Weather columns (32 added in `aircraft_day_weather.csv.gz`, 60 columns in total)

Each measure exists twice: with prefix `fl_` (the first leg's origin and destination, at most 2 airports; the primary scope) and `day_` (all airports in `airports_visited`; a secondary, biased scope). Window: from 00:00 UTC on `FlightDate` for 36 hours.

| Column (with prefix) | Unit | Meaning |
|---|---|---|
| `n_airports_wx` | int | Airports in the scope with at least one observation |
| `n_obs` | int | Total observations used |
| `min_vsby` | miles | Lowest visibility |
| `max_wind` | knots | Highest effective wind (the larger of sustained wind and gust) |
| `max_gustiness` | knots | Largest gust minus sustained wind (0 if no gust reported) |
| `min_ceiling` | feet | Lowest broken, overcast or vertical-visibility cloud base; 99,999 means none |
| `frac_ifr` | 0 to 1 | Share of observations in IFR or LIFR flight categories |
| `any_ts`, `any_fz`, `any_snow`, `any_rain`, `any_icing` | 0/1 | Thunderstorm, freezing, snow, rain, crude icing proxy reported in the window |
| `min_tmpf`, `max_tmpf` | degrees F | Temperature extremes |
| `min_spread` | degrees F | Smallest temperature minus dew point |
| `fl_n_airports_total`, `day_n_airports_total` | int | Airports in the scope (denominator for coverage) |

The `day_` scope is biased: worst-case statistics grow with the number of airports, and positive days are shorter. Only `fl_` columns are used in the main tests.

### 5.3 Raw IEM weather files (`weather\iem\<AIRPORT>_<YEAR>.csv.gz`, 18 columns)

`station`, `valid` (UTC time), `tmpf` and `dwpf` (degrees F), `drct` (wind direction), `sknt` (wind speed, knots), `gust` (knots; empty means none), `vsby` (visibility, miles), `skyc1` to `skyc4` (cloud cover per layer), `skyl1` to `skyl4` (cloud base, feet), `wxcodes` (present-weather codes), `p01i` (hourly precipitation, inches). Only routine and special reports (report types 3 and 4) are requested.

### 5.4 Other generated files & documentation (current repository layout)

#### Aircraft-day (`EDA\aircraft_day\csv\` and `EDA\weather\csv\`)

| File | Description / Columns |
|---|---|
| `EDA\aircraft_day\aircraft_day.md` | Folder index describing all scripts and CSVs in `EDA\aircraft_day\` |
| `EDA\aircraft_day\csv\class_counts_per_year.csv` | `year`, `bts_min_date`, `bts_max_date`, `n_positives`, `n_route_matched`, `n_negatives_sampled`, `n_negatives_available`, `n_total`, `excl_carriers`, `ntsb_events_eligible`, `ntsb_events_total` |
| `EDA\aircraft_day\csv\excluded_carrier_years.csv` | `year`, `carrier`, `reason` (`45` rows) |
| `EDA\aircraft_day\csv\carrier_mapping_audit.csv` | `year`, `ev_id`, `oper_name`, `bts_code`, `bts_name`, `in_bts_data`, `status` (`1,730` rows) |
| `EDA\aircraft_day\csv\weather_coverage_report.csv` | Share of aircraft-days with weather, by year and label (`64` rows) |
| `EDA\aircraft_day\csv\weather_missing_airports.csv` | `airport`, `aircraft_days`, `positives`, `negatives` (`12` rows) |
| `EDA\aircraft_day\csv\bucket_tables.csv` | `variable`, `bucket`, `pos`, `n`, `pos_share`, `ratio_to_overall`, `lo95`, `hi95` (`38` rows) |
| `EDA\aircraft_day\csv\weather_signal_results.csv`, `weather_signal_paired.csv`, `confirmatory_results.csv` | Results of the aircraft-day tests in sections 8 to 9 (including post-hoc `S7` and `S8`) |

#### Leg-level, Weather, Plans, and Root (`EDA\leg_level\csv\`, `EDA\weather\csv\`, `Model\plan\`, `download\`)

| File | Description / Role |
|---|---|
| `EDA\eda_overview.md` | Complementary folder-level logic & results summary across `aircraft_day`, `weather`, and `leg_level` |
| `EDA\weather\weather.md` | Folder index covering `build_weather_features.py` and the `iem/`, `iem_legs/`, and `noaa_isd/` archives |
| `EDA\leg_level\leg_level.md` | Folder index covering all 4 leg-level scripts and 10 leg-level CSV/archive files |
| `Model\plan\plans.md` | Index of pre-registered confirmatory protocols and implementation blueprints (`confirmatory_plan.md`, `implementation_A_*`, `implementation_B*`) |
| `Model\plan\implementation_B1_rebuild_leg_level.md` | Implementation plan for the leg-level rebuild (`EDA\leg_level\scripts\rebuild_leg_level.py`) |
| `Model\plan\implementation_B2_attach_weather.md` | Implementation plan for leg-level point-in-time weather attachment (`EDA\leg_level\scripts\attach_weather.py`) |
| `EDA\weather\csv\noaa_isd\isd-history.csv` | NOAA ISD station history used with `ICAO_TO_IATA` and `EXTRA_TZ` to map 2,391 airports to IANA timezones |
| `EDA\leg_level\csv\leg_sample_nowx.csv.gz` | Source leg-level dataset without weather (33,558 rows x 22 columns), preserved unmodified |
| `EDA\leg_level\csv\leg_sample_nowx_<year>.csv.gz` | Per-year intermediate shards (`1995–2026`) produced during `rebuild_leg_level.py` |
| `EDA\leg_level\csv\ntsb_leg_matches.csv` | Per-`(ev_id, tail_norm)` matching audit across 1,631 eligible NTSB rows (`route`, `time`, `only_leg`, `midpoint`, `pm1day_*`, `drop`) |
| `EDA\leg_level\csv\leg_clean_waterfall.csv` | Per-year BTS leg cleaning waterfall across 1995–2026 (`166,958,921` clean legs total) |
| `download\leg_weather_requests.csv` | Required `(FlightDate, airports_visited)` IEM METAR request manifest (`66,943` rows; gitignored) |
| `download\weather_download_log.csv` | Download status & fallback-station log written by `download\download_weather.py` (`2,789` rows; gitignored) |
| `EDA\weather\csv\iem_legs\*.csv.gz` | Downloaded leg-level IEM METAR CSVs (`4,969 / 4,989` populated after `--retry-empty`, `45.24 MB`) |
| `EDA\leg_level\csv\leg_level_all.csv.gz` | Master leg-level dataset with point-in-time weather attached (`33,558` rows x `61` columns: 22 base + 39 weather columns) |
| `dataset_main.csv` | Root-level uncompressed CSV copy of `EDA\leg_level\csv\leg_level_all.csv.gz` (`33,558` rows x `61` columns) |
| `EDA\leg_level\csv\leg_weather_coverage.csv` | Weather coverage breakdown by year and label across all three blocks (`64` rows) |
| `EDA\leg_level\csv\leg_baseline_results.csv` | Full 32-year LOYO ROC-AUC and PR-AUC with 95% bootstrap CIs across all 8 feature sets x 2 models |
| `EDA\leg_level\csv\leg_baseline_paired.csv` | Paired bootstrap ROC-AUC differences (`delta_ROC_AUC`, `lo`, `hi`) comparing weather additions against schedule baselines |
| `EDA\leg_level\csv\leg_baseline_sensitivity.csv` | Logistic LOYO ROC-AUC and paired deltas across 6 sensitivity subsets (`All`, `Tiers A+B`, `Tier A`, `Injury-only`, `Non-pilot years`, `Complete 3-block wx`) |

---

## 6. Exploratory data analysis

### 6.1 NTSB events

- 2,112 distinct Part 121 scheduled US events from 1987 to October 2026. By highest injury: none 1,145, serious 616, minor 193, unknown 99, fatal 59.
- Registration is filled in on 99.5% of events; departure airport 84.9%; destination airport 82.8%; both airports 75.4%. Registration is the most reliable key, so matching uses tail and date, not route.
- Events per year in the pilot years: 88 (2000), 63 (2005), 65 (2010), 37 (2016), 41 (2019). No-injury events fall from about 35 to 50 a year (1995 to 2011) to about 11 to 21 a year after 2011, which probably reflects reporting changes and was not confirmed.

### 6.2 Matching NTSB events to BTS flights (pilot years)

| Year | Tail and date match | Route also matches (events with both airports) |
|---:|---:|---:|
| 2000 | 23.9% | 14.6% |
| 2005 | 28.6% | 15.3% |
| 2010 | 46.2% | 34.0% |
| 2016 | 51.4% | 29.4% |
| 2019 | 58.5% | 42.9% |

Matching cannot reach 100%: regional carriers that do not report to BTS (11% to 53% of events by year) are unmatchable, some carriers report internal tail codes (AA nose-number codes, 9E in 2010, G4 in 2019, truncated WN tails in 2000), and an aircraft flies several legs a day, so a tail and date does not identify one leg. After filtering, 61 of the 113 pilot positives are route-matched.

### 6.3 Tail quality

After the tail filter, the checker found no non-FAA tails, no tails shorter than 5 characters, no duplicate aircraft-days and no label inconsistencies. Carrier shares are identical between positives and negatives (for example DL 21.2%, UA 15.9%, WN 13.3%, OO 10.6%), which is what the stratified sampling intends.

### 6.4 Structure of the day and the leakage diagnostics (pilot years)

| Measure | Negatives | Positives |
|---|---:|---:|
| Mean legs per aircraft-day | 4.63 (max 14) | 3.41 (max 10, a quarter have 1 leg) |
| Aircraft-days with any cancelled leg | 4.1% | 25.7% |
| Mean cancelled legs per day | 0.070 | 0.558 |
| Mean diverted legs per day | 0.009 | 0.071 |

Positives have **fewer** legs, not more. If risk were simple exposure, more legs would mean more chances for an event, so the direction points to an event cutting the day short. The event, or the disruption after it, also cancels and diverts that aircraft's other flights. This is why whole-day features are treated as contaminated.

### 6.5 Weather data audit

- **High-frequency reports:** the first test download returned about 10,500 rows per year for 2000, 2005 and 2010 but 80,835 and 114,301 for 2016 and 2019. IEM's default returns 5-minute high-frequency reports for recent years. More observations per window would make minimum and maximum statistics more extreme in recent years for no weather reason. The download now requests only routine and special reports (types 3 and 4), giving about 10,000 rows per year for every year.
- **Empty stations:** Alaska, Hawaii, territories and a few other airports returned nothing under their 3-letter codes. Alternative IDs fixed them (4-letter ICAO codes for Alaska and Hawaii; West Palm Beach (PBI) is listed under ID DJT). Pilot: 71 of 78 empty airport-years recovered. Extended: 417 recovered, 26 remain empty.
- **Coverage of the aircraft-days:** weather at both first-leg airports for 99.9% of positives and negatives in both datasets. The extended dataset lacks first-leg weather for 52 aircraft-days at 12 airports (one positive).

### 6.6 Month and weekday

Month shares of positives and negatives differ within sampling noise (for example the 13.3% of positives in August against 8.6% of negatives is about 15 of 113). With 113 positives these differences were not treated as seasonality.

---

## 7. Baseline model: what it did

The baseline models ask the simplest question: is there any pattern at all in the features? They were run with `baseline_model.py` on the pilot dataset.

**Models**

| Model | Settings |
|---|---|
| Logistic regression | Features standardized, missing values filled with the median, class weights balanced, regularization strength C = 0.1 |
| Gradient boosting (HistGradientBoosting) | Depth 3, learning rate 0.05, 150 iterations, at least 20 samples per leaf, L2 regularization 1.0, balanced sample weights |

**Validation:** leave-one-year-out. For each of the five years, train on the other four and predict the held-out year; then pool the five sets of predictions. A random split would let information leak across neighboring days.

**Metrics**

- **ROC-AUC:** probability that a random positive gets a higher score than a random negative. 0.5 is chance.
- **PR-AUC (average precision):** compared with the prevalence in the sample, 0.0196. A random model scores about 0.0196.
- **Intervals:** 95% bootstrap intervals from resampling the pooled predictions. Also the best and worst single-year ROC-AUC.

**The four feature sets**

| Set | Columns | What it represents |
|---|---|---|
| **A** (all scheduled) | `month`, `day_of_week`, `dep_min`, `last_arr_min`, `n_legs`, `total_distance`, `mean_distance`, `max_distance`, `has_longhaul`, `mean_crs_elapsed`, `n_unique_airports` | Everything scheduled for the day, including whole-day structure. Possibly contaminated |
| **B** (first leg only) | `month`, `day_of_week`, `dep_min`, `first_distance`, `first_crs_elapsed`, `first_arr_min` | What is known when the day starts. The safe set |
| **C** (cancellations only) | `n_cancelled` | A deliberate leak check. It should score above chance if the event's aftermath shows up in the data |
| **D** (legs only) | `n_legs` | An exposure reference. Shows how much of A's score comes from one feature |

**Results (pilot years, 113 positives)**

| Set | Logistic ROC-AUC (95% interval) | Gradient boosting ROC-AUC | PR-AUC (logistic) |
|---|---|---|---|
| A | 0.669 (0.611 to 0.723) | 0.607 (0.539 to 0.666) | 0.080 |
| B | 0.501 (0.447 to 0.554) | 0.470 (0.426 to 0.524) | 0.021 |
| C | 0.580 (0.52 to 0.64) | 0.581 (0.52 to 0.64) | 0.061 |
| D | 0.659 (0.61 to 0.71) | 0.624 (0.57 to 0.68) | 0.042 |

**What they mean**

- **B is at chance.** Features known at the start of the day carry no detectable signal.
- **A scores above chance, but almost all of it is `n_legs`** (set D is 0.659). The negative coefficients on legs, total distance, elapsed time and airports in the logistic fit (all about -0.3 on standardized features) say the same: positive days are shorter. That direction fits the aftermath explanation, not exposure.
- **C scores 0.58:** the contamination exists but is concentrated in a minority of positives (about a quarter have a cancelled leg), which is why its ROC-AUC is modest while its PR-AUC is three times the prevalence.
- Individual coefficients of correlated features (distance, legs, elapsed time) should not be read one by one.

---

## 8. Weather tests on the pilot years

### 8.1 Bucket check

Aircraft-days were split into quintiles of each weather variable (and flags compared directly), using only rows with weather at both first-leg airports (5,759 of 5,763). The share of positives per bucket was compared with the overall share (0.0196), with Wilson 95% intervals.

- **No steady rise toward bad weather** for visibility, ceiling, IFR share, temperature, thunderstorm, freezing, icing, snow or rain.
- **Two hints:** the top wind bucket (above 30 kt) had 1.32 times the overall share (0.026, interval 0.018 to 0.038) and the top gust-spread bucket (above 13 kt) had 1.52 times (0.030, interval 0.021 to 0.043). About 33 buckets were examined, so a couple of borderline results were expected by chance. They motivated the confirmatory test.

### 8.2 Models with weather (`baseline_weather.py`)

| Set | Columns | Logistic ROC-AUC (95% interval) | Gradient boosting |
|---|---|---|---|
| B | First-leg schedule (above) | 0.501 (0.447 to 0.554) | 0.470 |
| W_compact | `fl_min_vsby` (capped at 10), `fl_max_wind`, `fl_min_ceiling` (capped at 12,000 ft), `fl_any_ts`, `fl_any_fz`, `fl_any_icing` | 0.451 (0.392 to 0.502) | 0.472 |
| W_full | W_compact plus `fl_max_gustiness`, `fl_frac_ifr`, `fl_any_snow`, `fl_any_rain`, `fl_min_tmpf`, `fl_min_spread` | 0.412 (0.364 to 0.463) | 0.476 |
| BW | B plus W_compact | 0.445 (0.390 to 0.504) | 0.418 |
| A | All scheduled (contaminated) | 0.669 (0.611 to 0.723) | 0.607 |
| AW | A plus W_compact | 0.657 (0.606 to 0.714) | 0.607 |

Paired ROC-AUC differences (bootstrap): W_compact minus B -0.048 (-0.121 to 0.043); BW minus B -0.056 (-0.101 to -0.013); AW minus A -0.011 (-0.030 to 0.007). Injury-only positives (47): B 0.494, W_compact 0.492, BW 0.474. Permutation test (50 shuffles within year): p = 0.88 for W_compact and 0.94 for BW.

**Automated gate (all five automated tests failed):** weather-only ROC-AUC lower bound above 0.5; gain of BW over B; BW above 0.5 in at least 4 of 5 years; injury-only check; permutation p below 0.05.

**Reading:** no detectable signal. The negative differences are what overfitting noise looks like with 113 positives and shifting weather distributions, not evidence that weather is protective. An effect as small as the one found later (section 9) is hard to see with this sample.

---

## 9. Confirmatory wind test (pre-specified)

The plan (`confirmatory_plan.md`) was written and the data fingerprinted before the non-pilot years were analyzed.

- **Hypothesis:** aircraft-days with an NTSB event have stronger wind (`fl_max_wind`) at their first-leg airports than comparable aircraft-days without one. One-sided, alpha 0.05.
- **Data:** all years except 2000, 2005, 2010, 2016, 2019 (29,070 rows, 570 positives).
- **Method:** strata are year by carrier. Inside each stratum, every aircraft-day gets a percentile rank of wind. The statistic is the average percentile of the positives (0.5 means no association; it roughly equals the AUC of wind alone within strata). P-values come from a Monte Carlo permutation of the labels within strata (5,000 shuffles) and a normal approximation.
- **Power:** with 570 positives, the minimum detectable shift at 80% power (one-sided 5%) is about 0.030.

| Analysis | Role | Positives | Average percentile of positives | Shift (95% interval) | p (Monte Carlo) |
|---|---|---:|---:|---|---:|
| **P1: wind, all non-pilot years** | **Primary** | 570 | **0.544** | **+0.044 (+0.020 to +0.068)** | **0.0002** |
| S0: gust spread | Secondary, no claim | 570 | 0.546 | +0.046 (+0.022 to +0.069) | 0.0004 |
| S1: exclude 2020 to 2021 | Sensitivity | 541 | 0.543 | +0.043 (+0.019 to +0.068) | 0.0004 |
| S2: exclude 2022 onward | Sensitivity | 428 | 0.545 | +0.045 (+0.018 to +0.072) | 0.0004 |
| S3: injury positives only | Sensitivity | 266 | 0.556 | +0.056 (+0.022 to +0.091) | 0.0012 |
| S4: both first-leg airports observed | Sensitivity | 569 | 0.544 | +0.044 (+0.020 to +0.067) | 0.0004 |
| S5: strata also by observation-count tercile | Sensitivity | 570 | 0.535 | +0.035 (+0.011 to +0.058) | 0.0020 |
| S6: wind relative to the airport's usual wind | Sensitivity | 551 | 0.546 | +0.046 (+0.022 to +0.070) | 0.0004 |

**Decision:** the null hypothesis is rejected. Stronger wind is associated with accident and incident aircraft-days.

**Reading**

- The shift is small: the positives rank above negatives about 54% of the time. It is a real association, not a useful predictor on its own.
- It is not explained by windy airports (S6), pandemic years (S1), preliminary recent records (S2), or the number of observations (S5, which shrinks the effect slightly to +0.035).
- It is larger for injury events (S3), which fits turbulence or gust-related events.
- S0 is derived from the same wind reports, so it is not independent evidence.

**Post-hoc seasonality checks (`EDA\aircraft_day\scripts\confirm_wind.py --posthoc`, saved in `EDA\aircraft_day\csv\confirmatory_results.csv`):** wind has a strong seasonal cycle, so events clustering in windier seasons could contribute. Adding S7 (strata also by season) and S8 (wind relative to the airport's usual wind in that season) leaves over 90% of P1's `+0.0440` effect intact:

| Check | Rows | Positives | Mean pct (pos) | Effect | 95% CI | z | p_normal | p_mc |
|---|---|---|---|---|---|---|---|---|
| `S7 (post-hoc)` strata also by season (`year x carrier x season`) | 17,422 | 570 | 0.5400 | +0.0400 | +0.0166 to +0.0635 | 3.3425 | 0.0004 | 0.0004 |
| `S8 (post-hoc)` wind relative to airport seasonal norm | 25,166 | 502 | 0.5415 | +0.0415 | +0.0164 to +0.0666 | 3.2386 | 0.0006 | 0.0008 |

Both post-hoc checks remain statistically significant (`p_mc <= 0.0008`) with almost no attenuation relative to P1 (`+0.0440`), confirming that neither calendar seasonality nor airport climatology explains away the wind association.

---

## 10. Leg-Level Point-in-Time Pipeline and Results (Plan B)

To eliminate the whole-day contamination identified in Section 6 (where `n_legs`, cancellations, and diversions reflected post-event consequences rather than pre-flight risk), the pipeline was rebuilt from scratch at the **individual flight-leg level** (`Model\plan\implementation_B1_rebuild_leg_level.md` and `Model\plan\implementation_B2_attach_weather.md`).

### 10.1 Leg-level dataset rebuild (`rebuild_leg_level.py`)

Pre-flight yield checks (`check_leg_yield.py`) verified route/time matching yields, UTC conversion reliability, and multi-aircraft collision handling before executing the full 1995–2026 rebuild:

- **Timezone resolution & BTS cleaning:** 2,391 airports mapped to IANA timezones (`isd-history.csv` + `ICAO_TO_IATA` + `EXTRA_TZ`), plus an explicit `0/0` missing-time sentinel filter for 1995–2000 BTS files (`84,843` invalid rows dropped in 1995 alone). Across all 32 years (1995–2026), `leg_clean_waterfall.csv` records **166,958,921** clean BTS legs with only **8,261** (`0.0049%`) dropped for missing `dep_utc`.
- **Composite key for multi-aircraft Part 121 events:** positives are keyed on `(ev_id, tail_norm)` rather than `ev_id` alone so that both Part 121 aircraft involved in a two-aircraft incident/accident are preserved separately (`658` positive legs across `629` unique `ev_id`s).
- **Time-shift calibration & tiered matching (`EDA\leg_level\csv\ntsb_leg_matches.csv`):** calibrating `ev_time` UTC offsets on 291 Tier-A route matches yielded `{-1: 0, 0: 261, 1: 3}`, confirming `shift_days = 0`. Across **1,631** eligible `(ev_id, tail_norm)` NTSB rows:
  - **Tier A (304 positives):** high-confidence exact-day matches — `route` (`291`), `route_time` (`13`).
  - **Tier B (94 positives):** moderate-confidence exact-day matches — `time` (`65`), `only_leg` (`29`).
  - **Tier C (260 positives):** fallback/adjacent-day matches — `only_leg_route_conflict` (`86`), `pm1day_route` (`71`), `pm1day_only_leg_route_conflict` (`29`), `pm1day_time` (`28`), `midpoint` (`24`), `pm1day_midpoint` (`11`), `pm1day_only_leg` (`7`), `pm1day_route_time` (`4`).
  - **Dropped (973 rows):** `no_tail_date_match` (`758`) and `ambiguous` (`215`).
- **Base sample (`EDA\leg_level\csv\leg_sample_nowx.csv.gz`):** **33,558 rows x 22 columns** (`658` positives across Tiers A/B/C; `32,900` negatives sampled at `50:1` within `(year, carrier)`; `274` injury positives: `172` Tier A, `27` Tier B, `75` Tier C).
- **Important structural artifact (`leg_index_in_day`):** `leg_index_in_day == 1` occurs on `24.0%` of negatives vs `41.3%` of positives overall (`33.6%` Tier A, `46.8%` Tier B, `48.5%` Tier C), and `sched_turn_min` is non-null on `73.94%` of negatives vs `57.90%` of positives. This disparity is inflated in Tiers B and C because `only_leg` fallback matching disproportionately selects single-leg (`leg_index_in_day == 1`) days.

### 10.2 Point-in-time weather download and attachment (`download_weather.py` + `attach_weather.py`)

- **Download (`EDA\weather\csv\iem_legs\*.csv.gz`, manifest `download\leg_weather_requests.csv`):** required `66,943` endpoint lookups spanning `337` airports (`115,497` pairs, `4,989` station-years). After the initial download and `--retry-empty` (`408` recovered, `20` empty `no_rows`), **4,969 / 4,989** (`99.60%`) station-year files were populated (`45.24 MB`).
- **Point-in-time join (`attach_weather.py`):** without modifying `leg_sample_nowx.csv.gz`, attached **39** weather columns via `merge_asof` with a `90min` tolerance in three strictly aligned blocks:
  1. `wo_dep_*`: backward `asof` at `Origin @ dep_utc` (`obs_age_min` range `0.00–86.00`, mean `27.12`, median `26.00`).
  2. `wd_dep_*`: backward `asof` at `Dest @ dep_utc` (`obs_age_min` range `0.00–90.00`, mean `26.96`, median `26.00`) — forecast/departure-time proxy at destination.
  3. `wd_arr_*`: nearest `asof` at `Dest @ arr_utc` (`obs_age_min` range `-88.00 to +89.00`, mean `0.54`, median `1.00`) — arrival-time realized weather at destination.
- **QC and coverage (`EDA\leg_level\csv\leg_level_all.csv.gz` & `dataset_main.csv`, 33,558 x 61 cols; `EDA\leg_level\csv\leg_weather_coverage.csv`):** QC passed with `0` problems (zero future observations in `wo_dep_` or `wd_dep_`). Overall coverage by label:
  - `label = 0` (`32,900`): `wo_dep = 0.9965`, `wd_dep = 0.9966`, `wd_arr = 0.9976`, `forecast_both = 0.9933`, `all_3 = 0.9930`, `wo_dep_wind = 0.9929`.
  - `label = 1` (`658`): `wo_dep = 1.0000`, `wd_dep = 0.9954`, `wd_arr = 0.9970`, `forecast_both = 0.9954`, `all_3 = 0.9954`, `wo_dep_wind = 0.9970`.
  - By tier (`wo_dep` / `wd_dep` / `wd_arr` / `all_3`): Tier A (`304`) `1.0000 / 0.9967 / 1.0000 / 0.9967`; Tier B (`94`) `1.0000 / 0.9894 / 0.9894 / 0.9894`; Tier C (`260`) `1.0000 / 0.9962 / 0.9962 / 0.9962`. Lowest per-`(year, label)` `all_three_blocks` coverage was `0.9375` (`2014` positives: `15/16`). `wo_dep_ceiling_ft == 99999` (clear-sky sentinel) occurred on `49.19%` of negatives vs `51.98%` of positives and was capped at `12000` ft during modeling.

### 10.3 Leg-level baseline modeling and evaluation (`baseline_legs.py`)

Evaluated **8 feature sets** across **2 models** — `LogisticRegression(C=0.1, class_weight="balanced")` with fold-median imputation (no missingness indicators) and `HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150, min_samples_leaf=50, l2_regularization=2.0)` — using 32-year leave-one-year-out (LOYO) validation with 1,000 bootstrap resamples on `33,558` legs (`658` positives, baseline prevalence / random PR-AUC = `0.0196`):

- **`S_core` (6 cols):** `log_distance_mi`, `dep_hour_sin`, `dep_hour_cos`, `month_sin`, `month_cos`, `log_origin_dep_count` (excludes `leg_index_in_day`).
- **`S_full` (7 cols):** `S_core` + `leg_index_in_day`.
- **`W_wind_only` (3 cols):** `wo_dep_wind_eff`, `wo_dep_gustiness`, `wd_dep_wind_eff`.
- **`W_dep` (6 cols):** origin (`wo_dep_*`) and departure-time destination (`wd_dep_*`) weather (`wind_eff`, `gustiness`, `flight_cat`, `ts` at origin; `wind_eff`, `flight_cat` at dest).
- **`W_arr` (6 cols):** origin (`wo_dep_*`) and arrival-time destination (`wd_arr_*`) weather.
- **`SW_dep` (12 cols):** `S_core` + `W_dep`.
- **`SW_arr` (12 cols):** `S_core` + `W_arr`.
- **`SW_dep_legidx` (13 cols):** `S_full` + `W_dep`.

#### Full 32-year LOYO results (`EDA\leg_level\csv\leg_baseline_results.csv`)

| Feature set | Model | n_features | ROC-AUC | ROC 95% CI | PR-AUC | PR 95% CI | Years > 0.5 | Min–Max year ROC |
|---|---|---|---|---|---|---|---|---|
| `S_core` | logistic | 6 | **0.5710** | 0.5491–0.5931 | 0.0274 | 0.0231–0.0334 | 26/32 | 0.466–0.737 |
| `S_core` | gbm | 6 | **0.5633** | 0.5442–0.5861 | 0.0252 | 0.0226–0.0289 | 27/32 | 0.437–0.790 |
| `S_full` | logistic | 7 | **0.6081** | 0.5866–0.6312 | 0.0316 | 0.0276–0.0372 | 28/32 | 0.380–0.770 |
| `S_full` | gbm | 7 | **0.6274** | 0.6057–0.6503 | 0.0357 | 0.0309–0.0428 | 30/32 | 0.390–0.776 |
| `W_wind_only` | logistic | 3 | **0.5283** | 0.5065–0.5504 | 0.0224 | 0.0199–0.0254 | 21/32 | 0.300–0.725 |
| `W_wind_only` | gbm | 3 | **0.5250** | 0.5027–0.5479 | 0.0222 | 0.0197–0.0250 | 23/32 | 0.380–0.746 |
| `W_dep` | logistic | 6 | **0.5352** | 0.5124–0.5603 | 0.0237 | 0.0210–0.0276 | 21/32 | 0.220–0.707 |
| `W_dep` | gbm | 6 | **0.5186** | 0.4943–0.5417 | 0.0226 | 0.0201–0.0259 | 20/32 | 0.060–0.705 |
| `W_arr` | logistic | 6 | **0.5520** | 0.5275–0.5768 | 0.0261 | 0.0229–0.0310 | 24/32 | 0.070–0.710 |
| `W_arr` | gbm | 6 | **0.5487** | 0.5249–0.5723 | 0.0244 | 0.0218–0.0282 | 26/32 | 0.392–0.731 |
| `SW_dep` | logistic | 12 | **0.5834** | 0.5613–0.6051 | 0.0267 | 0.0239–0.0306 | 29/32 | 0.458–0.801 |
| `SW_dep` | gbm | 12 | **0.5713** | 0.5481–0.5947 | 0.0277 | 0.0245–0.0343 | 30/32 | 0.427–0.745 |
| `SW_arr` | logistic | 12 | **0.5896** | 0.5684–0.6113 | 0.0283 | 0.0253–0.0318 | 27/32 | 0.436–0.803 |
| `SW_arr` | gbm | 12 | **0.5807** | 0.5561–0.6074 | 0.0285 | 0.0247–0.0352 | 27/32 | 0.407–0.763 |
| `SW_dep_legidx` | logistic | 13 | **0.6097** | 0.5898–0.6290 | 0.0315 | 0.0279–0.0377 | 30/32 | 0.387–0.784 |
| `SW_dep_legidx` | gbm | 13 | **0.6309** | 0.6086–0.6504 | 0.0369 | 0.0322–0.0430 | 30/32 | 0.376–0.782 |

#### Paired ROC-AUC differences (`EDA\leg_level\csv\leg_baseline_paired.csv`)

| Comparison (new vs base) | Model | `delta_ROC_AUC` | 95% CI | Conclusion |
|---|---|---|---|---|
| `SW_dep` vs `S_core` | logistic | +0.0123 | -0.0004 to +0.0249 | Borderline positive gain |
| `SW_dep` vs `S_core` | gbm | +0.0078 | -0.0048 to +0.0206 | Not significant |
| `SW_arr` vs `S_core` | logistic | **+0.0186** | **+0.0045 to +0.0338** | Significant gain (CI > 0) |
| `SW_arr` vs `S_core` | gbm | **+0.0174** | **+0.0027 to +0.0320** | Significant gain (CI > 0) |
| `SW_dep_legidx` vs `S_full` | logistic | +0.0016 | -0.0096 to +0.0124 | No gain beyond `S_full` |
| `SW_dep_legidx` vs `S_full` | gbm | +0.0034 | -0.0051 to +0.0126 | No gain beyond `S_full` |

*(Comparing weather-only sets against `S_core` yields negative deltas across `W_wind_only`, `W_dep`, and `W_arr` because schedule carries stronger baseline signal.)*

#### Temporal holdout (`train < 2016` with 433 pos; `test >= 2016` with 225 pos)

| Feature set | Logistic ROC-AUC (95% CI) | GBM ROC-AUC (95% CI) |
|---|---|---|
| `S_core` | 0.5830 (0.5469–0.6210) | 0.5887 (0.5523–0.6259) |
| `S_full` | 0.6153 | 0.6511 |
| `W_wind_only` | 0.4849 | 0.4979 |
| `W_dep` | 0.4968 | 0.5087 |
| `W_arr` | 0.5464 (0.5088–0.5929) | 0.5273 |
| `SW_dep` | 0.5675 (0.5314–0.6030) | 0.5855 (0.5517–0.6262) |
| `SW_arr` | 0.5915 (0.5562–0.6312) | 0.6073 (0.5696–0.6429) |
| `SW_dep_legidx` | 0.6008 | 0.6348 |

#### Standardized logistic coefficients (full-fit magnitude order)

- **`SW_dep` (12 features):** `log_distance_mi` (+0.196), `dep_hour_sin` (+0.177), `wd_dep_wind_eff` (+0.135), `dep_hour_cos` (-0.101), `wd_dep_flight_cat` (+0.100), `month_sin` (+0.049), `wo_dep_gustiness` (+0.043), `month_cos` (-0.040), `wo_dep_flight_cat` (+0.039), `log_origin_dep_count` (-0.037), `wo_dep_wind_eff` (+0.027), `wo_dep_ts` (+0.015).
- **`SW_arr` (12 features):** `log_distance_mi` (+0.202), `wd_arr_flight_cat` (+0.168), `dep_hour_sin` (+0.139), `dep_hour_cos` (-0.113), `wd_arr_wind_eff` (+0.111), `month_sin` (+0.058), `month_cos` (-0.048), `wo_dep_gustiness` (+0.048), `log_origin_dep_count` (-0.038), `wo_dep_flight_cat` (+0.032), `wo_dep_wind_eff` (+0.027), `wo_dep_ts` (+0.015).

Destination weather (`wd_dep_*` and especially `wd_arr_*` flight category and wind) consistently dominates origin weather (`wo_dep_*`), aligning physically with approach/landing exposure and destination conditions.

#### Sensitivity subsets (`EDA\leg_level\csv\leg_baseline_sensitivity.csv`, logistic LOYO)

| Subset | Positives | `S_core` | `S_full` | `W_wind_only` | `W_dep` | `W_arr` | `SW_dep` (`delta` vs `S_core`) | `SW_arr` (`delta` vs `S_core`) |
|---|---|---|---|---|---|---|---|---|
| `Tiers A+B only` | 398 | 0.6444 (0.6214–0.6670) | 0.6436 | — | 0.5277 | 0.5605 | 0.6531 (+0.0089 [-0.0039, +0.0219]) | 0.6586 (+0.0143 [+0.0024, +0.0277]) |
| `Tier A only` | 304 | 0.6431 (0.6157–0.6705) | 0.6401 | 0.5339 | 0.5516 (0.5152–0.5849) | 0.5793 (0.5387–0.6180) | 0.6605 (+0.0171 [+0.0014, +0.0334]) | **0.6661** (+0.0230 [+0.0073, +0.0410]) |
| `Injury-only` | 274 | 0.5920 | 0.6348 | 0.5495 | 0.5542 | 0.5791 | 0.6101 (+0.0188 [-0.0048, +0.0412]) | 0.6096 (+0.0175 [-0.0043, +0.0370]) |
| `Non-pilot years` | 546 | 0.5711 | 0.6065 | — | 0.5453 | 0.5604 | 0.5900 (+0.0186 [+0.0042, +0.0335]) | 0.5926 (+0.0215 [+0.0060, +0.0375]) |
| `Complete 3-block wx` (33,324 rows) | 655 | 0.5716 | — | — | — | — | 0.5832 (+0.0116 [-0.0013, +0.0260]) | 0.5886 (+0.0171 [+0.0027, +0.0315]) |

- Notice that on `Tier A only` and `Tiers A+B only`, `S_full` does **not** beat `S_core` (`0.6401` vs `0.6431`; `0.6436` vs `0.6444`), directly confirming that the `S_full` jump on all rows (`0.6081`) is driven by Tier B/C `only_leg` matching bias rather than real first-leg risk.
- Both `SW_dep` and `SW_arr` achieve statistically significant `delta_ROC_AUC > 0` on `Tier A only` (`+0.0171` and `+0.0230`) and `Non-pilot years` (`+0.0186` and `+0.0215`).

#### Permutation tests (200 within-year label shuffles, logistic)

| Feature set | Observed ROC-AUC | Null 95th percentile | Permutation p-value |
|---|---|---|---|
| `W_wind_only` | 0.5283 | 0.5168 | **0.0100** |
| `W_dep` | 0.5352 | 0.5226 | **0.0149** |
| `SW_dep` | 0.5834 | 0.5216 | **0.0050** |
| `SW_arr` | 0.5896 | 0.5261 | **0.0050** |

---

## 11. All tests at a glance

| # | Test | Purpose | Result | Conclusion |
|---|---|---|---|---|
| T1 | Dataset integrity checks (`check_aircraft_day.py`) | Find duplicates, bad tails, label errors | After the tail filter: no bad tails, duplicates or label errors | Dataset structurally sound |
| T2 | NTSB to BTS match rates | Learn how many events can be matched | 23.9% to 58.5% tail and date by year | Matching is limited by non-reporting carriers and tail quality |
| T3 | Tail-quality audit by carrier-year | Find unusable tails | AA, 9E 2010, G4 2019, WN 2000 and others excluded | Excluded from both classes |
| T4 | Cancelled and diverted legs by label | Test whether the event leaves traces in the day | 25.7% vs 4.1% of days with a cancelled leg | After-the-event information exists |
| T5 | `n_legs` after removing days with cancellations or diversions | Test whether cancellations explain the leg-count pattern | ROC-AUC of fewer legs 0.670 vs 0.667 | Not explained by cancellations alone; feature still untrusted |
| T6 | Baseline models A, B, C, D | Find any signal in schedule features | A 0.669, B 0.501, C 0.580, D 0.659 | Only the contaminated features score |
| T7 | Weather data audit | Check report types, empty stations, coverage | High-frequency reports removed; 71 and then 417 airport-years recovered; 99.9% coverage | Weather data usable |
| T8 | Bucket check (pilot) | Look for a weather pattern before modeling | Flat, with two wind hints | Hypothesis generated |
| T9 | Weather models and gate (pilot) | Test whether weather adds predictive value | All five automated tests failed | No detectable signal in the pilot |
| T10 | Confirmatory wind test | Test the pre-specified wind hypothesis on new years | Shift +0.044, p = 0.0002; robust in S1 to S6 | Small, robust association |
| T11 | Post-hoc seasonality checks (`S7`, `S8`) | Test whether season or airport norm explains T10 | `S7`: +0.0400 (`p_mc = 0.0004`); `S8`: +0.0415 (`p_mc = 0.0008`) | Not explained by season or station climatology |
| T12 | Leg-level rebuild (`rebuild_leg_level.py`) | Eliminate whole-day leakage via `(ev_id, tail_norm)` matching | 166,958,921 clean legs; 658 positives (304 A, 94 B, 260 C) + 32,900 neg | Clean point-in-time leg table; `leg_index_in_day` bias identified in B/C |
| T13 | Leg-level weather attachment (`attach_weather.py`) | Join 90-min `wo_dep`, `wd_dep`, `wd_arr` METAR blocks | 99.3%–100% coverage; 0 QC problems (`obs_age_min >= 0` for `dep` blocks) | Leakage-free point-in-time weather features |
| T14 | Leg-level LOYO & paired delta models (`baseline_legs.py`) | Test schedule + point-in-time weather discrimination | `S_core` 0.5710; `SW_dep` 0.5834 (`+0.0123`); `SW_arr` 0.5896 (`+0.0186`, CI > 0) | Statistically significant point-in-time signal |
| T15 | Leg-level sensitivity & permutation tests | Check Tier A, injury, non-pilot years, and null distribution | Tier A `SW_arr` 0.6661 (`+0.0230`); permutations `p = 0.0050` (`SW_dep`/`SW_arr`) | Robust weather gain, especially at destination/arrival |

---

## 12. Interpretation and limitations

- **Association, not causation.** Season and airport climatology were ruled out by `S7` and `S8`, but unmeasured operational factors correlated with wind/ceiling and accidents could still contribute.
- **Weak effect / limited clinical utility.** Even combining schedule and destination weather at leg level, overall ROC-AUC is `0.5834–0.5896` (`0.6605–0.6661` on Tier A) and PR-AUC is `0.0267–0.0283` vs `0.0196` base rate.
- **Not calibrated.** Both `aircraft_day` and `leg_level` samples have 50 safe controls per positive, so scores rank risk rather than estimating true per-flight probabilities.
- **Scope.** Only scheduled US airlines that report to BTS; events from non-reporting carriers cannot be matched (11% to 53% of events by year). Events whose tail or date does not match are absent.
- **`leg_index_in_day` bias in Tiers B/C.** Single-leg fallback matching (`only_leg`) inflates `leg_index_in_day == 1` among Tier B/C positives, explaining why `S_full` and `SW_dep_legidx` jump on all rows while failing to improve over `S_core` within Tier A or Tiers A+B. `leg_index_in_day` should therefore be excluded (use `S_core` / `SW_dep` / `SW_arr`) or restricted carefully in downstream models.
- **Tier-A `log_distance_mi` caveat.** Tier A routes require exact origin/destination matching in BTS, so any systematic difference in route completeness or reporting by stage length could contribute to Tier A's higher `S_core` ROC-AUC (`0.6431` vs `0.5710` overall).
- **Reporting changes over time.** NTSB no-injury events fell after about 2011 (probably reporting). Results were checked on injury events only (`S3` in aircraft-day and `Injury-only` in leg-level) and with analyses stratified by year / LOYO.
- **Recent years.** NTSB records for 2022 onward may be preliminary (`S2` checks this); 2026 covers only the available BTS months through September.

---

## 13. What was not done and possible next steps

- **Exclude or isolate `leg_index_in_day`:** downstream modeling on `dataset_main.csv` / `leg_level_all.csv.gz` should avoid unadjusted `leg_index_in_day` on Tier B/C rows or restrict to `S_core`-style features plus interaction terms / non-linear tree ensembles tuned on `SW_dep` and `SW_arr`.
- **Route-matched negative control / propensity check for Tier A `distance_mi`:** verify how much of Tier A's `0.6431` schedule AUC reflects true stage-length risk vs matching completeness.
- **Pre-specified weather interactions and severe weather triggers:** test convective/icing/crosswind/low-ceiling combinations with a proper out-of-sample split.
- **Aircraft age and type** from the FAA registry (the registry was blocked from command-line download; manual download is needed).
- **More severity-specific analyses** (turbulence and gust-related events using NTSB occurrence codes).

---

## 14. Reproducibility

Download-only scripts and logs live in `download\` (excluded from git via `.gitignore`). Post-download scripts and CSVs live under `EDA\<stage>\{scripts,csv}\` (`aircraft_day`, `weather`, `leg_level`), plans live under `Model\plan\`, and `dataset_main.csv` sits at the repository root, using relative paths throughout.

| Step | Script | Output |
|---|---|---|
| 1 | `download\download_bts.py` | Monthly BTS zips (`safe_flights\`) |
| 2 | `EDA\aircraft_day\scripts\rebuild_aircraft_day.py` | `EDA\aircraft_day\csv\aircraft_day_all.csv.gz` and audit files |
| 3 | `EDA\aircraft_day\scripts\check_aircraft_day.py` | Console report (sections 1 to 11) |
| 4 | `download\download_weather.py`, then `--retry-empty` | `EDA\weather\csv\iem\*.csv.gz`, `download\weather_download_log.csv` |
| 5 | `EDA\weather\scripts\build_weather_features.py` | `EDA\aircraft_day\csv\aircraft_day_weather.csv.gz`, coverage reports |
| 6 | `EDA\aircraft_day\scripts\baseline_model.py` | Baseline leak-check evaluation |
| 7 | `EDA\aircraft_day\scripts\baseline_weather.py` (`--exclude-years` optional) | Bucket tables, results, paired differences |
| 8 | `EDA\aircraft_day\scripts\confirm_wind.py` (`--posthoc` optional) | `EDA\aircraft_day\csv\confirmatory_results.csv` |
| 9 | `EDA\leg_level\scripts\check_leg_yield.py` | Leg-level yield and timezone feasibility audit |
| 10 | `EDA\leg_level\scripts\rebuild_leg_level.py` | `EDA\leg_level\csv\leg_sample_nowx.csv.gz`, `ntsb_leg_matches.csv`, `leg_clean_waterfall.csv`, `download\leg_weather_requests.csv` |
| 11 | `download\download_weather.py` (targeted to `EDA\weather\csv\iem_legs\`) + `--retry-empty` | `EDA\weather\csv\iem_legs\*.csv.gz` (4,969/4,989 populated) |
| 12 | `EDA\leg_level\scripts\attach_weather.py` | `EDA\leg_level\csv\leg_level_all.csv.gz`, `leg_weather_coverage.csv` |
| 13 | `EDA\leg_level\scripts\baseline_legs.py` | `EDA\leg_level\csv\leg_baseline_results.csv`, `leg_baseline_paired.csv`, `leg_baseline_sensitivity.csv` |
| 14 | Copy/decompress `EDA\leg_level\csv\leg_level_all.csv.gz` | `dataset_main.csv` (33,558 rows x 61 columns) |
| Helper | `download\find_station.py` | Looks up an airport's IEM station ID |

Settings that matter: negatives per positive 50; random seed 42 (sampling) and 1 (confirmatory test); bootstrap 500 or 1,000 resamples; 5,000 permutations in the confirmatory test and 200 within-year permutations in `baseline_legs.py`; IEM report types 3 and 4 only; aircraft-day weather window 36 hours from 00:00 UTC on the flight date; leg-level weather window 90 minutes (`wo_dep` & `wd_dep` backward at `dep_utc`, `wd_arr` nearest at `arr_utc`); `ceiling_ft` capped at 12,000 ft in `baseline_legs.py`.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| ROC-AUC | Probability that a random positive scores higher than a random negative (0.5 is chance, 1 is perfect) |
| PR-AUC | Area under the precision-recall curve; compare it with the share of positives (0.0196 here) |
| Bootstrap interval | Range of a statistic across many resamples of the data; wide when positives are few |
| Leave-one-year-out | Train on all years but one, test on the held-out year, repeat for each year |
| Leakage | A feature that contains information the model would not have at prediction time |
| Stratified | Compared only within groups (here year by carrier, or year by carrier by season in S7) |
| Percentile rank | Position of a value among its group, from 0 to 1 |
| METAR | Routine aviation weather report, issued about hourly |
| IFR / LIFR | Instrument flight rules and low IFR flight categories (poor visibility or low clouds) |
| Post-hoc | An analysis added after seeing the main result; reported but not used for the decision |
| `wo_dep` / `wd_dep` / `wd_arr` | Point-in-time leg weather blocks: origin at departure (`wo_dep`, backward), destination at departure (`wd_dep`, backward), and destination at arrival (`wd_arr`, nearest) |
| Tier A / B / C | Leg matching confidence tiers: A (`route`, `route_time`), B (`time`, `only_leg`), C (`only_leg_route_conflict`, `midpoint`, `pm1day_*`) |
