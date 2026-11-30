# Pre-Departure Flight Risk Ranking (U.S. Part 121)

Pre-departure flight risk ranking for scheduled U.S. Part 121 commercial airlines using **NTSB** accident/incident records and **BTS On-Time** flight schedules, expanding next with hourly **Iowa Environmental Mesonet (IEM)** airport weather.

## Project Context & Current Path

Because matching single flight legs initially yielded too few matched events, the current master dataset aggregates flights to the **aircraft-day** level (one physical aircraft on one date) across five pilot years (`2000`, `2005`, `2010`, `2016`, `2019`), sampling ~50 safe aircraft-days per event stratified by airline.

Baseline leave-one-year-out testing on `aircraft_day_all.csv.gz` showed:
* **First-leg scheduled features only (`B_first_leg`):** ~`0.50` ROC-AUC (no detectable signal).
* **Whole-day scheduled features (`A_all_scheduled`):** ~`0.67` ROC-AUC, driven almost entirely by `n_legs` (~`0.66`), which is suspected of after-the-event contamination (events disrupt later legs via cancellations, diversions, or aircraft swaps).

**Current direction (Adding Weather):** We are extending the dataset with external hourly airport weather (`implementation_A_weather_on_aircraft_day.md`). Because an accident cannot alter external weather, testing first-leg origin/destination weather (`fl_` scope) checks whether a genuine, leak-free pre-flight signal exists before investing in a full leg-level rebuild.

---

## Data Sources

| Role | Source / Site | Link | Status in `aircraft_day_all.csv.gz` |
|---|---|---|---|
| **Accidents & incidents** *(Positive class)* | **NTSB Aviation Accident Database** (`avall.zip`, `Pre2008.zip`, filtered to scheduled U.S. Part 121 carriers) | https://data.ntsb.gov/avdata | **Included** |
| **Normal flights & schedules** *(Negative class & flight legs)* | **Bureau of Transportation Statistics (BTS) — TranStats Airline On-Time Performance** (monthly Reporting Carrier `.zip` files for `2000`, `2005`, `2010`, `2016`, `2019`) | https://www.transtats.bts.gov/ | **Included** |
| **Hourly airport weather** *(METAR/ASOS observations, report types 3 & 4)* | **Iowa Environmental Mesonet (IEM)** ASOS/METAR Archive | https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py | **Not yet added** *(downloaded separately via `download_weather.py` and merged in the next step to produce `aircraft_day_weather.csv.gz`)* |

*(Reference station catalogs from NOAA ISD/GHCNh and aggregate statistics from World Bank `IS.AIR.DPRT` / Our World in Data are stored locally only for optional station-mapping or rate sanity checks, not as model inputs.)*

---

## Master Dataset: `aircraft_day/aircraft_day_all.csv.gz` (28 Columns)

**Size:** `5,763` rows (`113` positive event aircraft-days + `5,650` sampled safe aircraft-days).  
**Unit of analysis:** One row per (`tail_norm`, `FlightDate`). *(Does not include weather features yet.)*

### 1. Identifiers & Split Keys *(Do NOT use as model features)*
| Column | Type / Format | Meaning & Modeling Role |
|---|---|---|
| `tail_norm` | Text | Normalized FAA N-number registration (e.g., `N12345`; ≥ 5 chars, invalid/placeholder tails removed). Row ID only. |
| `FlightDate` | Date | Local calendar date of the flights. Row ID only. |
| `year` | Integer | Calendar year (`2000`, `2005`, `2010`, `2016`, `2019`). Cross-validation split key only. |
| `carrier` | Text | Normalized 2-letter BTS airline code (e.g., `DL`, `UA`, `WN`, `OO`). Carrier-years with broken tail codes are excluded; negatives are stratified by carrier, so carrier share is identical across classes. |

### 2. Safe Pre-Departure Features *(Usable — known before the first leg departs)*
| Column | Type / Format | Meaning & Modeling Role |
|---|---|---|
| `month` | Integer (`1`–`12`) | Month of `FlightDate` (captures seasonality). |
| `day_of_week` | Integer (`1`–`7`) | Day of week (`1` = Monday, `7` = Sunday). |
| `min_crs_dep` | Integer (`HHMM`) | Scheduled local departure time of the day's **first leg**. Convert to minutes since midnight before modeling. |
| `first_origin` | Text (3-letter IATA) | Origin airport of the first leg. Used to define the primary (`fl_`) weather scope. |
| `first_dest` | Text (3-letter IATA) | Destination airport of the first leg. Used to define the primary (`fl_`) weather scope. |
| `first_distance` | Float (miles) | Scheduled route distance of the first leg. |
| `first_crs_elapsed` | Float (minutes) | Scheduled elapsed block time of the first leg. |
| `first_crs_arr` | Integer (`HHMM`) | Scheduled local arrival time of the first leg. Convert to minutes since midnight before modeling. |

### 3. Whole-Day Scheduled Aggregates *(Suspect — possibly contaminated by post-event disruption)*
These summarize every BTS leg tied to that tail on that date. Because an event can shorten the rest of an aircraft's day, these features can leak aftermath effects:

| Column | Type / Format | Meaning |
|---|---|---|
| `n_legs` | Integer | Number of scheduled BTS legs recorded for that tail on that day. |
| `total_distance` | Float (miles) | Sum of scheduled distances across all legs on that aircraft-day. |
| `mean_distance` | Float (miles) | Average scheduled leg distance on that aircraft-day. |
| `max_distance` | Float (miles) | Longest scheduled single leg distance on that aircraft-day. |
| `has_longhaul` | Binary (`0`/`1`) | `1` if `max_distance > 1000` miles, else `0`. |
| `max_crs_arr` | Integer (`HHMM`) | Scheduled arrival time of the **last leg** of the day (after sorting by scheduled departure). |
| `last_dest` | Text (3-letter IATA) | Destination airport of the day's **last leg**. |
| `mean_crs_elapsed` | Float (minutes) | Mean scheduled flight duration across legs that day. |
| `airports_visited` | Text (comma-separated) | Alphabetically sorted list of unique airports visited that day. Used to define the diagnostic (`day_`) weather scope. |
| `n_unique_airports` | Integer | Count of distinct airports in `airports_visited`. |

### 4. Leakage Diagnostics *(NEVER use as model features)*
| Column | Type / Format | Meaning & Why Excluded |
|---|---|---|
| `n_cancelled` | Integer | Count of cancelled legs (`Cancelled == 1`) on that tail-date (among legs keeping a valid tail). Events often trigger cancellations. |
| `n_diverted` | Integer | Count of diverted legs (`Diverted == 1`) on that tail-date. Diversions can be caused directly by the event. |
| `route_matched` | Boolean (`True`/`False`) | `True` if the NTSB departure and destination airports match an actual BTS leg flown by that tail on that date (`False` for all negatives). Leaks the label. |

### 5. Target & Event Metadata *(NEVER use metadata as features)*
| Column | Type / Format | Meaning |
|---|---|---|
| `label` | Binary (`0`/`1`) | **Target variable.** `1` if an eligible scheduled U.S. Part 121 NTSB accident or incident matched that `tail_norm` and exact `FlightDate`; `0` for sampled safe aircraft-days. |
| `ev_id` | Text | NTSB event identifier for positive rows; blank for all negatives. ID only. |
| `ev_highest_injury` | Text | Highest injury severity in the NTSB report (`FATL`, `SERS`, `MINR`, `NONE`, `UNK`; blank for negatives and 6 positives). Used only for severity sensitivity checks. |

---

## Code & Documentation Overview

All scripts live in the repository root and resolve data paths relative to their own directory (`Path(__file__).resolve().parent`).

### Core Dataset & Baseline Scripts
* **`rebuild_aircraft_day.py`**  
  Builds the aircraft-day dataset from raw filtered NTSB events and monthly BTS On-Time `.zip` files (`2000, 2005, 2010, 2016, 2019`). It drops carrier-years with unreliable tail numbers (explicit exclusions plus any carrier-year with < 50% FAA-format tails), keeps valid FAA N-numbers (≥ 5 chars), aggregates scheduled leg features to `(tail_norm, FlightDate)`, labels exact tail+date matches (checking `route_matched` against all BTS legs), and samples ~50 negatives per positive stratified by carrier. Outputs `aircraft_day_all.csv.gz`, per-year files, and audit logs.
* **`check_aircraft_day.py`**  
  Runs data-quality and leakage sanity checks on `aircraft_day_all.csv.gz`: verifies yearly class counts, checks for invalid/short tails, flags oversized leg counts (`n_legs > 12`), checks for duplicate `(tail_norm, FlightDate)` rows, validates `label`/`ev_id` consistency, compares carrier mixes between classes, verifies `HHMM` bounds, and summarizes missing values.
* **`baseline_model.py`**  
  Evaluates leave-one-year-out cross-validation baselines using balanced `LogisticRegression` and `HistGradientBoostingClassifier` across four feature sets (`A_all_scheduled`, `B_first_leg`, `C_n_cancelled`, `D_n_legs`). Reports pooled ROC-AUC and PR-AUC with 1,000-sample bootstrap 95% confidence intervals, per-year AUC ranges, and standardized logistic coefficients. Saves `aircraft_day/baseline_results.csv`.

### Weather Pipeline Scripts (Current Path — Not Yet Merged)
* **`download_weather.py`**  
  Downloads hourly METAR/ASOS observations (`report_type` `3` routine and `4` special only, avoiding 5-minute high-frequency reports in newer years) from the Iowa Environmental Mesonet (IEM) for every `(station, year)` appearing in `airports_visited`. Retains observations in `[FlightDate 00:00 UTC, FlightDate + 36h)` to guarantee coverage of U.S. local operating days. Supports `--test`, `--dry-run`, `--limit`, resumable runs, and `--retry-empty` (which falls back to ICAO / `K`-prefixed IDs for airports missing under 3-letter codes). Writes `weather/iem/<STATION>_<YEAR>.csv.gz` and `weather/weather_download_log.csv`.
* **`implementation_A_weather_on_aircraft_day.md`**  
  Full specification and reference implementation for the weather signal test, including cleaning rules, feature definitions, and the pass/fail evaluation gate. It defines two scripts to assemble and run next:
  * **`build_weather_features.py`**: Cleans raw IEM observations (physical bounds, timestamp deduplication, aviation ceiling, VFR/MVFR/IFR/LIFR flight categories, present-weather flags, effective wind/gustiness, and a basic icing proxy), aggregates 36-hour airport windows into first-leg (`fl_`) and whole-day (`day_`) scopes, and outputs `aircraft_day/aircraft_day_weather.csv.gz` (60 columns) plus `aircraft_day/weather_coverage_report.csv`.
  * **`baseline_weather.py`**: Extends `baseline_model.py` on the full-coverage subset (`fl_n_airports_wx == 2`), computes quintile/flag relative-risk bucket tables (`aircraft_day/bucket_tables.csv`), and runs paired bootstrap delta-ROC-AUC comparisons adding weather features (`W_compact`, `W_full`, `BW`) against the first-leg baseline (`B`). Saves `aircraft_day/weather_signal_results.csv`.

---

## Repository Layout

```text
.
├── rebuild_aircraft_day.py
├── check_aircraft_day.py
├── baseline_model.py
├── download_weather.py
├── build_weather_features.py                  # from Implementation Guide A
├── baseline_weather.py                        # from Implementation Guide A
├── implementation_A_weather_on_aircraft_day.md
├── crash_incident/ntsb/
│   └── ntsb_part121_schd_us_1995_2019.csv     # filtered NTSB events (input)
├── safe_flights/bts_ontime/<year>/*.zip       # monthly BTS On-Time zips (input)
├── aircraft_day/
│   ├── aircraft_day_all.csv.gz                # 5,763 rows × 28 cols (current master)
│   ├── aircraft_day_<year>.csv.gz
│   ├── baseline_results.csv
│   ├── carrier_mapping_audit.csv
│   ├── class_counts_per_year.csv
│   ├── excluded_carrier_years.csv
│   └── aircraft_day_weather.csv.gz            # output after weather step (60 cols)
└── weather/
    ├── weather_download_log.csv
    └── iem/<STATION>_<YEAR>.csv.gz