# SkyRank — Scheduled U.S. Part 121 Flight Risk Ranking (`1995–2026`)

SkyRank builds a leakage-free, point-in-time dataset for ranking scheduled U.S. commercial airline flight legs (FAR Part 121) by NTSB accident/incident risk using historical flight schedules and METAR/ASOS airport weather.

> **Main Deliverable:** [dataset_main.csv](dataset_main.csv) (`33,558` flight legs × `61` columns, uncompressed CSV copy of `EDA/leg_level/csv/leg_level_all.csv.gz`).  
> *For exploratory analysis history, confirmatory statistics, and full per-test tables, see [EDA_and_results_report.md](EDA_and_results_report.md) and [EDA/eda_overview.md](EDA/eda_overview.md).*

---

## 1. Downloaded Datasets & What Is Preserved in `dataset_main.csv`

Four external data sources were downloaded and combined into the leg-level benchmark dataset. Only leakage-free scheduled attributes, matched event metadata, and strictly time-aligned weather observations are preserved in `dataset_main.csv`.

| External Dataset | Raw Source Stored Locally | Preserved Information in `dataset_main.csv` | Filtering / Cleaning Applied |
|---|---|---|---|
| **NTSB Aviation Accident Database** | `crash_incident/ntsb/ntsb_part121_schd_us_1995_latest.csv` (`1,730` filtered Part 121 scheduled U.S. rows, `1995–2026`; raw `.mdb` exports) | Binary `label` (`1` = accident/incident), `ev_id` (`629` unique events across `658` leg rows), `ev_highest_injury` (`NONE`, `MINR`, `SERS`, `FATL`), `tier` (`A`/`B`/`C`), and `match_method` | Filtered to scheduled U.S. Part 121 carriers with valid FAA N-numbers; keyed on `(ev_id, tail_norm)` so **both** Part 121 aircraft in two-aircraft incidents/collisions are preserved separately; events matched to specific BTS legs via route/time/fallback tiers (`973` unmatched/ambiguous dropped). |
| **BTS Reporting Carrier On-Time Performance** | `safe_flights/bts_ontime/<year>/*.zip` (`381` monthly `.zip` archives across `1995–2026`, with `2026` through September) | Leg key (`leg_id`), `tail_norm`, `FlightDate`, `year`, `carrier`, `Origin`, `Dest`, UTC times (`dep_utc`, `arr_utc`), local hour (`dep_hour_local`), `crs_elapsed_min`, `distance_mi`, `month`, `day_of_week`, `leg_index_in_day`, `sched_turn_min`, and annual airport departure volume `origin_dep_count` | Cleaned `166,958,921` operating legs (dropped cancelled legs, non-FAA tails, `0/0` sentinel times in `1995–2000`, invalid O/D pairs, and unreliable carrier-years); **post-event BTS columns (`ActualElapsedTime`, delays, `Cancelled`, `Diverted`) are discarded**. Negatives are sampled `50:1` per `(year, carrier)` from non-event aircraft-days. |
| **Iowa Environmental Mesonet (IEM) ASOS/METAR** | `EDA/weather/csv/iem_legs/<STATION>_<YEAR>.csv.gz` (`4,969 / 4,989` populated station-years, `45.24 MB`) | `39` point-in-time weather variables (`13` fields × `3` blocks: `wo_dep_*`, `wd_dep_*`, `wd_arr_*`) joined via `pandas.merge_asof` with a `90min` tolerance | Restricted to routine/special METAR reports (`report_type` `3` & `4`, excluding 5-minute high-frequency bursts), range-checked, deduplicated, and joined strictly backward (`<= dep_utc`) for departure forecasts and nearest (`arr_utc`) for arrival diagnostics. |
| **NOAA Integrated Surface Database (ISD) Catalog** | `EDA/weather/csv/noaa_isd/isd-history.csv` (`1` station catalog CSV) | Reflected indirectly via UTC departure/arrival timestamps (`dep_utc`, `arr_utc`) and accurate `obs_age_min` alignment against UTC METARs | Mapped `2,391` airports (`ICAO_TO_IATA` + `timezonefinder`) to IANA timezones before converting BTS local `HHMM` schedules to UTC; `8,261` (`0.0049%`) legs with ambiguous DST/missing tz were dropped. |

---

## 2. Detailed Specification of `dataset_main.csv`

- **Shape:** `33,558` rows × `61` columns (`11,201,959` bytes uncompressed CSV).
- **Coverage:** `32` calendar years (`1995–2026`), `26` BTS reporting carriers, `303` origin airports, `322` destination airports, `9,301` unique FAA tail numbers.
- **Class Balance (`50:1` carrier-year stratified case-control):**
  - **Positives (`label = 1`):** `658` flight legs spanning `629` unique `ev_id`s (`304` Tier A, `94` Tier B, `260` Tier C).
  - **Injury Breakdown (`ev_highest_injury`):** `NONE`: `355`, `SERS`: `214`, `MINR`: `53`, `FATL`: `7`, missing/blank: `29` (`274` injury positives total).
  - **Negatives (`label = 0`):** `32,900` safe flight legs from non-event aircraft-days, matched to positives at `50:1` within every `(year, carrier)` stratum.

### 2.1 Column Dictionary (All 61 Columns)

#### Group A: Identifiers & Timestamps (`1–9`) — *Never use raw IDs as features*

| # | Column | Dtype | Nulls | Description & Modeling Role |
|---:|---|---|---:|---|
| 1 | `leg_id` | `str` | `0` | Unique leg identifier formatted `YYYYMMDD_TAIL_HHMM_ORIG_DEST` (e.g., `19950106_N981DL_0800_SHV_MLU`). Primary key only. |
| 2 | `tail_norm` | `str` | `0` | Normalized FAA N-number registration (≥ 5 chars). Identifier only. |
| 3 | `FlightDate` | `str` | `0` | Local scheduled flight date (`YYYY-MM-DD`). Identifier/ordering only. |
| 4 | `year` | `int64` | `0` | Calendar year (`1995–2026`). Use strictly as cross-validation / temporal split key (LOYO or `< 2016` vs `>= 2016`), never as a predictive feature. |
| 5 | `carrier` | `str` | `0` | 2-letter BTS carrier code (`26` unique). Stratified identically across positives and negatives (`50:1`), so carrier has near-zero marginal contrast by design. |
| 6 | `Origin` | `str` | `0` | 3-letter IATA origin airport code (`303` unique). Key for airport volume (`origin_dep_count`) and origin weather (`wo_dep_*`). |
| 7 | `Dest` | `str` | `0` | 3-letter IATA destination airport code (`322` unique). Key for destination weather (`wd_dep_*`, `wd_arr_*`). |
| 8 | `dep_utc` | `str` | `0` | Scheduled departure timestamp in UTC (`YYYY-MM-DD HH:MM:SS+00:00`). Weather join timestamp for `wo_dep_*` and `wd_dep_*`. |
| 9 | `arr_utc` | `str` | `0` | Scheduled arrival timestamp in UTC (`dep_utc + crs_elapsed_min`). Weather join timestamp for `wd_arr_*`. |

#### Group B: Target, Matching Tiers & Event Metadata (`10–14`) — *Do NOT use `11–14` as features*

| # | Column | Dtype | Nulls | Description & Modeling Role |
|---:|---|---|---:|---|
| 10 | `label` | `int64` | `0` | **Binary target (`1` = NTSB event leg, `0` = sampled safe leg).** Prevalence = `0.0196` (`658 / 33,558`). |
| 11 | `tier` | `str` | `32,900` | Matching confidence for positives: `A` (`304`, route-verified), `B` (`94`, time or safe `only_leg`), `C` (`260`, midpoint, route-conflict `only_leg`, or `±1` day). Used for sensitivity slicing, never as a feature. |
| 12 | `match_method` | `str` | `32,900` | Specific rule that assigned the leg (`route` `291`, `only_leg_route_conflict` `86`, `pm1day_route` `71`, `time` `65`, `only_leg` `29`, `pm1day_only_leg_route_conflict` `29`, `pm1day_time` `28`, `midpoint` `24`, `route_time` `13`, `pm1day_midpoint` `11`, `pm1day_only_leg` `7`, `pm1day_route_time` `4`). |
| 13 | `ev_id` | `str` | `32,900` | NTSB event ID (`629` unique values across `658` positives). Useful for grouping two-aircraft collision pairs in evaluation splits. |
| 14 | `ev_highest_injury` | `str` | `32,929` | Highest NTSB injury severity (`NONE`, `MINR`, `SERS`, `FATL`). Used only for injury-only sensitivity subsets (`274` injury events). |

#### Group C: Pre-Departure Schedule & Operational Context (`15–22`) — *Core Model Inputs*

| # | Column | Dtype | Nulls | Description & How It Affects the Model |
|---:|---|---|---:|---|
| 15 | `dep_hour_local` | `int64` | `0` | Scheduled local departure hour (`0–23`). Encoded as cyclical `dep_hour_sin` and `dep_hour_cos`; strongly predictive in logistic models (`dep_hour_sin` = `+0.139` to `+0.177`, `dep_hour_cos` = `-0.101` to `-0.113`), reflecting diurnal operational/visibility risk variation. |
| 16 | `crs_elapsed_min` | `float64` | `0` | Scheduled block duration in minutes. Collinear with `distance_mi` (baseline linear models use `log_distance_mi`, leaving duration optional for tree models). |
| 17 | `distance_mi` | `float64` | `0` | Great-circle route distance in miles (`log1p(distance_mi)` in linear models). **Single strongest schedule predictor** (`log_distance_mi` coef `+0.196` in `SW_dep`, `+0.202` in `SW_arr`): longer flights carry higher per-leg exposure. *(Note: Tier A exact-route matches are especially sensitive to `distance_mi`, contributing to Tier A `S_core` ROC-AUC `0.6431` vs `0.5710` overall.)* |
| 18 | `month` | `int64` | `0` | Calendar month (`1–12`). Encoded via `month_sin` (`+0.049` to `+0.058`) and `month_cos` (`-0.040` to `-0.048`) to adjust for seasonal traffic and weather patterns. |
| 19 | `day_of_week` | `int64` | `0` | ISO day of week (`1`–`7`). Available operational schedule feature (omitted from the compact 6-feature `S_core`). |
| 20 | `leg_index_in_day` | `int64` | `0` | Scheduled 1-based sequence number of this leg for `tail_norm` on `FlightDate` (`1..15`). **CRITICAL BIAS WARNING:** While `leg_index_in_day` raises all-row GBM ROC-AUC from `0.5633` (`S_core`) to `0.6274` (`S_full`), this gain is largely a **matching artifact**: fallback matching (`only_leg`) in Tiers B/C disproportionately selects `leg_index_in_day == 1` (`46.8%` Tier B, `48.5%` Tier C vs `33.6%` Tier A and `24.0%` negatives). Inside Tier A alone, `S_full` (`0.6401`) fails to beat `S_core` (`0.6431`). **Exclude `leg_index_in_day` on unfiltered rows.** |
| 21 | `sched_turn_min` | `float64` | `8,851` | Scheduled turnaround time in minutes since the tail's prior leg on that day (`NaN` whenever `leg_index_in_day == 1`). Because `leg_index_in_day == 1` is inflated in Tier B/C positives, missingness differs (`57.90%` non-null in positives vs `73.94%` in negatives). |
| 22 | `origin_dep_count` | `int64` | `0` | Total clean BTS departures at `Origin` in that calendar year (computed prior to negative sampling; transformed as `log1p`). Weak negative weight (`-0.037` to `-0.038`), indicating slightly lower per-departure event rates at major hubs vs smaller stations. |

#### Group D: Point-in-Time Weather Features (`23–61`, `13` fields × `3` blocks)

Three identical sets of `13` meteorological variables are joined from `EDA/weather/csv/iem_legs/`:
1. **`wo_dep_*` (`cols 23–35`):** **Origin airport** latest METAR at or before `dep_utc` (`backward` asof ≤ 90m; `99.66%` non-null; strictly **forecast-feasible** before takeoff).
2. **`wd_dep_*` (`cols 36–48`):** **Destination airport** latest METAR at or before `dep_utc` (`backward` asof ≤ 90m; `99.66%` non-null; strictly **forecast-feasible** proxy before departure).
3. **`wd_arr_*` (`cols 49–61`):** **Destination airport** nearest METAR to `arr_utc` (`nearest` asof ±90m; `99.76%` non-null; **diagnostic arrival conditions**, useful for evaluating weather physics during approach/landing rather than strict pre-takeoff deployment).

Each prefix contains these `13` columns:

| Suffix | Nulls (`wo_dep` / `wd_dep` / `wd_arr`) | Encoding & Domain | Physical Meaning & Modeling Effect |
|---|---:|---|---|
| `_vsby` | `142` / `140` / `106` | `float64` (statute miles, `[0, 100]`) | Prevailing horizontal visibility at the airfield. Lower visibility elevates `flight_cat` and reduces runway margin. |
| `_wind_eff` | `237` / `235` / `188` | `float64` (knots, `max(sknt, gust)`) | Peak effective wind speed (sustained or gust). **Primary physical weather signal:** positive standardized weights in both `SW_dep` (`wd_dep_wind_eff +0.135`, `wo_dep_wind_eff +0.027`) and `SW_arr` (`wd_arr_wind_eff +0.111`). |
| `_gustiness` | `237` / `235` / `189` | `float64` (knots, `max(0, gust - sknt)`) | Gust spread above sustained wind speed. Contributes consistently (`wo_dep_gustiness` `+0.043` to `+0.048`). |
| `_ceiling_ft` | `368` / `369` / `300` | `float64` (feet AGL; **`99999` = clear sky / no BKN or OVC ceiling**) | Lowest broken/overcast cloud layer base (`skyl1–4` where `skyc` is `BKN`/`OVC`/`VV`). **`99999` appears on `49.25%` of rows** (`49.19%` neg vs `51.98%` pos); **must be clipped** (e.g., capped at `12,000` ft) before scaling or linear modeling. |
| `_tmpf` | `226` / `253` / `194` | `float64` (°F, `[-80, 130]`) | Surface air temperature. Used to compute dewpoint spread and surface icing conditions. |
| `_dew_spread` | `235` / `264` / `204` | `float64` (°F, `tmpf - dwpf`) | Temperature–dewpoint spread (fog/low-cloud/moisture indicator). |
| `_ts` | `114` / `114` / `81` | Binary (`0`/`1`) | Thunderstorm indicator parsed from `wxcodes` (`TS`). Small positive coefficient (`wo_dep_ts +0.015`). |
| `_fz` | `114` / `114` / `81` | Binary (`0`/`1`) | Freezing precipitation indicator parsed from `wxcodes` (`FZ`). Sparse tail-risk flag. |
| `_snow` | `114` / `114` / `81` | Binary (`0`/`1`) | Snow indicator parsed from `wxcodes` (`SN`/`SG`/`GS`/`GR`). |
| `_rain` | `114` / `114` / `81` | Binary (`0`/`1`) | Rain indicator parsed from `wxcodes` (`RA`/`DZ`). |
| `_flight_cat` | `129` / `130` / `93` | Ordinal (`0`=`VFR`, `1`=`MVFR`, `2`=`IFR`, `3`=`LIFR`) | Aviation flight category derived from visibility and ceiling (`0`: `27,561` rows, `1`: `3,827`, `2`: `1,409`, `3`: `632` in `wo_dep`). **Strongest weather variable in `SW_arr`** (`wd_arr_flight_cat +0.168`; `wd_dep_flight_cat +0.100`; `wo_dep_flight_cat +0.032` to `+0.039`). |
| `_icing_proxy` | `114` / `114` / `81` | Binary (`0`/`1`) | `1` when air temp ≤ `37.4°F` (`3°C`) and visible moisture/precipitation is present. |
| `_obs_age_min` | `114` / `114` / `81` | `float64` (minutes) | **QA audit column (not a feature):** `target_utc - valid_utc`. Strictly `>= 0` for `wo_dep` (`0–86`, median `26`m) and `wd_dep` (`0–90`, median `26`m), confirming zero future leakage; `wd_arr` spans `-88` to `+89`m (median `+1`m). |

---

## 3. Baseline Model Performance on `dataset_main.csv`

Evaluated via 32-year leave-one-year-out (LOYO) validation (`Baseline` random PR-AUC = `0.0196`) using balanced `LogisticRegression(C=0.1)` and shallow `HistGradientBoostingClassifier(max_depth=2)` (`EDA/leg_level/scripts/baseline_legs.py`):

| Feature Set | Scope | LOYO ROC-AUC (Logistic) | LOYO ROC-AUC (GBM) | Paired Gain vs `S_core` (Logistic) | Interpretation |
|---|---|---:|---:|---|---|
| **`S_core`** (`6` cols) | Schedule without `leg_index_in_day` | `0.5710` (`0.5491–0.5931`) | `0.5633` (`0.5442–0.5861`) | — | Clean pre-departure baseline (`log_distance_mi`, `dep_hour`, `month`, `origin_dep_count`); reaches `0.6431` on Tier A. |
| **`W_dep`** (`6` cols) | `wo_dep` + `wd_dep` weather only | `0.5352` (`0.5124–0.5603`) | `0.5186` (`0.4943–0.5417`) | `-0.0363` | Permutation `p = 0.0149` (weather carries signal above chance, weaker than route length). |
| **`W_arr`** (`6` cols) | `wo_dep` + `wd_arr` weather only | `0.5520` (`0.5275–0.5768`) | `0.5487` (`0.5249–0.5723`) | `-0.0193` | Arrival destination weather carries stronger standalone discrimination than departure-time dest weather. |
| **`SW_dep`** (`12` cols) | `S_core` + `W_dep` (forecast-feasible) | `0.5834` (`0.5613–0.6051`) | `0.5713` (`0.5481–0.5947`) | `+0.0123` `[-0.0004, +0.0249]` | Significant on Tier A (`0.6605`, `+0.0171`), non-pilot years (`+0.0186`), and permutations (`p = 0.0050`). |
| **`SW_arr`** (`12` cols) | `S_core` + `W_arr` (arrival diagnostic) | **`0.5896`** (`0.5684–0.6113`) | `0.5807` (`0.5561–0.6074`) | **`+0.0186`** `[+0.0045, +0.0338]` | Statistically significant gain (`+0.0174` GBM; Tier A `0.6661`, `+0.0230`; permutation `p = 0.0050`). PR-AUC = `0.0283`. |
| **`S_full` / `SW_dep_legidx`** | Adds `leg_index_in_day` | `0.6081` / `0.6097` | `0.6274` / `0.6309` | `+0.0016` over `S_full` | **Inflated on all rows by Tier B/C `only_leg` matching bias**; does not improve within Tier A (`0.6401` vs `0.6431`). |

---

## 4. Repository Structure

```text
.
├── dataset_main.csv               # Master dataset (33,558 legs × 61 cols)
├── EDA_and_results_report.md      # Full exploratory & confirmatory report
├── PROJECT_STATE.md               # Self-contained state & onboarding spec
├── EDA/
│   ├── eda_overview.md            # Cross-folder logic & results summary
│   ├── aircraft_day/{scripts,csv}/ # Aircraft-day stage & confirmatory wind test
│   ├── weather/{scripts,csv}/     # IEM METAR archives, NOAA ISD catalog, cleaning
│   └── leg_level/{scripts,csv}/   # Plan B leg rebuild, weather join, baseline eval
├── Model/plan/                    # Design blueprints & confirmatory protocols
├── download/                      # Download scripts & manifests (gitignored)
├── crash_incident/                # Raw & filtered NTSB records (gitignored junction)
└── safe_flights/                  # Raw monthly BTS zips (gitignored junction)
```
