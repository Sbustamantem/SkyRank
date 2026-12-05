# EDA Overview: Folder Logic and Results Guide

Companion guide to [EDA_and_results_report.md](../EDA_and_results_report.md). While the main report documents every experiment, table, and limitation in full, this document explains **what each folder under `EDA/` did**, **why the analytical logic progressed from one stage to the next**, and **how each folder connects to the final results**.

---

## How the Folders Fit Together

```text
  [1] EDA/aircraft_day/  ──► Exposed whole-day post-event leakage (n_legs, cancellations)
           │                 Confirmed a real but weak wind link (P1: +0.0440, S7/S8 post-hoc)
           ▼
  [2] EDA/weather/       ──► Cleaned IEM METAR/ASOS archives + NOAA ISD timezones
           │                 Supplied shared feature/cleaning logic (clean_iem, add_flags)
           ▼
  [3] EDA/leg_level/     ──► Rebuilt at individual flight-leg grain (166.96M clean legs -> 33,558 sample)
                             Attached 90-min point-in-time weather (wo_dep, wd_dep, wd_arr)
                             Proved statistically significant weather lift over schedule (SW_arr +0.0186)
                             Exported master dataset -> ../dataset_main.csv
```

---

## 1. `EDA/aircraft_day/` — Leakage Discovery & Confirmatory Wind Signal

**Why this folder exists:** The first modeling unit grouped all flights of a tail number on a local calendar date (`aircraft_day_all.csv.gz`: `34,782` rows, `682` positives, `34,100` negatives across `1995–2026`).

- **What its logic uncovered (`check_aircraft_day.py`, `baseline_model.py`):**
  - Whole-day activity features initially scored around `ROC-AUC 0.66–0.67`, but integrity and ablation checks showed this was **post-event contamination**: positive days had fewer legs (`3.29` vs `4.44`) and far more cancelled legs (`25.7%` vs `4.1%`) because an accident/incident stops the aircraft for the rest of the day.
  - Restricting to features known before the first flight of the day (`B_first_leg`) dropped `ROC-AUC` to `0.501` (chance).
- **What its weather & confirmatory tests proved (`baseline_weather.py`, `confirm_wind.py`):**
  - Even though coarse 36-hour day-level weather failed to lift pilot-year models, exploratory buckets pointed toward wind (`fl_max_wind`).
  - A pre-specified stratified rank test on the 27 held-out years (`570` positives) confirmed a small but robust wind association (`P1`: `+0.0440` percentile shift, `95% CI: +0.020 to +0.068`, `p = 0.0002`).
  - Post-hoc checks (`S7`: `year x carrier x season` strata, `+0.0400`, `p_mc = 0.0004`; `S8`: wind relative to airport seasonal norm, `+0.0415`, `p_mc = 0.0008`) ruled out calendar seasonality and station climatology as the explanation.
- **Role in the project:** Established that wind is genuinely associated with events, but proved that **aircraft-day aggregation is too coarse and leak-prone** — directly motivating the move to `EDA/leg_level/`.

*(See [aircraft_day.md](aircraft_day/aircraft_day.md) for the per-file inventory.)*

---

## 2. `EDA/weather/` — Clean METAR Archives & Point-in-Time Primitives

**Why this folder exists:** Raw IEM METAR/ASOS downloads include sensor outliers, variable report frequencies, and missing-airport quirks, while leg-level timestamps require accurate airport timezones.

- **What its logic accomplished (`build_weather_features.py`, `csv/iem/`, `csv/iem_legs/`, `csv/noaa_isd/`):**
  - Standardizes raw METAR/ASOS CSVs via `clean_iem` (UTC timestamp parsing, physical range bounds) and engineers aviation risk features via `add_flags` (`wind_eff`, `gustiness`, `ceiling_ft`, `flight_cat`, `dew_spread`, `ts`, `fz`).
  - First produced the 36-hour aircraft-day weather table (`aircraft_day_weather.csv.gz`), then provided the `noaa_isd/isd-history.csv` catalog (`2,391` airports mapped to IANA timezones) and the `iem_legs/` archive (`4,969 / 4,989` populated station-years, `99.60%`) for leg-level modeling.
  - Its `clean_iem` and `add_flags` functions are imported directly by `EDA/leg_level/scripts/attach_weather.py` so both stages share identical weather definitions.
- **Role in the project:** Acts as the shared meteorological data and feature-cleaning layer feeding both `aircraft_day` and `leg_level`.

*(See [weather.md](weather/weather.md) for the per-file inventory.)*

---

## 3. `EDA/leg_level/` — Leakage-Free Leg Modeling & Final Dataset (Plan B)

**Why this folder exists:** To remove whole-day contamination by construction and align weather strictly with each flight leg's scheduled departure and arrival UTC times.

- **How the dataset was built (`check_leg_yield.py`, `rebuild_leg_level.py`, `attach_weather.py`):**
  - Cleaned **166,958,921** BTS legs (`1995–2026`, `leg_clean_waterfall.csv`) and matched NTSB events using the composite key `(ev_id, tail_norm)` so both Part 121 aircraft in two-aircraft events are retained separately (`658` positives across `629` unique `ev_id`s: `304` Tier A, `94` Tier B, `260` Tier C, plus `32,900` `50:1` negatives in `leg_sample_nowx.csv.gz`).
  - Attached `39` point-in-time weather columns within a `90min` tolerance (`wo_dep_*` backward at `Origin @ dep_utc`, `wd_dep_*` backward at `Dest @ dep_utc`, `wd_arr_*` nearest at `Dest @ arr_utc`) with `0` QC errors and `99.30%–99.54%` 3-block coverage (`leg_level_all.csv.gz`, copied to root `dataset_main.csv`).
- **What its modeling logic proved (`baseline_legs.py`):**
  - **Bias detection in `leg_index_in_day`:** Including `leg_index_in_day` (`S_full` `0.6274` GBM) inflates all-row AUC because Tier B/C `only_leg` fallback matching over-selects first-leg-of-day rows (`46.8%` Tier B, `48.5%` Tier C vs `24.0%` negatives), whereas on route-verified Tier A rows `S_full` (`0.6401`) does not beat `S_core` (`0.6431`).
  - **Schedule baseline (`S_core`, 6 cols):** Achieves 32-year LOYO `ROC-AUC 0.5710` (`95% CI: 0.5491–0.5931`) logistic (`0.6431` on Tier A), driven by stage length (`log_distance_mi`), time of day (`dep_hour_sin` / `dep_hour_cos`), and seasonality.
  - **Weather adds statistically significant lift:** Adding weather raises LOYO `ROC-AUC` to **`0.5834`** (`SW_dep`, `delta = +0.0123`, `[-0.0004, +0.0249]`) and **`0.5896`** (`SW_arr`, `delta = +0.0186`, `95% CI: +0.0045 to +0.0338` logistic; `+0.0174`, `95% CI: +0.0027 to +0.0320` GBM), reaching **`0.6661`** (`delta = +0.0230`, `95% CI: +0.0073 to +0.0410`) on Tier A events. Within-year permutation tests confirm `p = 0.0050` for both `SW_dep` and `SW_arr` (`p = 0.0100` for `W_wind_only`).
  - **Destination weather dominates:** Standardized logistic coefficients show destination wind and flight category (`wd_arr_flight_cat +0.168`, `wd_arr_wind_eff +0.111`, `wd_dep_wind_eff +0.135`, `wd_dep_flight_cat +0.100`) carry larger weights than origin weather (`wo_dep_*`).
- **Role in the project:** Produces the final leakage-free analytical dataset (`leg_level_all.csv.gz` / `dataset_main.csv`) and establishes the benchmark schedule + point-in-time weather signal.

*(See [leg_level.md](leg_level/leg_level.md) for the per-file inventory.)*
