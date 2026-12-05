# Modeling & Implementation Plans (`Model/plan/`)

Design specifications, pre-registered test protocols, and implementation blueprints that governed the `aircraft_day` and `leg_level` pipelines.

## Plan Files

- **`confirmatory_plan.md`** (`90` lines): Pre-specified confirmatory test protocol written before analyzing the 27 non-pilot years, locking in the `H1` wind hypothesis (`fl_max_wind`), `year x carrier` stratified rank test, sensitivity checks (`S1–S6`), and post-hoc seasonality rules (`confirm_wind.py`).
- **`implementation_A_weather_on_aircraft_day.md`** (`504` lines): Implementation Guide A covering IEM weather cleaning (`clean_iem`), 36-hour aircraft-day feature construction (`build_weather_features.py`), bucket checks, and automated pass/fail gates (`baseline_weather.py`).
- **`implementation_B_leg_level_design.md`** (`522` lines): Master architecture for Plan B, specifying the flight-leg unit, UTC timestamp conversion, tiered NTSB-to-BTS event matching, 90-minute point-in-time weather joins, and leakage-free evaluation.
- **`implementation_B1_rebuild_leg_level.md`** (`158` lines): Step-by-step build plan for `rebuild_leg_level.py` (Guide B Steps 1–4), locking in the `(ev_id, tail_norm)` multi-aircraft policy, `0/0` missing-time filter, timezone resolution, and `50:1` negative sampling.
- **`implementation_B2_attach_weather.md`** (`121` lines): Step-by-step build plan for `attach_weather.py` (Guide B Steps 6–7), defining the non-overwrite guarantee for `leg_sample_nowx.csv.gz` and the three `merge_asof` weather blocks (`wo_dep_*`, `wd_dep_*`, `wd_arr_*`).
