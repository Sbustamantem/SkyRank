# Implementation Plan B2: Point-in-Time Weather Attachment (`attach_weather.py`)

**Parent Design:** [implementation_B_leg_level_design.md](file:///C:/Users/ItsAz/OneDrive/Desktop/Universidad/Semestre-9/Analitica_De_Datos/SkyRank/plans/implementation_B_leg_level_design.md) (Steps 6–7)  
**Target Script:** `attach_weather.py` (in repository root, alongside `rebuild_leg_level.py` and `build_weather_features.py`)  
**Written:** 2026-12-04

---

## 1. Purpose & Non-Overwrite Guarantee

`attach_weather.py` joins hourly METAR/ASOS observations from `weather/iem_legs/` onto the pre-weather leg sample (`leg_level/leg_sample_nowx.csv.gz`) at exact departure and arrival timestamps using `pandas.merge_asof`, writing a **new** merged dataset (`leg_level/leg_level_all.csv.gz`) and coverage diagnostics.

### Strict Non-Overwrite Safety Rules
Because downstream evaluation may find weather features less useful than schedule/operational features (or require comparing `nowx` vs `all`), the source file **`leg_level/leg_sample_nowx.csv.gz` (and all other Phase 1 outputs) must never be modified or overwritten**:
1. **Distinct default output path:** Reads `leg_level/leg_sample_nowx.csv.gz` and writes `leg_level/leg_level_all.csv.gz` (plus `leg_level/leg_weather_coverage.csv`).
2. **Explicit path guard:** Before writing any output, assert:
   ```python
   if out_path.resolve() == in_path.resolve():
       raise SystemExit("Refusing to overwrite input file --in with --out.")
   ```
   Also refuse if `--out` targets `leg_sample_nowx*.csv.gz` or `ntsb_leg_matches.csv`.
3. **Read-only on `weather/iem_legs/`:** Never modifies downloaded `.csv.gz` files in `weather/iem_legs/`.

---

## 2. Inputs Verified on Disk

1. **Pre-weather legs (`--in`, default `leg_level/leg_sample_nowx.csv.gz`):**
   - Verified shape: `33,558` rows × `22` columns (`658` positives = `304` Tier A, `94` Tier B, `260` Tier C; `32,900` negatives).
   - `dep_utc` and `arr_utc` parse as `datetime64[us, UTC]` in pandas `3.0.6`.
   - Multi-aircraft NTSB events: `658` positive rows span `629` unique `ev_id`s (`57` rows share an `ev_id` across two distinct `tail_norm`s, e.g. ground/runway collisions), all unique on `(ev_id, tail_norm)`.
2. **Leg-level weather (`--wx-dir`, default `weather/iem_legs`):**
   - Verified `4,989` `.csv.gz` files (`4,969` populated, `20` empty `115`-byte header-only files, `45.24 MB` total).
   - Retried files (e.g., `PBI_2019.csv.gz` fetched via `DJT`) already store `station = "PBI"` matching `Origin`/`Dest`.

---

## 3. Edge Cases & Fixes Identified Before Coding

1. **Pandas 3.0.6 datetime resolution mismatch (`datetime64[us, UTC]` vs `datetime64[s, UTC]` vs `datetime64[ns, UTC]`):**
   - Verified directly: `ATL_1995.csv.gz` parses `valid` as `datetime64[us, UTC]`, while empty header-only files like `AUS_1995.csv.gz` parse as `datetime64[s, UTC]`.
   - Fix: Skip files with `len(raw) == 0` before `clean_iem`, and explicitly cast `dep_utc`, `arr_utc`, and `wx["valid"]` to `datetime64[ns, UTC]` (`.dt.as_unit("ns")` / `pd.to_datetime(..., utc=True).dt.as_unit("ns")`) prior to `pd.merge_asof`.
2. **Cross-year `(station, valid)` duplicates across `iem_legs` files:**
   - Each `<STATION>_<YEAR>.csv.gz` queried `year-01-01` to `(year+1)-01-03` so `Dec 31` + `1 day` windows stay contiguous. Adjacent year files (e.g., `ATL_2018` and `ATL_2019`) can both contain `2019-01-01`/`2019-01-02` observations.
   - Fix: After concatenating all cleaned weather DataFrames into `wx`, deduplicate globally on `["station", "valid"]` keeping the row with the most non-missing weather fields (reusing the same `_n` tie-break pattern as `clean_iem`), then sort by `["valid", "station"]`.
3. **Multi-aircraft NTSB events in `qc_leg_dataset`:**
   - Guide B's draft `qc_leg_dataset` checked `pos["ev_id"].duplicated().any()`, which would falsely fail on the `57` valid two-aircraft rows in `leg_sample_nowx.csv.gz`.
   - Fix: Assert `not pos.duplicated(subset=["ev_id", "tail_norm"]).any()` instead, matching Plan B1's `(ev_id, tail_norm)` key policy.
4. **Missing weather values stay missing (no imputation):**
   - If no observation exists within `90` minutes, the joined weather fields stay `NaN` (modeling pipelines handle median + missing-indicator imputation inside CV folds only).

---

## 4. Pipeline Steps & Feature Specification

### Step 1: Load & Clean Weather (`load_all_weather(wx_dir)`)
1. Import `clean_iem` and `add_flags` directly from `build_weather_features.py` (no duplicated cleaning logic).
2. Iterate `sorted(wx_dir.glob("*.csv.gz"))`:
   - Read CSV (catching `pd.errors.EmptyDataError`); skip if `len(raw) == 0`.
   - Apply `add_flags(clean_iem(raw))`.
   - Keep only required columns: `["station", "valid"] + WCOLS`.
3. Concatenate all non-empty frames into `wx`.
4. Normalize `wx["station"] = wx["station"].astype(str).str.strip().str.upper()` and cast `wx["valid"] = pd.to_datetime(wx["valid"], utc=True).dt.as_unit("ns")`.
5. Deduplicate globally on `["station", "valid"]` (keeping the row with the highest non-null count across `WCOLS`).

Where:
```python
WCOLS = [
    "vsby", "wind_eff", "gustiness", "ceiling_ft", "tmpf", "dew_spread",
    "ts", "fz", "snow", "rain", "flight_cat", "icing_proxy",
]
```

### Step 2: Three Point-in-Time `merge_asof` Joins (`attach_weather`)
Cast `legs["dep_utc"]` and `legs["arr_utc"]` to `datetime64[ns, UTC]`, then run three `attach_weather` calls with `tol="90min"`:

| Prefix | Airport Key | Leg Timestamp | `direction` | `tolerance` | Forecast-Feasible? | Meaning |
|---|---|---|---|---|---|---|
| `wo_dep_` | `Origin` | `dep_utc` | `"backward"` | `90 min` | **Yes** | Latest origin observation at or before scheduled departure |
| `wd_dep_` | `Dest` | `dep_utc` | `"backward"` | `90 min` | **Yes** *(persistence)* | Latest destination observation at or before scheduled departure |
| `wd_arr_` | `Dest` | `arr_utc` | `"nearest"` | `90 min` | **No** *(diagnostic)* | Nearest destination observation to scheduled arrival |

For each block:
- Compute `<prefix>_obs_age_min = (legs[time_col] - wx["valid"]).dt.total_seconds() / 60.0`.
- For `direction == "backward"`, assert `(m[f"{prefix}_obs_age_min"].dropna() >= -1e-9).all()` to guarantee **zero future weather leakage**.
- Merge all three blocks onto `legs` via `leg_id` (`how="left"`), preserving exact row count (`33,558`) and original `22` columns (`22 + 3 × 13 = 61` columns total).

### Step 3: Quality Checks (`qc_leg_dataset`) & Coverage Report
Run `qc_leg_dataset(final)` verifying:
1. Row count equals input `len(legs)` (`33,558`) and column count equals `61`.
2. Zero duplicate `leg_id`.
3. `dep_utc < arr_utc` on all rows; zero `NaT` in `dep_utc`, `arr_utc`.
4. Zero duplicate `(ev_id, tail_norm)` among `label == 1`; `ev_id == ""` on all `label == 0`.
5. Zero negative legs on any positive `(tail_norm, FlightDate)`.
6. Zero negative `obs_age_min` (`< -1e-9`) in `wo_dep_obs_age_min` and `wd_dep_obs_age_min` (no future weather leakage).

Print and save `leg_level/leg_weather_coverage.csv` showing non-missing share for each block (`wo_dep_`, `wd_dep_`, `wd_arr_`, and all-3-present):
- Overall by `label` (`0` vs `1`) — check for missingness imbalance between classes.
- By `year` × `label` (checking `1995–1999` vs `2000+` eras).
- By `tier` (`A`, `B`, `C`) among positives.
- Also report non-missing share of `wo_dep_wind_eff` and `wd_dep_wind_eff` specifically (since `valid` report might exist with missing wind).

---

## 5. Outputs Produced (in `leg_level/`)

1. **`leg_level/leg_level_all.csv.gz`** — `33,558` rows × `61` columns (`22` original `leg_sample_nowx` columns + `39` weather columns). Source `leg_sample_nowx.csv.gz` remains untouched.
2. **`leg_level/leg_weather_coverage.csv`** — coverage summary across `year`, `label`, and weather block.

---

## 6. Verification Plan

1. Run `python -m py_compile attach_weather.py`.
2. Run `python attach_weather.py` (takes ~30–60s on `4,989` small gzipped weather files).
3. Verify:
   - `leg_sample_nowx.csv.gz` timestamp/hash is **unchanged**.
   - `qc_leg_dataset` passes with `0` problems (`wo_dep_obs_age_min >= 0`, `wd_dep_obs_age_min >= 0`).
   - `leg_level_all.csv.gz` has `(33558, 61)` shape (`658` positives, `32,900` negatives).
   - Inspect `leg_weather_coverage.csv` for any coverage gap by label or year (especially `1995–1999` vs `2000–2026`).
   - Spot-check 2–3 rows manually against raw `weather/iem_legs/*.csv.gz` files to confirm the `merge_asof` timestamps match.
