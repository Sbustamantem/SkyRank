# Weather (`EDA/weather/`)

METAR/ASOS weather feature engineering and raw downloaded station archives (`1995–2026`).

## Scripts (`scripts/`)

- **`build_weather_features.py`**: Cleans IEM METAR observations (`clean_iem`, `add_flags`) and aggregates 36-hour airport weather summaries onto `aircraft_day_all.csv.gz` to produce `aircraft_day_weather.csv.gz` and coverage audits.

## CSV Data (`csv/`)

- **`iem/`** (`6,255` `<STATION>_<YEAR>.csv.gz` files, `18` columns each): Per-station-year IEM METAR/ASOS observations (`station`, `valid`, `tmpf`, `dwpf`, `drct`, `sknt`, `gust`, `vsby`, `skyc1–4`, `skyl1–4`, `wxcodes`, `p01i`) filtered to the 36-hour aircraft-day windows.
- **`iem_legs/`** (`4,989` `<STATION>_<YEAR>.csv.gz` files, `18` columns each): Per-station-year IEM METAR/ASOS observations (`4,969` populated, `20` empty after `--retry-empty`) targeted to the `leg_level` endpoint dates for point-in-time `merge_asof` attachment.
- **`noaa_isd/isd-history.csv`** (`1` file, `11` columns): NOAA Integrated Surface Database station catalog (`USAF`, `WBAN`, `ICAO`, `LAT`, `LON`, etc.) used to resolve airport coordinates to IANA timezones.

*(Download scripts and `weather_download_log.csv` live in root `download/`, which is ignored by git.)*
