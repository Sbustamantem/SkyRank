#!/usr/bin/env python3
"""
rebuild_aircraft_day.py
=======================
Rebuild the NTSB × BTS matched dataset at the **aircraft-day** level across
all available BTS years (e.g. 1995 through latest).

Paths are resolved relative to the folder that holds this script
(`BASE = Path(__file__).resolve().parent`), expecting:
  - `<BASE>/safe_flights/bts_ontime/<year>/*.zip`   (may be a junction to D:\\Dataset_Origin\\safe_flights)
  - `<BASE>/crash_incident/ntsb/ntsb_part121_schd_us_*.csv`
  - `<BASE>/aircraft_day/`                           (outputs written here)

Design
------
  - Supports both BTS TranStats PREZIP columns (2000-present) and
    DL_SelectFields.aspx columns (1995-1999).
  - One row per (tail_norm, FlightDate) in the BTS data.
  - label = 1 if an NTSB Part-121 event matched that tail+date, else 0.
  - route_matched = True if the NTSB-recorded dprt+dest appears as a
    BTS leg on that aircraft-day.
  - Excluded carrier-years (unusable tail codes) are removed from both
    positives and negatives before any downstream use.
  - For partial years (e.g. latest year), NTSB events are clipped to the
    year's BTS [min FlightDate, max FlightDate] window.
  - Negatives are sampled at ~50 × positives, stratified by carrier to
    mirror the positive carrier distribution.
  - Only scheduled BTS fields (plus diagnostic n_cancelled / n_diverted)
    are retained; actual departure/arrival/delay/taxi fields are excluded.

Outputs (in <BASE>/aircraft_day/)
  aircraft_day_<year>.csv.gz        per-year labelled + sampled dataset
  aircraft_day_all.csv.gz           all years concatenated
  carrier_mapping_audit.csv         NTSB oper_name → BTS carrier mapping check
  class_counts_per_year.csv         positives / negatives / totals per year
  excluded_carrier_years.csv        carrier-years dropped and reason
"""

import argparse
import gc
import re
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ───────────────────────────────────────────── paths ─────────────────────────
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
NTSB_DIR = ROOT / "crash_incident" / "ntsb"
BTS_DIR = ROOT / "safe_flights" / "bts_ontime"
OUT_DIR = BASE.parent / "csv"

# ─────────────────────────────────────────── constants ───────────────────────
NEG_PER_POS = 50
MIN_FAA_FRAC = 0.50   # auto-exclude carrier-year if valid >=5-char FAA tail% < this
RANDOM_STATE = 42

# Explicitly excluded (carrier, year) pairs — known unusable/truncated tail codes
# (auto-detection below also drops any carrier-year with < 50% valid >=5-char FAA tails)
EXCL_EXPLICIT = {
    ("AA", 2000), ("AA", 2005), ("AA", 2010), ("AA", 2016), ("AA", 2019),
    ("9E", 2010),
    ("G4", 2019),
    ("WN", 2000),
}

# Map both PREZIP and DL_SelectFields.aspx BTS column names → canonical names
BTS_COL_ALIASES = {
    # Canonical / PREZIP names
    "FlightDate": "FlightDate",
    "IATA_CODE_Reporting_Airline": "IATA_CODE_Reporting_Airline",
    "Reporting_Airline": "Reporting_Airline",
    "UniqueCarrier": "UniqueCarrier",
    "Tail_Number": "Tail_Number",
    "TailNum": "Tail_Number",
    "Origin": "Origin",
    "OriginState": "OriginState",
    "Dest": "Dest",
    "DestState": "DestState",
    "DayOfWeek": "DayOfWeek",
    "CRSDepTime": "CRSDepTime",
    "CRSArrTime": "CRSArrTime",
    "CRSElapsedTime": "CRSElapsedTime",
    "Distance": "Distance",
    "Cancelled": "Cancelled",
    "Diverted": "Diverted",
    # DL_SelectFields.aspx names (used for 1995-1999)
    "FL_DATE": "FlightDate",
    "OP_UNIQUE_CARRIER": "IATA_CODE_Reporting_Airline",
    "OP_CARRIER": "Reporting_Airline",
    "TAIL_NUM": "Tail_Number",
    "ORIGIN": "Origin",
    "ORIGIN_STATE_ABR": "OriginState",
    "DEST": "Dest",
    "DEST_STATE_ABR": "DestState",
    "DAY_OF_WEEK": "DayOfWeek",
    "CRS_DEP_TIME": "CRSDepTime",
    "CRS_ARR_TIME": "CRSArrTime",
    "CRS_ELAPSED_TIME": "CRSElapsedTime",
    "DISTANCE": "Distance",
    "CANCELLED": "Cancelled",
    "DIVERTED": "Diverted",
}

# NTSB oper_name substrings → BTS Reporting_Airline (IATA 2-letter)
# Used for carrier-mapping audit only (the actual join uses tail+date).
OPER_NAME_TO_BTS = {
    "AMERICAN AIRLINES":        "AA",
    "AMERICAN EAGLE":           "MQ",
    "ENVOY":                    "MQ",
    "DELTA":                    "DL",
    "UNITED":                   "UA",
    "SOUTHWEST":                "WN",
    "US AIRWAYS":               "US",
    "USAIR":                    "US",
    "AMERICA WEST":             "HP",
    "CONTINENTAL":              "CO",
    "NORTHWEST":                "NW",
    "TRANS WORLD":              "TW",
    "TWA":                      "TW",
    "ALASKA":                   "AS",
    "HAWAIIAN":                 "HA",
    "JETBLUE":                  "B6",
    "FRONTIER":                 "F9",
    "SPIRIT":                   "NK",
    "ALLEGIANT":                "G4",
    "PINNACLE":                 "9E",
    "ENDEAVOR":                 "9E",
    "SKYWEST":                  "OO",
    "MESA":                     "YV",
    "REPUBLIC":                 "YX",
    "MIDWEST":                  "YX",
    "SHUTTLE AMERICA":          "YX",
    "AIRTRAN":                  "FL",
    "VIRGIN AMERICA":           "VX",
    "GOJET":                    "G7",
    "TRANS STATES":             "AX",
    "COMMUTAIR":                "C5",
    "CHAMPLAIN":                "C5",
    "ALOHA":                    "AQ",
    "EXPRESSJET":               "EV",
    "ATLANTIC SOUTHEAST":       "EV",
    "ASA ":                     "EV",
    "AIR WISCONSIN":            "ZW",
    "PSA AIRLINES":             "OH",
    "COMAIR":                   "OH",
    "HORIZON":                  "QX",
    "ERA AVIATION":             "7H",
    "GREAT PLAINS":             "MQ",
    "CHAUTAUQUA":               "RP",
    "MESABA":                   "XJ",
    "PIEDMONT":                 "PT",
    "SUN COUNTRY":              "SY",
    "SILVER AIRWAYS":           "3M",
    "BREEZE":                   "MX",
    "AVELO":                    "XP",
    "AMERICAN TRANS AIR":       "TZ",
    "ATA AIRLINES":             "TZ",
    "INDEPENDENCE AIR":         "DH",
    "ATLANTIC COAST":           "DH",
}

BTS_NAMES = {
    "AA": "American Airlines",          "MQ": "Envoy / American Eagle",
    "DL": "Delta Air Lines",            "UA": "United Air Lines",
    "WN": "Southwest Airlines",         "US": "US Airways",
    "HP": "America West",               "CO": "Continental Airlines",
    "NW": "Northwest Airlines",         "TW": "Trans World Airlines",
    "AS": "Alaska Airlines",            "HA": "Hawaiian Airlines",
    "B6": "JetBlue Airways",            "F9": "Frontier Airlines",
    "NK": "Spirit Airlines",            "G4": "Allegiant Air",
    "9E": "Endeavor / Pinnacle",        "OO": "SkyWest Airlines",
    "YV": "Mesa Airlines",              "YX": "Republic / Midwest",
    "FL": "AirTran Airways",            "VX": "Virgin America",
    "G7": "GoJet Airlines",             "AQ": "Aloha Airlines",
    "AX": "Trans States Airlines",      "C5": "CommutAir",
    "KH": "Aloha Air Cargo",            "EV": "ExpressJet / ASA",
    "ZW": "Air Wisconsin",              "OH": "PSA / Comair",
    "QX": "Horizon Air",                "7H": "Era Aviation",
    "RP": "Chautauqua Airlines",        "XJ": "Mesaba Airlines",
    "PT": "Piedmont Airlines",          "SY": "Sun Country Airlines",
    "3M": "Silver Airways",             "MX": "Breeze Airways",
    "XP": "Avelo Airlines",             "TZ": "ATA Airlines",
    "DH": "Independence Air / ACA",
}

FAA_RE = re.compile(r"^N\d{1,5}[A-Z]{0,2}$", re.IGNORECASE)


# ──────────────────────────────────────── helpers ────────────────────────────
def find_default_ntsb_csv(ntsb_dir: Path = NTSB_DIR) -> Path:
    """Pick the most complete filtered NTSB CSV available in crash_incident/ntsb/."""
    candidates = [
        ntsb_dir / "ntsb_part121_schd_us_1995_latest.csv",
        ntsb_dir / "ntsb_part121_schd_us_1995_2026.csv",
        ntsb_dir / "ntsb_part121_schd_us_1995_2025.csv",
        ntsb_dir / "ntsb_part121_schd_us_1995_2019.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    found = sorted(ntsb_dir.glob("ntsb_part121_schd_us*.csv"))
    if found:
        return found[-1]
    return candidates[0]


def discover_bts_years(bts_dir: Path) -> list[int]:
    """Return sorted list of 4-digit year folders in bts_dir that contain .zip files."""
    if not bts_dir.exists():
        raise FileNotFoundError(f"BTS directory not found: {bts_dir}")
    years = []
    for d in sorted(bts_dir.iterdir()):
        if d.is_dir() and d.name.isdigit() and len(d.name) == 4:
            if any(d.glob("*.zip")):
                years.append(int(d.name))
    return years


def is_faa_tail(t) -> bool:
    """Return True iff t is a plausible US FAA N-number."""
    if not isinstance(t, str):
        return False
    t = t.strip().upper()
    if len(t) < 3 or t in {"UNKNOW", "UNKNOWN", "NONE", "NULL", ""}:
        return False
    return bool(FAA_RE.match(t))


def norm_tail(t) -> str:
    return t.strip().upper() if isinstance(t, str) else ""


ICAO_TO_IATA = {
    "PHOG": "OGG", "PHNL": "HNL", "PHKO": "KOA", "PHJH": "JHM",
    "PHLI": "LIH", "PHMK": "MKK", "PHMU": "MUE",
    "PAJN": "JNU", "PANC": "ANC", "PAFA": "FAI", "PADQ": "ADQ",
    "PAKN": "AKN", "PAOT": "OTZ", "PABE": "BET", "PAOM": "OME",
    "TJSJ": "SJU", "TJBQ": "BQN", "TNCM": "SXM",
}


def norm_apt(a) -> str:
    """ICAO → IATA; strip trailing slash; strip leading K from US codes."""
    if not isinstance(a, str):
        return ""
    a = a.strip().upper().rstrip("/")
    if a in ICAO_TO_IATA:
        return ICAO_TO_IATA[a]
    if len(a) == 4 and a.startswith("K"):
        return a[1:]
    return a


def map_oper_to_bts(oper_name: str) -> str:
    """Map NTSB oper_name to BTS Reporting_Airline via substring matching."""
    n = str(oper_name).upper()
    for substr, code in OPER_NAME_TO_BTS.items():
        if substr.upper() in n:
            return code
    return ""


# ──────────────────────────────────────── BTS loader ─────────────────────────
def load_bts_year(year: int, bts_dir: Path = BTS_DIR) -> pd.DataFrame:
    """
    Load all monthly BTS zip files for a year, normalizing both PREZIP and
    DL_SelectFields column schemas to canonical column names.
    """
    year_dir = bts_dir / str(year)
    zips = sorted(year_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No BTS zips in {year_dir}")

    frames = []
    for zpath in zips:
        with zipfile.ZipFile(zpath) as zf:
            csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            # latin-1: some BTS files (e.g. 2001) contain non-UTF-8 bytes in text fields
            with zf.open(csv_name) as f:
                raw_cols = pd.read_csv(f, nrows=0, encoding="latin-1").columns.tolist()

            use_cols = [c for c in raw_cols if c in BTS_COL_ALIASES]
            with zf.open(csv_name) as f:
                chunk = pd.read_csv(f, usecols=use_cols, dtype=str, low_memory=False,
                                    encoding="latin-1")
            chunk = chunk.rename(columns={c: BTS_COL_ALIASES[c] for c in chunk.columns})
            # Drop duplicate columns if both alias and canonical appeared
            chunk = chunk.loc[:, ~chunk.columns.duplicated()]
            frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)

    # Canonical carrier column → "carrier"
    if "IATA_CODE_Reporting_Airline" in df.columns:
        df["carrier"] = df["IATA_CODE_Reporting_Airline"].fillna("").str.strip()
    elif "Reporting_Airline" in df.columns:
        df["carrier"] = df["Reporting_Airline"].fillna("").str.strip()
    elif "UniqueCarrier" in df.columns:
        df["carrier"] = df["UniqueCarrier"].fillna("").str.strip()
    else:
        raise ValueError(f"No carrier column found in {year} BTS data")

    # Normalize
    df["FlightDate"] = pd.to_datetime(df["FlightDate"], format="mixed", errors="coerce")
    df["tail_norm"] = df["Tail_Number"].apply(norm_tail)
    df["faa_valid"] = df["tail_norm"].apply(is_faa_tail)
    df["Origin"] = df["Origin"].fillna("").str.strip().str.upper()
    df["Dest"] = df["Dest"].fillna("").str.strip().str.upper()
    for col in ["CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance", "DayOfWeek", "Cancelled", "Diverted"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"  {year}: {len(df):,} BTS rows, {len(zips)} zips "
          f"({df['FlightDate'].min().strftime('%Y-%m-%d')} .. {df['FlightDate'].max().strftime('%Y-%m-%d')})")
    return df


# ──────────────────────────── carrier-year exclusion ─────────────────────────
def get_excluded_carriers(df: pd.DataFrame, year: int) -> dict:
    """
    Returns {carrier: reason} for carrier-years to exclude.
    Combines explicit list + auto-detect (valid >=5-char FAA tail% < MIN_FAA_FRAC).
    """
    excl = {}
    for carrier, yr in EXCL_EXPLICIT:
        if yr == year:
            excl[carrier] = "explicit"

    usable_tail = df["faa_valid"] & (df["tail_norm"].str.len() >= 5)
    cy_stats = (
        df.assign(_usable=usable_tail)
        .groupby("carrier")["_usable"]
        .agg(faa_pct="mean", n_rows="count")
        .reset_index()
    )
    for _, row in cy_stats.iterrows():
        c = row["carrier"]
        if c and row["n_rows"] >= 100 and row["faa_pct"] < MIN_FAA_FRAC:
            if c not in excl:
                excl[c] = f"auto:faa_pct={row['faa_pct']:.2%}"
    return excl


# ──────────────────────────── NTSB loader ────────────────────────────────────
def load_ntsb(ntsb_csv: Path | None = None) -> pd.DataFrame:
    """Load filtered NTSB CSV; normalize key fields."""
    path = ntsb_csv or find_default_ntsb_csv()
    if not path.exists():
        raise FileNotFoundError(f"NTSB CSV not found: {path}")
    print(f"  Using NTSB file: {path}")
    ntsb = pd.read_csv(path, dtype=str, low_memory=False)
    ntsb["ev_date"] = pd.to_datetime(ntsb["ev_date"], format="mixed", errors="coerce")
    ntsb["ev_year"] = ntsb["ev_date"].dt.year.astype("Int64")
    for col in ["regis_no", "dprt_apt_id", "dest_apt_id", "oper_name"]:
        ntsb[col] = ntsb[col].fillna("").astype(str).str.strip()
    ntsb["tail_norm"] = ntsb["regis_no"].apply(norm_tail)
    ntsb["dprt_norm"] = ntsb["dprt_apt_id"].apply(norm_apt)
    ntsb["dest_norm"] = ntsb["dest_apt_id"].apply(norm_apt)
    ntsb["bts_carrier"] = ntsb["oper_name"].apply(map_oper_to_bts)
    return ntsb


# ──────────────────────── aircraft-day aggregation ───────────────────────────
def build_aircraft_day(bts: pd.DataFrame) -> pd.DataFrame:
    """
    Group BTS rows by (tail_norm, FlightDate); produce one row per aircraft-day
    with scheduled features (plus n_cancelled / n_diverted diagnostics).
    """
    t0 = time.time()
    bts_s = bts.sort_values(["tail_norm", "FlightDate", "CRSDepTime"],
                            na_position="last").reset_index(drop=True)

    gk = ["tail_norm", "FlightDate"]

    agg_kwargs = dict(
        first_dest=("Dest", "first"),
        first_distance=("Distance", "first"),
        first_crs_elapsed=("CRSElapsedTime", "first"),
        first_crs_arr=("CRSArrTime", "first"),
        n_cancelled=("Cancelled", "sum"),
        n_diverted=("Diverted", "sum"),
        carrier=("carrier", "first"),
        n_legs=("Origin", "count"),
        total_distance=("Distance", "sum"),
        mean_distance=("Distance", "mean"),
        max_distance=("Distance", "max"),
        min_crs_dep=("CRSDepTime", "first"),
        max_crs_arr=("CRSArrTime", "last"),
        first_origin=("Origin", "first"),
        last_dest=("Dest", "last"),
    )
    if "CRSElapsedTime" in bts_s.columns:
        agg_kwargs["mean_crs_elapsed"] = ("CRSElapsedTime", "mean")

    num = bts_s.groupby(gk).agg(**agg_kwargs).reset_index()

    num["has_longhaul"] = (num["max_distance"] > 1000).astype(int)
    num["month"] = num["FlightDate"].dt.month
    num["day_of_week"] = num["FlightDate"].dt.dayofweek + 1   # 1=Mon … 7=Sun
    num["year"] = num["FlightDate"].dt.year

    apts = pd.concat([
        bts_s[gk + ["Origin"]].rename(columns={"Origin": "apt"}),
        bts_s[gk + ["Dest"]].rename(columns={"Dest": "apt"}),
    ], ignore_index=True)
    apts = apts[apts["apt"] != ""]
    apt_agg = (
        apts.groupby(gk)["apt"]
        .agg(lambda x: ",".join(sorted(set(x))))
        .rename("airports_visited")
        .reset_index()
    )
    n_uniq = (
        apts.groupby(gk)["apt"]
        .nunique()
        .rename("n_unique_airports")
        .reset_index()
    )

    result = num.merge(apt_agg, on=gk, how="left").merge(n_uniq, on=gk, how="left")
    print(f"    aircraft-day rows: {len(result):,}  ({time.time()-t0:.1f}s)")
    return result


# ──────────────────── build route lookup set ─────────────────────────────────
def build_route_lookup(bts: pd.DataFrame) -> set:
    """Return set of (tail_norm, date, origin, dest) for every BTS leg."""
    sub = bts[bts["Origin"].ne("") & bts["Dest"].ne("") & bts["tail_norm"].ne("")]
    dates = sub["FlightDate"].dt.normalize()
    return set(zip(sub["tail_norm"], dates, sub["Origin"], sub["Dest"]))


# ──────────────────────────────── labelling ──────────────────────────────────
def label_aircraft_days(
    ac_day: pd.DataFrame,
    ntsb_yr: pd.DataFrame,
    route_lookup: set,
) -> pd.DataFrame:
    """Set label=1 and route_matched on aircraft-day rows that match NTSB events."""
    ac_day = ac_day.copy()
    ac_day["label"] = 0
    ac_day["route_matched"] = False
    ac_day["ev_id"] = ""
    ac_day["ev_highest_injury"] = ""

    ac_dates = ac_day["FlightDate"].dt.normalize()

    for _, ev in ntsb_yr.iterrows():
        tail = ev["tail_norm"]
        edate = ev["ev_date"]
        if not tail or not is_faa_tail(tail) or pd.isna(edate):
            continue
        edate_norm = pd.Timestamp(edate).normalize()

        mask = (ac_day["tail_norm"] == tail) & (ac_dates == edate_norm)
        if not mask.any():
            continue

        ac_day.loc[mask, "label"] = 1
        ac_day.loc[mask, "ev_id"] = str(ev.get("ev_id", ""))
        ac_day.loc[mask, "ev_highest_injury"] = str(ev.get("ev_highest_injury", ""))

        dprt = ev.get("dprt_norm", "")
        dest = ev.get("dest_norm", "")
        if dprt and dest:
            rkey = (tail, edate_norm, dprt, dest)
            if rkey in route_lookup:
                ac_day.loc[mask, "route_matched"] = True

    return ac_day


# ──────────────────────────── neg sampling ───────────────────────────────────
def sample_negatives(
    neg_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    neg_per_pos: int = 50,
    rng: int = 42,
) -> pd.DataFrame:
    """
    Sample neg_per_pos negatives per positive, stratified by carrier to
    mirror the positive carrier distribution within each year.
    """
    if len(pos_df) == 0:
        return pd.DataFrame(columns=neg_df.columns)

    total_neg_target = len(pos_df) * neg_per_pos
    pos_carrier_counts = pos_df["carrier"].value_counts()
    carrier_fractions = pos_carrier_counts / len(pos_df)
    neg_targets = (carrier_fractions * total_neg_target).round().astype(int)

    sampled_indices: set = set()
    frames = []
    for carrier, target in neg_targets.items():
        pool = neg_df[(neg_df["carrier"] == carrier) &
                      (~neg_df.index.isin(sampled_indices))]
        n = min(int(target), len(pool))
        if n > 0:
            s = pool.sample(n=n, random_state=rng)
            frames.append(s)
            sampled_indices.update(s.index)

    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=neg_df.columns)

    shortfall = total_neg_target - len(result)
    if shortfall > 0:
        remaining = neg_df[~neg_df.index.isin(sampled_indices)]
        n_extra = min(int(shortfall), len(remaining))
        if n_extra > 0:
            extra = remaining.sample(n=n_extra, random_state=rng + 1)
            result = pd.concat([result, extra], ignore_index=True)

    return result


# ──────────────────────── carrier-mapping audit ──────────────────────────────
def audit_carrier_mapping(
    ntsb: pd.DataFrame,
    bts_carriers_by_year: dict[int, set],
    years: list[int],
) -> pd.DataFrame:
    """Map NTSB oper_name → BTS carrier and check presence in that year's BTS data."""
    rows = []
    for year in years:
        ntsb_yr = ntsb[ntsb["ev_year"] == year]
        bts_set = bts_carriers_by_year.get(year, set())
        for _, ev in ntsb_yr.iterrows():
            mapped = ev.get("bts_carrier", "")
            in_bts = (mapped in bts_set) if mapped else False
            status = "OK" if in_bts else ("no_mapping" if not mapped else "code_absent_from_bts")
            rows.append({
                "year": year,
                "ev_id": ev.get("ev_id", ""),
                "oper_name": ev.get("oper_name", ""),
                "bts_code": mapped,
                "bts_name": BTS_NAMES.get(mapped, ""),
                "in_bts_data": in_bts,
                "status": status,
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────── main ────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Rebuild aircraft-day dataset across available BTS years.")
    ap.add_argument("--bts-dir", default=str(BTS_DIR), help="BTS root folder (default: relative safe_flights/bts_ontime)")
    ap.add_argument("--ntsb-csv", default="", help="Filtered NTSB CSV (default: auto-detect under crash_incident/ntsb/)")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="Output folder (default: relative aircraft_day/)")
    ap.add_argument("--years", nargs="+", type=int, help="Explicit years to process")
    ap.add_argument("--min-year", type=int, default=1995)
    ap.add_argument("--max-year", type=int, default=2030)
    args = ap.parse_args()

    bts_dir = Path(args.bts_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ntsb_csv = Path(args.ntsb_csv) if args.ntsb_csv else find_default_ntsb_csv()

    years = sorted(set(args.years)) if args.years else [
        y for y in discover_bts_years(bts_dir) if args.min_year <= y <= args.max_year
    ]
    if not years:
        raise SystemExit(f"No BTS year directories with .zip files found in {bts_dir}")

    print("=" * 60)
    print("Aircraft-day dataset rebuild")
    print("=" * 60)
    print(f"Years ({len(years)}): {years[0]}..{years[-1]} -> {years}")

    print("\nLoading NTSB …")
    ntsb = load_ntsb(ntsb_csv)
    ntsb_sub = ntsb[ntsb["ev_year"].isin(years)].copy()
    print(f"  {len(ntsb_sub)} NTSB events across years {years[0]}..{years[-1]}")

    bts_carriers_by_year: dict[int, set] = {}
    all_excl_rows = []
    year_count_rows = []
    year_frames = []

    for year in years:
        print(f"\n{'─'*50}  {year}  {'─'*10}")

        bts = load_bts_year(year, bts_dir)
        bts_min = bts["FlightDate"].min()
        bts_max = bts["FlightDate"].max()
        canc = bts["Cancelled"] == 1
        print(f"  Cancelled rows: {int(canc.sum()):,} ({canc.mean():.2%} of flights)")
        bts_carriers_by_year[year] = set(bts["carrier"].dropna().unique())

        excl_map = get_excluded_carriers(bts, year)
        print(f"  Excluded carriers: {sorted(excl_map.keys())}")
        for c, reason in excl_map.items():
            all_excl_rows.append({"year": year, "carrier": c, "reason": reason})

        excl_set = set(excl_map.keys())
        bts_clean = bts[~bts["carrier"].isin(excl_set)].copy()
        bts_clean = bts_clean[bts_clean["faa_valid"] & (bts_clean["tail_norm"].str.len() >= 5)].copy()
        print(f"  BTS rows after exclusion: {len(bts_clean):,} of {len(bts):,}")

        # Clip NTSB events to the BTS date span for this year (handles partial latest year)
        ntsb_yr = ntsb_sub[
            (ntsb_sub["ev_year"] == year) &
            (ntsb_sub["ev_date"] >= bts_min) &
            (ntsb_sub["ev_date"] <= bts_max)
        ].copy()
        ntsb_yr_clean = ntsb_yr[
            ~ntsb_yr["bts_carrier"].isin(excl_set) &
            ntsb_yr["tail_norm"].apply(is_faa_tail)
        ].copy()
        print(f"  NTSB events eligible in BTS date span: {len(ntsb_yr_clean)} (of {len(ntsb_yr)} in span)")

        route_lookup = build_route_lookup(bts_clean)
        ac_day = build_aircraft_day(bts_clean)
        ac_day = label_aircraft_days(ac_day, ntsb_yr_clean, route_lookup)

        pos = ac_day[ac_day["label"] == 1].copy()
        neg = ac_day[ac_day["label"] == 0].copy()
        n_route = int(pos["route_matched"].sum())
        print(f"  Positives: {len(pos)}  (route_matched: {n_route})")
        print(f"  Negatives available: {len(neg):,}")

        neg_sample = sample_negatives(neg, pos, NEG_PER_POS, RANDOM_STATE)
        print(f"  Negatives sampled: {len(neg_sample):,}")

        combined = pd.concat([pos, neg_sample], ignore_index=True)
        combined["year"] = year

        out_path = out_dir / f"aircraft_day_{year}.csv.gz"
        combined.to_csv(out_path, index=False, compression="gzip")
        print(f"  Saved → {out_path.name}")

        year_count_rows.append({
            "year": year,
            "bts_min_date": bts_min.strftime("%Y-%m-%d"),
            "bts_max_date": bts_max.strftime("%Y-%m-%d"),
            "n_positives": len(pos),
            "n_route_matched": n_route,
            "n_negatives_sampled": len(neg_sample),
            "n_negatives_available": len(neg),
            "n_total": len(combined),
            "excl_carriers": ",".join(sorted(excl_set)),
            "ntsb_events_eligible": len(ntsb_yr_clean),
            "ntsb_events_total": len(ntsb_yr),
        })
        year_frames.append(combined)

        del bts, bts_clean, ac_day, pos, neg, neg_sample, route_lookup
        gc.collect()

    print(f"\n{'='*60}")
    print("Carrier-mapping audit")
    audit = audit_carrier_mapping(ntsb_sub, bts_carriers_by_year, years)
    audit.to_csv(out_dir / "carrier_mapping_audit.csv", index=False)
    print("\nStatus summary across years:")
    print(audit.groupby("status")["ev_id"].count().to_string())

    excl_df = pd.DataFrame(all_excl_rows)
    excl_df.to_csv(out_dir / "excluded_carrier_years.csv", index=False)

    counts = pd.DataFrame(year_count_rows)
    counts.to_csv(out_dir / "class_counts_per_year.csv", index=False)
    print(f"\n{'='*60}")
    print("Class counts per year:")
    print(counts.to_string(index=False))

    print("\nCombining all years …")
    all_df = pd.concat(year_frames, ignore_index=True)
    all_path = out_dir / "aircraft_day_all.csv.gz"
    all_df.to_csv(all_path, index=False, compression="gzip")
    print(f"All years: {len(all_df):,} rows ({int(all_df['label'].sum())} positives) → {all_path.name}")

    exclude_meta = {
        "ev_id", "ev_highest_injury", "year", "n_cancelled", "n_diverted",
        "tail_norm", "FlightDate", "label", "route_matched",
    }
    sched_feature_cols = [c for c in all_df.columns if c not in exclude_meta]
    print(f"\nScheduled feature columns ({len(sched_feature_cols)}):")
    print("  " + ", ".join(sched_feature_cols))
    print("\nDone.")


if __name__ == "__main__":
    main()
