#!/usr/bin/env python3
"""
check_aircraft_day.py
Sanity checks for aircraft_day_all.csv.gz (one row per tail + date).

Usage:  python check_aircraft_day.py [path_to_csv_or_csv.gz]
Default input: aircraft_day\aircraft_day_all.csv.gz next to this script.
Prints a report; flags suspicious things with "!!".
"""
import re
import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
CSV_DIR = BASE.parent / "csv"
path = sys.argv[1] if len(sys.argv) > 1 else str(CSV_DIR / "aircraft_day_all.csv.gz")
df = pd.read_csv(path, dtype={"ev_id": str, "tail_norm": str}, parse_dates=["FlightDate"])
df["ev_id"] = df["ev_id"].fillna("")
df["tail_norm"] = df["tail_norm"].fillna("")

def flag(msg):
    print("  !! " + msg)

print(f"Rows: {len(df):,}   columns: {len(df.columns)}")

# 1. Class counts
print("\n1) Class counts per year (label 1 = event)")
print(pd.crosstab(df["year"], df["label"]).to_string())
if "route_matched" in df.columns:
    print("route_matched among positives:",
          int(df.loc[df.label == 1, "route_matched"].sum()), "of", int((df.label == 1).sum()))

# 2. Tail quality
print("\n2) Tail quality")
faa = re.compile(r"^N\d{1,5}[A-Z]{0,2}$")
bad = ~df["tail_norm"].apply(lambda t: bool(faa.match(t)))
short = df["tail_norm"].str.len() < 5
print(f"  non-FAA-pattern tails: {int(bad.sum())}   tails shorter than 5 chars: {int(short.sum())}")
if bad.any():
    flag("Rows with blank/placeholder tails exist: filter faa_valid BEFORE grouping.")
    print(df.loc[bad, "tail_norm"].value_counts().head(5).to_string())
if short.any():
    flag("Very short tails may merge different aircraft (truncated codes).")

# 3. Legs per aircraft-day (giant groups = grouping bug)
print("\n3) n_legs by label")
print(df.groupby("label")["n_legs"].describe().round(2).to_string())
big = df[df["n_legs"] > 12]
if len(big):
    flag(f"{len(big)} rows have n_legs > 12 (likely merged aircraft). Max = {int(df.n_legs.max())}")
    print(big[["tail_norm", "FlightDate", "carrier", "n_legs", "label"]].head(5).to_string(index=False))

# 4. Duplicates
dups = df.duplicated(["tail_norm", "FlightDate"]).sum()
print(f"\n4) Duplicate (tail, date) rows: {dups}")
if dups:
    flag("Duplicate aircraft-days present.")

# 5. Label bookkeeping
print("\n5) Label bookkeeping")
neg_with_ev = ((df.label == 0) & (df.ev_id != "")).sum()
pos_no_ev = ((df.label == 1) & (df.ev_id == "")).sum()
print(f"  negatives with an ev_id: {neg_with_ev}   positives without ev_id: {pos_no_ev}")
if neg_with_ev or pos_no_ev:
    flag("Label and ev_id disagree.")

# 6. Carrier mix: positives vs negatives
print("\n6) Carrier share (%), positives vs negatives (top 8)")
mix = pd.concat([
    df[df.label == 1]["carrier"].value_counts(normalize=True).mul(100).rename("pos_%"),
    df[df.label == 0]["carrier"].value_counts(normalize=True).mul(100).rename("neg_%"),
], axis=1).fillna(0).round(1).sort_values("pos_%", ascending=False).head(8)
print(mix.to_string())

# 7. Time fields look like HHMM?
print("\n7) Time fields (HHMM, expect 0-2359)")
for c in ["min_crs_dep", "max_crs_arr"]:
    if c in df.columns:
        out = ((df[c] < 0) | (df[c] > 2359)).sum()
        print(f"  {c}: out of range = {int(out)}, missing = {int(df[c].isna().sum())}")

# 8. Month / weekday by label
print("\n8) Month share (%) by label")
print(pd.crosstab(df["month"], df["label"], normalize="columns").mul(100).round(1).to_string())

# 9. Columns that must NOT be model features
print("\n9) Never use as features:")
leaky = [c for c in ["label", "route_matched", "ev_id", "ev_highest_injury", "tail_norm", "FlightDate", "year"]
         if c in df.columns]
print("  " + ", ".join(leaky))

# 10. Missing values
print("\n10) Missing values (non-zero only)")
miss = df.isna().sum()
print(miss[miss > 0].to_string() if (miss > 0).any() else "  none")
