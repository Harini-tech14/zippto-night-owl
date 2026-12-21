"""Zippto Night Owl - reproducible data-cleaning pipeline.

Reads the raw files in data/raw/, applies every documented cleaning step,
and writes cleaned tables to data/processed/.

Cleaning steps (all logged to cleaning_log for the data-quality report):
  1. Timestamps: rows from source_system='legacy_pos' are UTC (ISO 'Z');
     rows from 'app' are already IST (naive). Convert everything to IST.
  2. City spellings: normalise the 13 observed variants to 4 canonical cities.
  3. Duplicates: the same order_id is ingested by both source systems
     (and a few same-source re-ingests). After normalisation the rows are
     identical, so we keep one row per order_id.
  4. Test orders: drop is_test == True rows entirely.
  5. Types: cast numerics, flag night (00:00-04:00 IST), hour, week, period.

Outputs:
  data/processed/orders_clean.parquet  - one row per order_id (all statuses,
                                         non-test), timestamps in IST.
  data/processed/cleaning_log.json     - counts for the DQ report.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

IST = "Asia/Kolkata"
LAUNCH_IST = pd.Timestamp("2026-09-28 00:00:00", tz=IST)  # night launch
WEEK0_IST = pd.Timestamp("2026-08-03 00:00:00", tz=IST)    # first data day

CITY_MAP = {
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bengaluru ": "Bengaluru",
    "bangalore": "Bengaluru", "blr": "Bengaluru",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyderabad ": "Hyderabad", "hyd": "Hyderabad",
}


def clean_orders() -> tuple[pd.DataFrame, dict]:
    log = {}
    df = pd.read_csv(RAW / "orders.csv", dtype=str, keep_default_na=False)
    log["raw_rows"] = len(df)

    # --- 1. timestamps -> IST -------------------------------------------------
    is_utc = df["created_at"].str.endswith("Z")
    log["rows_utc_timestamp"] = int(is_utc.sum())
    log["rows_ist_timestamp"] = int((~is_utc).sum())

    ts_utc = pd.to_datetime(df.loc[is_utc, "created_at"], utc=True).dt.tz_convert(IST)
    ts_ist = pd.to_datetime(df.loc[~is_utc, "created_at"]).dt.tz_localize(IST)
    df["created_at_ist"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, Asia/Kolkata]")
    df.loc[is_utc, "created_at_ist"] = ts_utc
    df.loc[~is_utc, "created_at_ist"] = ts_ist

    # --- 2. city normalisation ------------------------------------------------
    df["city_raw"] = df["city"]
    df["city"] = df["city"].str.strip().str.lower().map(CITY_MAP).fillna(
        df["city"].str.strip().str.title()
    )
    unmapped = sorted(set(df["city_raw"].str.strip().str.lower()) - set(CITY_MAP) -
                      {"mumbai", "bengaluru", "gurugram", "hyderabad"})
    log["unmapped_city_values"] = unmapped

    # --- 3. types ----------------------------------------------------------------
    for c in ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["is_test"] = df["is_test"].str.lower().eq("true")
    df["is_refund_row"] = df["status"].eq("REFUNDED")
    df["order_key"] = df["order_id"].str.replace("-R", "", regex=False)

    # --- 4. drop test orders ------------------------------------------------------
    log["test_rows_removed"] = int(df["is_test"].sum())
    df = df[~df["is_test"]].copy()

    # --- 5. de-duplicate -----------------------------------------------------------
    log["rows_before_dedupe"] = len(df)
    n_exact = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # After timestamp+city normalisation, remaining same-order_id rows should be
    # identical on every business column. Verify, then keep first per order_id.
    value_cols = [c for c in df.columns
                  if c not in {"order_id", "source_system", "created_at", "city_raw",
                               "created_at_ist"}]
    conflicts = (df.groupby("order_id")[value_cols].nunique().gt(1).any(axis=1)).sum()
    log["same_order_id_conflicting_rows_groups"] = int(conflicts)
    dup_rows = int(df.duplicated("order_id", keep=False).sum())
    log["duplicate_order_ids"] = int(dup_rows // 2) if dup_rows else 0
    before = len(df)
    df = df.drop_duplicates("order_id", keep="first").reset_index(drop=True)
    log["duplicate_order_rows_removed"] = before - len(df)
    log["duplicate_order_ids"] = int(dup_rows // 2) if dup_rows else 0
    log["exact_duplicate_rows_removed"] = n_exact

    # --- 6. derived flags -------------------------------------------------------------
    hour = df["created_at_ist"].dt.hour
    df["hour_ist"] = hour
    df["is_night"] = (hour >= 0) & (hour < 4)  # 00:00-04:00 IST
    df["period"] = np.where(df["created_at_ist"] >= LAUNCH_IST,
                            "since_launch", "pre_launch")
    df["order_date"] = df["created_at_ist"].dt.date
    df["week"] = ((df["created_at_ist"] - WEEK0_IST).dt.days // 7) + 1

    log["rows_after_cleaning"] = len(df)
    log["delivered_orders"] = int((df["status"] == "DELIVERED").sum())
    log["refund_rows"] = int(df["is_refund_row"].sum())
    log["cancelled_rows"] = int((df["status"] == "CANCELLED").sum())

    return df, log


def main():
    orders, log = clean_orders()
    orders.to_parquet(OUT / "orders_clean.parquet", index=False)

    for name, fname in [("customers", "customers.csv"), ("stores", "stores.csv"),
                        ("riders", "riders.csv"),
                        ("experiment_assignment", "experiment_assignment.csv"),
                        ("cost_rider_by_hour", "cost_rider_by_hour.csv")]:
        pd.read_csv(RAW / fname).to_parquet(OUT / f"{name}.parquet", index=False)

    with open(RAW / "cost_sheet.json") as f:
        costs = json.load(f)
    with open(OUT / "costs.json", "w") as f:
        json.dump(costs, f, indent=2)

    with open(OUT / "cleaning_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
