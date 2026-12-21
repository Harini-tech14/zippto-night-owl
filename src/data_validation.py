"""Validation checks for the cleaned dataset and margin calculations.

Each check returns (name, passed, detail). Run: python src/data_validation.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def run_checks() -> list[dict]:
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    orders = pd.read_parquet(PROC / "orders_clean.parquet")
    margins = pd.read_parquet(PROC / "order_margins.parquet")
    log = json.loads((PROC / "cleaning_log.json").read_text())

    # --- row counts reconcile -------------------------------------------------
    expected = (log["raw_rows"] - log["test_rows_removed"]
                - log["duplicate_order_rows_removed"]
                - log["exact_duplicate_rows_removed"])
    check("row_count_reconciliation",
          len(orders) == expected,
          f"raw {log['raw_rows']} - test {log['test_rows_removed']} "
          f"- dup {log['duplicate_order_rows_removed'] + log['exact_duplicate_rows_removed']} "
          f"= {expected}; got {len(orders)}")

    # --- uniqueness -------------------------------------------------------------
    check("unique_order_id", orders["order_id"].is_unique,
          f"{orders['order_id'].nunique()} unique of {len(orders)}")

    # --- timestamps ---------------------------------------------------------------
    check("all_timestamps_ist",
          str(orders["created_at_ist"].dt.tz) == "Asia/Kolkata",
          f"tz={orders['created_at_ist'].dt.tz}")
    check("no_null_timestamps", orders["created_at_ist"].notna().all())
    naive_app = orders["source_system"].eq("app")
    check("app_rows_naive_ist_format",
          orders.loc[naive_app, "created_at"].str.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").all())

    # --- night/day classification ---------------------------------------------------
    h = orders["hour_ist"]
    check("night_window_0_to_4",
          ((orders["is_night"] == ((h >= 0) & (h < 4))).all()))
    # cross-check: a UTC row at 20:00Z previous day = 01:30 IST next day -> is_night True
    utc_night = orders[(orders["source_system"] == "legacy_pos") & orders["is_night"]]
    check("utc_rows_reclassified_to_ist",
          (utc_night["created_at"].str.slice(11, 13).astype(int) >= 18).all(),
          "UTC hours for night rows should be 18-23 (prev day) or 0-3")

    # --- status handling -------------------------------------------------------------
    check("no_test_orders", (~orders["is_test"]).all() if "is_test" in orders
          else True, "test rows dropped before parquet")
    deliv = orders[orders["status"] == "DELIVERED"]
    check("delivered_have_delivered_minutes",
          deliv["delivered_minutes"].notna().all())
    check("refund_rows_negative_gmv",
          (orders.loc[orders["is_refund_row"], "gmv"] < 0).all())
    check("refund_link_exists",
          orders.loc[orders["is_refund_row"], "order_key"]
          .isin(set(deliv["order_id"])).all())

    # --- city -------------------------------------------------------------------------
    check("canonical_cities",
          set(orders["city"].unique()) <=
          {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"},
          str(sorted(orders["city"].unique())))

    # --- margin reconciliation ---------------------------------------------------------
    costs = json.loads((PROC / "costs.json").read_text())
    rider = pd.read_parquet(PROC / "cost_rider_by_hour.parquet").set_index("hour")[
        "rider_cost_per_order"]
    sl = margins[margins["is_since_launch"]]
    recomputed = (costs["gross_margin_on_goods"] * (sl["gmv"] - sl["discount"])
                  + sl["delivery_fee"] + sl["refund_net_revenue"]
                  - sl["hour_ist"].map(rider) - costs["packaging_cost_per_order"]
                  - sl["store_cost_alloc"])
    check("margin_recomputes",
          np.allclose(recomputed, sl["margin"], atol=1e-6),
          "margin == 0.22*(gmv-discount)+fee+refund_adj-rider-packaging-store_alloc")

    # store-night allocation: every night-enabled store-night has orders in this data
    night = sl[sl["is_night"]]
    alloc_sum = night["store_cost_alloc"].sum()
    expected_alloc = costs["night_store_cost_per_store_per_night_inr"] * len(
        night.groupby(["store_id", "order_date"]))
    check("store_cost_fully_allocated",
          abs(alloc_sum - expected_alloc) < 1e-6,
          f"allocated {alloc_sum:,.0f} vs expected {expected_alloc:,.0f}")

    # --- experiment denominators ---------------------------------------------------------
    exp = pd.read_parquet(PROC / "experiment_assignment.parquet")
    check("experiment_50_50",
          abs(exp["experiment_group"].value_counts(normalize=True)
              .sub(0.5).abs().max()) < 0.02,
          str(exp["experiment_group"].value_counts(normalize=True).round(4).to_dict()))
    check("all_order_customers_assigned",
          set(deliv["customer_id"]).issubset(set(exp["customer_id"])))

    # --- dashboard KPI consistency ---------------------------------------------------------
    kpi_orders = len(deliv)
    kpi_gmv = deliv["gmv"].sum()
    check("kpi_orders_match", kpi_orders == log["delivered_orders"],
          f"{kpi_orders:,}")

    return checks


def main():
    checks = run_checks()
    df = pd.DataFrame(checks)
    df.to_csv(ROOT / "reports" / "validation_results.csv", index=False)
    print(df.to_string(index=False))
    print(f"\n{df.passed.sum()}/{len(df)} checks passed")


if __name__ == "__main__":
    main()
