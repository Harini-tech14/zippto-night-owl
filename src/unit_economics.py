"""Unit economics: order-level contribution margin.

Margin build-up (per delivered order):
    net_revenue = 0.22 * (gmv - discount) + delivery_fee          [cost_sheet.json]
    refund_adj  = sum over linked REFUNDED rows of
                  0.22 * refund_gmv   (refund rows have discount=fee=0,
                  gmv already negative -> this term is <= 0)
    margin_ex_store = net_revenue + refund_adj - rider_cost - packaging
    rider_cost      = cost_rider_by_hour[hour_ist]
    packaging       = 7.0 per order
    store_cost      = night store cost, allocated per store-night:
                      2300 INR per night-enabled store per night (00:00-04:00 IST
                      calendar date) since launch, spread evenly over that
                      store-night's orders. Store-nights with zero orders still
                      incur the cost; it is included in total night economics
                      (unallocated_store_cost) so per-order margin is not
                      flattered by empty nights.

Outputs:
  data/processed/order_margins.parquet - one row per delivered order (all weeks)
  data/processed/unit_econ_summary.csv  - margin by period x night/day
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

COSTS = json.loads((PROC / "costs.json").read_text())
GM_MARGIN = COSTS["gross_margin_on_goods"]
PACKAGING = COSTS["packaging_cost_per_order"]
STORE_NIGHT_COST = COSTS["night_store_cost_per_store_per_night_inr"]

HOUR_BANDS = [(0, 4, "Night (00-04)"), (4, 8, "Morning (04-08)"),
              (8, 17, "Day (08-17)"), (17, 21, "Evening (17-21)"),
              (21, 24, "Late (21-24)")]


def hour_band(h: int) -> str:
    for lo, hi, name in HOUR_BANDS:
        if lo <= h < hi:
            return name
    raise ValueError(h)


def build_order_margins() -> tuple[pd.DataFrame, dict]:
    orders = pd.read_parquet(PROC / "orders_clean.parquet")
    stores = pd.read_parquet(PROC / "stores.parquet")
    rider_cost = pd.read_parquet(PROC / "cost_rider_by_hour.parquet").set_index("hour")[
        "rider_cost_per_order"]

    delivered = orders[orders["status"] == "DELIVERED"].copy()

    # net revenue on the order itself
    delivered["net_revenue"] = (GM_MARGIN * (delivered["gmv"] - delivered["discount"])
                                + delivered["delivery_fee"])

    # refund adjustment: negative net revenue linked via order_key
    refunds = orders[orders["is_refund_row"]].copy()
    refunds["refund_net_revenue"] = GM_MARGIN * refunds["gmv"]  # discount=fee=0
    refund_adj = refunds.groupby("order_key")["refund_net_revenue"].sum()
    delivered["refund_net_revenue"] = delivered["order_id"].map(refund_adj).fillna(0.0)

    delivered["rider_cost"] = delivered["hour_ist"].map(rider_cost)
    delivered["packaging_cost"] = PACKAGING
    delivered["margin_ex_store"] = (delivered["net_revenue"]
                                    + delivered["refund_net_revenue"]
                                    - delivered["rider_cost"]
                                    - delivered["packaging_cost"])

    # --- night store-night allocation -----------------------------------------
    night_stores = stores.loc[stores["night_enabled"], "store_id"]
    launch_date = pd.Timestamp("2026-09-28").date()
    night_orders = delivered[
        delivered["is_night"] & delivered["store_id"].isin(night_stores)
        & (delivered["order_date"] >= launch_date)]

    # every calendar date from launch through the last night order date is a
    # store-night for each night-enabled store, orders or not.
    last_night_date = night_orders["order_date"].max()
    all_night_dates = pd.date_range(launch_date, last_night_date, freq="D").date
    store_nights = pd.MultiIndex.from_product(
        [sorted(night_stores), all_night_dates], names=["store_id", "order_date"])
    n_store_nights = len(store_nights)

    sn_counts = (night_orders.groupby(["store_id", "order_date"]).size()
                 .rename("store_night_orders"))
    delivered["store_night_orders"] = (
        pd.MultiIndex.from_frame(delivered[["store_id", "order_date"]])
        .map(sn_counts).fillna(0).astype(int))
    is_alloc = (delivered["is_night"] & delivered["store_id"].isin(night_stores)
                & (delivered["order_date"] >= launch_date))
    delivered["store_cost_alloc"] = np.where(
        is_alloc & (delivered["store_night_orders"] > 0),
        STORE_NIGHT_COST / delivered["store_night_orders"].clip(lower=1), 0.0)
    delivered.loc[~is_alloc, "store_night_orders"] = 0

    unallocated_store_cost = STORE_NIGHT_COST * (
        n_store_nights - len(sn_counts))
    delivered["margin"] = delivered["margin_ex_store"] - delivered["store_cost_alloc"]
    delivered["hour_band"] = delivered["hour_ist"].map(hour_band)
    delivered["is_since_launch"] = delivered["period"] == "since_launch"

    meta = {
        "n_store_nights": int(n_store_nights),
        "store_nights_with_orders": int(len(sn_counts)),
        "store_nights_empty": int(n_store_nights - len(sn_counts)),
        "total_store_cost": STORE_NIGHT_COST * n_store_nights,
        "unallocated_store_cost": float(unallocated_store_cost),
        "total_store_cost_allocated": float(
            delivered.loc[is_alloc, "store_cost_alloc"].sum()),
    }
    return delivered, meta


def summarize(m: pd.DataFrame) -> pd.DataFrame:
    """Contribution margin per order, night vs day, since launch."""
    sl = m[m["is_since_launch"]]
    rows = []
    for night_flag, name in [(True, "night"), (False, "day")]:
        sub = sl[sl["is_night"] == night_flag]
        rows.append({
            "segment": name,
            "orders": len(sub),
            "gmv": sub["gmv"].sum(),
            "net_revenue": sub["net_revenue"].sum(),
            "refund_adj": sub["refund_net_revenue"].sum(),
            "rider_cost": sub["rider_cost"].sum(),
            "packaging_cost": sub["packaging_cost"].sum(),
            "store_cost_alloc": sub["store_cost_alloc"].sum(),
            "margin_total": sub["margin"].sum(),
            "margin_per_order": sub["margin"].sum() / len(sub),
        })
    return pd.DataFrame(rows)


def main():
    m, meta = build_order_margins()
    m.to_parquet(PROC / "order_margins.parquet", index=False)
    summary = summarize(m)
    summary.to_csv(PROC / "unit_econ_summary.csv", index=False)
    print(json.dumps(meta, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
