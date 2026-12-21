"""End-to-end smoke tests for the Night Owl pipeline."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_cleaning_log_consistent():
    import json
    log = json.loads((ROOT / "data/processed/cleaning_log.json").read_text())
    assert log["rows_after_cleaning"] == (
        log["raw_rows"] - log["test_rows_removed"]
        - log["duplicate_order_rows_removed"]
        - log["exact_duplicate_rows_removed"])
    assert log["delivered_orders"] > 0


def test_night_window():
    import pandas as pd
    df = pd.read_parquet(ROOT / "data/processed/orders_clean.parquet",
                         columns=["is_night", "hour_ist"])
    assert ((df["is_night"] == (df["hour_ist"] < 4)).all())


def test_margin_components():
    import pandas as pd
    m = pd.read_parquet(ROOT / "data/processed/order_margins.parquet",
                        columns=["margin", "margin_ex_store", "store_cost_alloc",
                                 "refund_net_revenue"])
    # margin = margin_ex_store - store_cost_alloc
    assert ((m["margin"] - (m["margin_ex_store"] - m["store_cost_alloc"]))
            .abs().max() < 1e-6)
    # refunds only ever reduce revenue
    assert (m["refund_net_revenue"] <= 1e-9).all()
