"""Night-fee scenario analysis for the CFO memo.

For night delivered orders since launch, recompute contribution margin per
order if ALL night orders paid a flat delivery fee of X INR
(scenario overrides the actual delivery_fee, which is 15 for most orders
and 0 for the free-delivery experiment arm).

margin_new = margin_old + (X - delivery_fee_actual)

Outputs reports/scenarios.csv + reports/scenarios_summary.json.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"

FEES = [0, 10, 15, 25, 35, 50]


def main():
    m = pd.read_parquet(PROC / "order_margins.parquet",
                        columns=["is_night", "is_since_launch", "margin",
                                 "delivery_fee", "city"])
    night = m[m["is_night"] & m["is_since_launch"]]
    n = len(night)
    base_margin = night["margin"].mean()
    mean_fee = night["delivery_fee"].mean()

    rows = []
    for fee in FEES:
        delta = fee - night["delivery_fee"]
        new_margin = night["margin"] + delta
        rows.append({
            "night_delivery_fee_inr": fee,
            "orders": n,
            "margin_per_order": round(new_margin.mean(), 2),
            "total_margin": round(new_margin.sum(), 0),
            "vs_current_total": round(new_margin.sum() - night["margin"].sum(), 0),
        })
    df = pd.DataFrame(rows)
    df.to_csv(REP / "scenarios.csv", index=False)

    # breakeven flat fee: margin_per_order = 0
    # new_margin_i = margin_i + (X - fee_i) => mean = base + X - mean_fee
    breakeven = base_margin * -1 + mean_fee
    summary = {
        "night_orders": n,
        "current_margin_per_order": round(base_margin, 2),
        "current_total_margin": round(night["margin"].sum(), 0),
        "mean_current_delivery_fee": round(mean_fee, 2),
        "breakeven_flat_fee_inr": round(breakeven, 2),
        "note": "Scenario assumes every night order pays the flat fee; "
                "ignores demand elasticity (higher fee may reduce night orders).",
    }
    (REP / "scenarios_summary.json").write_text(json.dumps(summary, indent=2))
    print(df.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
