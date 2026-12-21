"""Free-delivery vs control experiment analysis.

Unit of analysis = assigned user (customer_id in experiment_assignment).
Period = since launch (on/after 28 Sep 2026 00:00 IST), delivered orders.

Metrics per group:
  - night orders per assigned user  (primary, Q12)
  - conversion: % of assigned users with >=1 delivered order since launch
  - order frequency: orders per *ordering* user
  - AOV, contribution margin per order / per user
  - balance checks: city mix, group sizes
  - weekly night orders per user (novelty effect)

Inference:
  - two-proportion z-test for conversion
  - Welch's t-test on per-user night-order counts (and margin/user)
  - 95% CI for the lift in night orders per user via normal approximation
    on the difference of means (per-user counts are approximately Poisson;
    we also report a Poisson-rate ratio CI as a robustness check).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"
REP.mkdir(exist_ok=True)


def per_user_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_parquet(PROC / "orders_clean.parquet")
    margins = pd.read_parquet(PROC / "order_margins.parquet")
    exp = pd.read_parquet(PROC / "experiment_assignment.parquet")

    sl = orders[(orders["status"] == "DELIVERED") & (orders["period"] == "since_launch")]
    m = margins[margins["is_since_launch"]][
        ["order_id", "margin", "is_night", "gmv"]]

    agg = sl.groupby("customer_id").agg(
        orders=("order_id", "size"),
        night_orders=("is_night", "sum"),
        gmv=("gmv", "sum"),
    ).reset_index()
    marg = m.groupby("order_id")["margin"].sum().rename("margin")
    sl2 = sl[["order_id", "customer_id"]].drop_duplicates()
    sl2 = sl2.merge(marg, on="order_id", how="left")
    cust_margin = sl2.groupby("customer_id")["margin"].sum().rename("margin")
    agg = agg.merge(cust_margin, on="customer_id", how="left")

    users = exp.merge(agg, on="customer_id", how="left")
    for c in ["orders", "night_orders", "gmv", "margin"]:
        users[c] = users[c].fillna(0)
    users["converted"] = users["orders"] > 0
    return users, sl


def two_prop_z(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def main():
    users, sl = per_user_table()
    exp = pd.read_parquet(PROC / "experiment_assignment.parquet")
    orders = pd.read_parquet(PROC / "orders_clean.parquet",
                             columns=["status", "period", "customer_id",
                                      "order_id", "gmv"])
    out = {}

    groups = {}
    for g in ["free_delivery", "control"]:
        u = users[users[ "experiment_group"] == g]
        groups[g] = u
        out[g] = {
            "assigned_users": len(u),
            "converted_users": int(u["converted"].sum()),
            "conversion_pct": round(100 * u["converted"].mean(), 3),
            "night_orders_per_user": round(u["night_orders"].mean(), 4),
            "total_night_orders": int(u["night_orders"].sum()),
            "orders_per_ordering_user": round(
                u.loc[u["orders"] > 0, "orders"].mean(), 3),
            "aov": round(u.loc[u["orders"] > 0, "gmv"].sum()
                         / u.loc[u["orders"] > 0, "orders"].sum(), 2),
            "margin_per_order": round(
                u["margin"].sum() / u["orders"].sum(), 2),
            "margin_per_user": round(u["margin"].mean(), 2),
        }

    fd, ct = groups["free_delivery"], groups["control"]

    # --- primary metric: night orders per assigned user -------------------------
    m1, m0 = fd["night_orders"].mean(), ct["night_orders"].mean()
    lift = (m1 - m0) / m0
    # Welch t-test on per-user counts
    t, p_t = stats.ttest_ind(fd["night_orders"], ct["night_orders"], equal_var=False)
    # CI for difference in means (Welch)
    se = np.sqrt(fd["night_orders"].var(ddof=1) / len(fd)
                 + ct["night_orders"].var(ddof=1) / len(ct))
    diff = m1 - m0
    ci = (diff - 1.96 * se, diff + 1.96 * se)
    lift_ci = (ci[0] / m0, ci[1] / m0)
    # Poisson robustness: rate ratio CI
    n1, n0 = out["free_delivery"]["total_night_orders"], out["control"]["total_night_orders"]
    users1, users0 = len(fd), len(ct)
    rr = (n1 / users1) / (n0 / users0)
    rr_se = np.sqrt(1 / n1 + 1 / n0)
    rr_ci = (np.exp(np.log(rr) - 1.96 * rr_se), np.exp(np.log(rr) + 1.96 * rr_se))

    # --- conversion ---------------------------------------------------------------
    z, p_conv = two_prop_z(int(fd["converted"].sum()), len(fd),
                           int(ct["converted"].sum()), len(ct))

    # --- balance: city mix ------------------------------------------------------------
    cust = pd.read_parquet(PROC / "customers.parquet")
    bal = (users.merge(cust[["customer_id", "city"]], on="customer_id")
           .groupby(["experiment_group", "city"]).size().unstack(fill_value=0))
    bal_pct = bal.div(bal.sum(axis=1), axis=0).round(4)

    # --- balance: pre-launch behaviour (should be ~identical if randomised) -----------
    pre = orders[(orders["status"] == "DELIVERED")
                 & (orders["period"] == "pre_launch")]
    pre_agg = pre.groupby("customer_id").agg(pre_orders=("order_id", "size"),
                                             pre_gmv=("gmv", "sum")).reset_index()
    pre_users = exp.merge(pre_agg, on="customer_id", how="left")
    for c in ["pre_orders", "pre_gmv"]:
        pre_users[c] = pre_users[c].fillna(0)
    pre_balance = pre_users.groupby("experiment_group").agg(
        users=("customer_id", "size"),
        pre_orders_per_user=("pre_orders", "mean"),
        pre_gmv_per_user=("pre_gmv", "mean")).round(3)

    # --- formal novelty test: is the weekly lift decaying? ------------------------------
    # per-user night orders by week x group -> OLS of (FD - control) on week
    wk_long = (sl[sl["is_night"]]
               .assign(week=lambda d: ((d["created_at_ist"]
                                        - pd.Timestamp("2026-08-03", tz="Asia/Kolkata"))
                                       .dt.days // 7) + 1)
               .merge(exp[["customer_id", "experiment_group"]], on="customer_id"))
    wk_counts = (wk_long.groupby(["week", "experiment_group"])
                 .size().unstack(fill_value=0))
    wk_counts["diff_per_user"] = (
        wk_counts["free_delivery"] / len(fd)
        - wk_counts["control"] / len(ct))
    slope, intercept, r, p_nov, se = stats.linregress(
        wk_counts.index.astype(float), wk_counts["diff_per_user"])
    novelty = {"slope_per_week": round(float(slope), 5),
               "p_value": float(p_nov),
               "lift_wk9": round(float(wk_counts["diff_per_user"].iloc[0]), 4),
               "lift_wk16": round(float(wk_counts["diff_per_user"].iloc[-1]), 4),
               "interpretation": ("lift decays significantly" if p_nov < 0.05
                                  else "no significant decay")}

    # --- weekly novelty: night orders per assigned user by ISO week ---------------------
    wk = (sl[sl["is_night"]]
          .assign(week=lambda d: ((d["created_at_ist"] - pd.Timestamp("2026-08-03", tz="Asia/Kolkata")).dt.days // 7) + 1)
          .merge(exp[["customer_id", "experiment_group"]], on="customer_id")
          .groupby(["week", "experiment_group"]).size().unstack(fill_value=0))
    weekly = (wk.div(pd.Series({"free_delivery": len(fd), "control": len(ct)}), axis=1)
              .round(4))
    weekly.columns = ["control_per_user", "free_delivery_per_user"]

    # --- margin per user significance -----------------------------------------------------
    t_m, p_m = stats.ttest_ind(fd["margin"], ct["margin"], equal_var=False)

    summary = {
        "groups": out,
        "primary": {
            "lift_pct": round(100 * lift, 2),
            "welch_t": round(t, 3), "welch_p": float(p_t),
            "diff_ci95": [round(ci[0], 5), round(ci[1], 5)],
            "lift_ci95_pct": [round(100 * lift_ci[0], 2), round(100 * lift_ci[1], 2)],
            "poisson_rate_ratio": round(rr, 4),
            "poisson_rr_ci95": [round(rr_ci[0], 4), round(rr_ci[1], 4)],
        },
        "conversion_test": {"z": round(z, 3), "p_value": float(p_conv)},
        "margin_per_user_test": {"welch_t": round(t_m, 3), "p_value": float(p_m)},
        "balance_city_pct": bal_pct.to_dict(),
        "balance_prelaunch": pre_balance.reset_index().to_dict("records"),
        "novelty_test": novelty,
        "weekly_night_orders_per_user": weekly.reset_index().to_dict("records"),
    }
    (REP / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    weekly.to_csv(REP / "experiment_weekly.csv")
    bal_pct.to_csv(REP / "experiment_balance.csv")
    print(json.dumps({k: v for k, v in summary.items() if k != "weekly_night_orders_per_user"}, indent=2))
    print("\nWeekly night orders per assigned user:")
    print(weekly.to_string())


if __name__ == "__main__":
    main()
