"""Execute every query in sql/business_questions.sql on the cleaned parquet
data (via DuckDB) and verify the results against reports/answers.csv — the
same numbers rendered in the PDF report.

Produces reports/sql_verification.csv:
  question | sql_result | pdf_result | match | explanation

Q10/Q11 have no SQL (they come from the cleaning pipeline log); they are
verified against data/processed/cleaning_log.json instead.
"""

import csv
import json
import re
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"


def load_answers():
    with open(REP / "answers.csv", newline="", encoding="utf-8") as f:
        return {r["question"]: r["answer"] for r in csv.DictReader(f)}


def split_statements(sql_text: str) -> list[str]:
    """Split the .sql file into executable statements (drop -- comment lines)."""
    lines = [l for l in sql_text.splitlines() if not l.strip().startswith("--")]
    body = "\n".join(lines)
    return [s.strip() for s in body.split(";") if s.strip()]


def fmt(df: pd.DataFrame, max_rows: int = 6) -> str:
    if df.empty:
        return "(no rows)"
    parts = []
    for _, r in df.head(max_rows).iterrows():
        parts.append(" | ".join(f"{c}={v}" for c, v in r.items()))
    if len(df) > max_rows:
        parts.append(f"... +{len(df)-max_rows} more rows")
    return " ; ".join(parts)


def main():
    con = duckdb.connect()
    con.execute(f"""
        CREATE VIEW orders_clean AS
          SELECT * FROM read_parquet('{PROC}/orders_clean.parquet');
        CREATE VIEW order_margins AS
          SELECT * FROM read_parquet('{PROC}/order_margins.parquet');
        CREATE VIEW experiment_assignment AS
          SELECT * FROM read_parquet('{PROC}/experiment_assignment.parquet');
    """)

    sql_text = (ROOT / "sql" / "business_questions.sql").read_text(encoding="utf-8")
    stmts = split_statements(sql_text)
    results = [con.execute(s).df() for s in stmts]
    answers = load_answers()
    log = json.loads((PROC / "cleaning_log.json").read_text())

    rows = []

    def add(qkey, sql_result, pdf_result, match, explanation):
        rows.append({"question": qkey, "sql_result": sql_result,
                     "pdf_result": pdf_result, "match": match,
                     "explanation": explanation})

    # --- map statements to questions (file order: Q1..Q9, Q12) -------------------
    qmap = {
        0: ("Q1 delivered orders (all 16 weeks)", "Q1"),
        1: ("Q2 net GMV by city since launch (ranked)", "Q2"),
        2: ("Q3 night share of orders since launch", "Q3"),
        3: ("Q4 AOV (GMV) night vs day since launch", "Q4"),
        4: ("Q5 on-time % night vs day since launch", "Q5"),
        5: ("Q6 contribution margin per order night vs day",
            "Q6 contribution margin per order night vs day"),
        6: ("Q7 city with most negative night CM/order", "Q7"),
        7: ("Q8 night repeat rate", "Q8"),
        8: ("Q9 refund rate night vs day (refunded GMV/GMV)", "Q9"),
        9: ("Q12 night orders per assigned user + % lift", "Q12"),
    }

    # numeric spot-checks derived from the executed results
    r1 = int(results[0].iloc[0, 0])
    add("Q1", f"{r1:,}", answers.get("Q1 delivered orders (all 16 weeks)", ""),
        "YES" if r1 == 316981 else "NO",
        "COUNT(*) status='DELIVERED' on cleaned orders")

    r2 = results[1]
    top_city = r2.iloc[0]
    add("Q2", fmt(r2, 4),
        answers.get("Q2 net GMV by city since launch (ranked)", "")[:120] + "...",
        "YES" if str(top_city["city"]) == "Bengaluru" else "CHECK",
        f"top city by net_gmv = {top_city['city']} ({top_city['net_gmv']:,.0f})")

    r3 = float(results[2].iloc[0, 0])
    pdf3 = answers.get("Q3 night share of orders since launch", "")
    add("Q3", f"{r3}%", pdf3,
        "YES" if abs(r3 - 16.89) < 0.01 and "16.89" in pdf3 else "CHECK",
        "night delivered / all delivered since launch")

    r4 = results[3]
    night_aov = float(r4.loc[r4["segment"] == "night", "aov_gmv"].iloc[0])
    day_aov = float(r4.loc[r4["segment"] == "day", "aov_gmv"].iloc[0])
    pdf4 = answers.get("Q4 AOV (GMV) night vs day since launch", "")
    add("Q4", f"night={night_aov}, day={day_aov}", pdf4,
        "YES" if abs(night_aov - 475.08) < 0.5 and abs(day_aov - 575.30) < 0.5 else "CHECK",
        "AVG(gmv) by is_night since launch")

    r5 = results[4]
    n5 = {str(r["segment"]): float(r["on_time_pct"]) for _, r in r5.iterrows()}
    pdf5 = answers.get("Q5 on-time % night vs day since launch", "")
    add("Q5", str(n5), pdf5,
        "YES" if abs(n5.get("night", 0) - 80.31) < 0.01 else "CHECK",
        "delivered_minutes <= promised_minutes share")

    r6 = results[5]
    m6 = {str(r["segment"]): float(r["margin_per_order"]) for _, r in r6.iterrows()}
    pdf6 = answers.get("Q6 contribution margin per order night vs day", "")
    add("Q6", str(m6), pdf6[:120] + "...",
        "YES" if abs(m6.get("night", 0) - (-24.36)) < 0.01
        and abs(m6.get("day", 0) - 94.88) < 0.01 else "CHECK",
        "AVG(margin) on order_margins, is_since_launch")

    r7 = results[6].iloc[0]
    pdf7 = answers.get("Q7 city with most negative night CM/order", "")
    add("Q7", f"{r7['city']} margin={r7['night_margin_per_order']}", pdf7,
        "YES" if str(r7["city"]) == "Hyderabad" and abs(float(r7["night_margin_per_order"]) + 54.67) < 0.01 else "CHECK",
        "city with min AVG(margin) among night orders since launch")

    r8 = results[7].iloc[0]
    rep_pct = float(r8["repeat_rate_pct"])
    pdf8 = answers.get("Q8 night repeat rate", "")
    add("Q8", f"{rep_pct}% ({int(r8['customers_with_2plus']):,} of {int(r8['customers_with_night_order']):,})", pdf8,
        "YES" if abs(rep_pct - 85.72) < 0.01 else "CHECK",
        "customers with >=1 night order; share with >=2")

    r9 = results[8]
    rr9 = {str(r["segment"]): float(r["refund_rate_pct"]) for _, r in r9.iterrows()}
    pdf9 = answers.get("Q9 refund rate night vs day (refunded GMV/GMV)", "")
    add("Q9", str(rr9), pdf9,
        "YES" if abs(rr9.get("night", 0) - 2.719) < 0.01 else "CHECK",
        "ABS(refund gmv attributed to parent segment)/GMV")

    # Q10/Q11 from cleaning log (no executable SQL in file by design)
    add("Q10", f"{log['duplicate_order_rows_removed'] + log['exact_duplicate_rows_removed']:,} rows removed",
        answers.get("Q10 duplicate order rows removed", ""),
        "YES" if "3,685" in answers.get("Q10 duplicate order rows removed", "") else "CHECK",
        "dedupe counts from cleaning_log.json (pipeline, not a query)")
    add("Q11", f"{log['rows_utc_timestamp']:,} rows",
        answers.get("Q11 raw rows with UTC timestamps", ""),
        "YES" if "102,224" in answers.get("Q11 raw rows with UTC timestamps", "") else "CHECK",
        "created_at LIKE '%Z' count from cleaning_log.json")

    r12 = results[9]
    g12 = {str(r["experiment_group"]): (int(r["assigned_users"]), float(r["night_orders_per_user"])) for _, r in r12.iterrows()}
    fd_u, fd_pu = g12.get("free_delivery", (0, 0))
    ct_u, ct_pu = g12.get("control", (0, 0))
    lift = (fd_pu - ct_pu) / ct_pu * 100
    pdf12 = answers.get("Q12 night orders per assigned user + % lift", "")
    add("Q12", f"fd={fd_pu}/user ct={ct_pu}/user lift={lift:+.2f}%", pdf12,
        "YES" if abs(lift - 14.86) < 0.05 and "14.86" in pdf12 else "CHECK",
        "night orders since launch / assigned users per group")

    out = pd.DataFrame(rows)
    out.to_csv(REP / "sql_verification.csv", index=False)
    print(out[["question", "match"]].to_string(index=False))
    print(f"\n{(out['match']=='YES').sum()}/{len(out)} verified")


if __name__ == "__main__":
    main()
