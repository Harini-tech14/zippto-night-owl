"""Run the 12 business questions in DuckDB and emit an answer table.

Outputs:
  reports/answers.csv  - question, answer, methodology
  reports/answers.md   - same, rendered for the report doc
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"
REP.mkdir(exist_ok=True)

con = duckdb.connect()
con.execute(f"""
    CREATE VIEW orders_clean AS SELECT * FROM read_parquet('{PROC}/orders_clean.parquet');
    CREATE VIEW order_margins AS SELECT * FROM read_parquet('{PROC}/order_margins.parquet');
    CREATE VIEW experiment_assignment AS
        SELECT * FROM read_parquet('{PROC}/experiment_assignment.parquet');
""")

SQL_FILE = ROOT / "sql" / "business_questions.sql"


def q(sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def main():
    answers = []

    # Q1
    r = q("SELECT COUNT(*) AS delivered_orders FROM orders_clean "
          "WHERE status='DELIVERED'")
    answers.append(("Q1 delivered orders (all 16 weeks)",
                    f"{int(r.delivered_orders[0]):,}",
                    "COUNT(*) on cleaned orders_clean where status='DELIVERED'"))

    # Q2
    r = q("""
        WITH base AS (
            SELECT city, SUM(gmv) gmv FROM orders_clean
            WHERE status='DELIVERED' AND period='since_launch' GROUP BY city),
        refunds AS (
            SELECT d.city, SUM(r.gmv) refund_gmv FROM orders_clean r
            JOIN orders_clean d ON r.order_key=d.order_id
            WHERE r.is_refund_row AND d.period='since_launch' GROUP BY d.city)
        SELECT b.city, ROUND(b.gmv,2) gmv, ROUND(COALESCE(f.refund_gmv,0),2) refunds,
               ROUND(b.gmv+COALESCE(f.refund_gmv,0),2) net_gmv
        FROM base b LEFT JOIN refunds f ON f.city=b.city ORDER BY net_gmv DESC""")
    txt = "; ".join(f"{row.city}: {row.net_gmv:,.0f}" for row in r.itertuples())
    answers.append(("Q2 net GMV by city since launch (ranked)", txt,
                    "SUM(gmv) of delivered orders since launch minus linked refund "
                    "rows, grouped by city, ranked desc (see sql Q2)"))
    r.to_csv(REP / "q2_net_gmv_by_city.csv", index=False)

    # Q3
    r = q("SELECT ROUND(100.0*SUM(is_night::INT)/COUNT(*),2) p FROM orders_clean "
          "WHERE status='DELIVERED' AND period='since_launch'")
    answers.append(("Q3 night share of orders since launch",
                    f"{r.p[0]}%", "night delivered / all delivered since launch"))

    # Q4
    r = q("""SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END seg, COUNT(*) n,
                  ROUND(AVG(gmv),2) aov FROM orders_clean
           WHERE status='DELIVERED' AND period='since_launch' GROUP BY is_night""")
    txt = "; ".join(f"{row.seg}: Rs {row.aov:,.0f} (n={row.n:,})"
                    for row in r.itertuples())
    answers.append(("Q4 AOV (GMV) night vs day since launch", txt,
                    "AVG(gmv) of delivered orders since launch by is_night"))

    # Q5
    r = q("""SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END seg,
                  ROUND(100.0*SUM((delivered_minutes<=promised_minutes)::INT)
                        /COUNT(*),2) p FROM orders_clean
           WHERE status='DELIVERED' AND period='since_launch' GROUP BY is_night""")
    txt = "; ".join(f"{row.seg}: {row.p}%" for row in r.itertuples())
    answers.append(("Q5 on-time % night vs day since launch", txt,
                    "share with delivered_minutes <= promised_minutes"))

    # Q6
    r = q("""SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END seg,
                  COUNT(*) n, ROUND(SUM(margin),2) total,
                  ROUND(AVG(margin),2) per_order FROM order_margins
           WHERE is_since_launch GROUP BY is_night""")
    txt = "; ".join(f"{row.seg}: Rs {row.per_order:,.2f}/order "
                    f"(total Rs {row.total:,.0f}, n={row.n:,})"
                    for row in r.itertuples())
    answers.append(("Q6 contribution margin per order night vs day",
                    txt, "unit_economics.py margin incl. store-night allocation"))
    r.to_csv(REP / "q6_margin.csv", index=False)

    # Q7
    r = q("""SELECT city, COUNT(*) n, ROUND(AVG(margin),2) m FROM order_margins
           WHERE is_since_launch AND is_night GROUP BY city
           ORDER BY m ASC LIMIT 1""")
    answers.append(("Q7 city with most negative night CM/order",
                    f"{r.city[0]} (Rs {r.m[0]:,.2f}/order, n={int(r.n[0]):,})",
                    "AVG(margin) over night orders since launch by city, asc"))
    q7 = q("""SELECT city, COUNT(*) n, ROUND(AVG(margin),2) m FROM order_margins
              WHERE is_since_launch AND is_night GROUP BY city ORDER BY m""")
    q7.to_csv(REP / "q7_city_night_margin.csv", index=False)

    # Q8
    r = q("""WITH nc AS (SELECT customer_id, COUNT(*) k FROM orders_clean
              WHERE status='DELIVERED' AND period='since_launch' AND is_night
              GROUP BY customer_id)
           SELECT COUNT(*) cust, SUM((k>=2)::INT) rep,
                  ROUND(100.0*SUM((k>=2)::INT)/COUNT(*),2) pct FROM nc""")
    answers.append(("Q8 night repeat rate",
                    f"{r.pct[0]}% ({int(r.rep[0]):,} of {int(r.cust[0]):,} customers)",
                    "customers with >=1 night order since launch; share with >=2"))

    # Q9
    r = q("""WITH base AS (SELECT is_night, SUM(gmv) gmv FROM orders_clean
              WHERE status='DELIVERED' AND period='since_launch' GROUP BY is_night),
           refunds AS (SELECT d.is_night, SUM(ABS(r.gmv)) rg FROM orders_clean r
              JOIN orders_clean d ON r.order_key=d.order_id
              WHERE r.is_refund_row AND d.period='since_launch' GROUP BY d.is_night)
           SELECT CASE WHEN b.is_night THEN 'night' ELSE 'day' END seg,
                  ROUND(100.0*COALESCE(f.rg,0)/b.gmv,3) pct
           FROM base b LEFT JOIN refunds f ON f.is_night=b.is_night""")
    txt = "; ".join(f"{row.seg}: {row.pct}%" for row in r.itertuples())
    answers.append(("Q9 refund rate night vs day (refunded GMV/GMV)", txt,
                    "ABS(refund gmv) attributed to parent order segment / GMV"))

    # Q10 & Q11 from cleaning log
    log = json.loads((PROC / "cleaning_log.json").read_text())
    answers.append(("Q10 duplicate order rows removed",
                    f"{log['duplicate_order_rows_removed'] + log['exact_duplicate_rows_removed']:,} "
                    f"({log['duplicate_order_rows_removed']:,} same-order_id variants + "
                    f"{log['exact_duplicate_rows_removed']:,} byte-identical)",
                    "rows dropped by dedupe in src/data_cleaning.py"))
    answers.append(("Q11 raw rows with UTC timestamps",
                    f"{log['rows_utc_timestamp']:,}",
                    "COUNT of created_at ending in 'Z' (source_system='legacy_pos')"))

    # Q12
    r = q("""WITH no AS (SELECT customer_id, COUNT(*) k FROM orders_clean
              WHERE status='DELIVERED' AND period='since_launch' AND is_night
              GROUP BY customer_id)
           SELECT e.experiment_group g, COUNT(*) users,
                  COALESCE(SUM(n.k),0) night_orders,
                  ROUND(COALESCE(SUM(n.k),0)/COUNT(*),4) per_user
           FROM experiment_assignment e
           LEFT JOIN no n ON n.customer_id=e.customer_id
           GROUP BY e.experiment_group ORDER BY g""")
    fd = r[r.g == "free_delivery"].iloc[0]
    ct = r[r.g == "control"].iloc[0]
    lift = (fd.per_user - ct.per_user) / ct.per_user * 100
    txt = (f"free_delivery: {fd.per_user}/user ({int(fd.night_orders):,} orders, "
           f"{int(fd.users):,} users); control: {ct.per_user}/user "
           f"({int(ct.night_orders):,} orders, {int(ct.users):,} users); "
           f"lift = {lift:+.2f}%")
    answers.append(("Q12 night orders per assigned user + % lift", txt,
                    "night delivered orders since launch / assigned users, "
                    "per experiment group"))
    r.to_csv(REP / "q12_experiment.png".replace(".png", ".csv"), index=False)

    out = pd.DataFrame(answers, columns=["question", "answer", "methodology"])
    out.to_csv(REP / "answers.csv", index=False)

    md = ["# Zippto Night Owl - Answers to the 12 business questions", "",
          "| # | Question | Answer | Methodology |", "|---|----------|--------|-------------|"]
    for i, (qn, ans, meth) in enumerate(answers, 1):
        md.append(f"| {i} | {qn.split(' ', 1)[1]} | {ans} | {meth} |")
    (REP / "answers.md").write_text("\n".join(md), encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
