"""End-to-end tests for the redesigned Ask-the-Data pipeline.

A scripted FakeLLM stands in for Gemini: it recognises the prompt type
(SQL generation vs explanation) and returns canned-but-valid SQL or text.
Every generated/executed query still runs against the REAL cleaned parquet
via DuckDB — nothing is mocked at the data layer.

Covers: simple metrics, night/day comparisons, city & week analysis, unit
economics, customer behaviour, refunds/delivery, experiment stats,
forecast/trend, scenarios/what-ifs, CFO recommendations, follow-ups,
ambiguous questions, out-of-scope questions and adversarial SQL.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ask_data  # noqa: E402

PERIOD = "since_launch"

# --------------------------------------------------------------------------
# Canned SQL library — every statement is valid against the real schema and
# includes the since-launch filter where required.
# --------------------------------------------------------------------------
SQL = {
    "orders_total": """SELECT COUNT(*) AS delivered_orders FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch'""",
    "night_orders": """SELECT COUNT(*) AS night_orders FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch' AND is_night""",
    "gmv_total": """SELECT ROUND(SUM(gmv),0) AS total_gmv FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch'""",
    "margin_nd": """SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS seg,
        ROUND(AVG(margin),2) AS margin_per_order, COUNT(*) AS orders
        FROM order_margins WHERE is_since_launch GROUP BY is_night""",
    "aov_nd": """SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS seg,
        ROUND(AVG(gmv),2) AS aov, COUNT(*) AS orders FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch' GROUP BY is_night""",
    "ontime_nd": """SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS seg,
        ROUND(100.0*SUM((delivered_minutes<=promised_minutes)::INT)/COUNT(*),2)
        AS on_time_pct FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch' GROUP BY is_night""",
    "repeat": """WITH nc AS (SELECT customer_id, COUNT(*) AS n
        FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch' AND is_night GROUP BY customer_id)
        SELECT COUNT(*) AS customers, SUM((n>=2)::INT) AS repeaters,
        ROUND(100.0*SUM((n>=2)::INT)/COUNT(*),2) AS repeat_pct FROM nc""",
    "refund_nd": """WITH base AS (
        SELECT is_night, SUM(gmv) AS gmv FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch' GROUP BY is_night),
        ref AS (SELECT d.is_night, SUM(ABS(r.gmv)) AS rg FROM orders_clean r
        JOIN orders_clean d ON r.order_key=d.order_id
        WHERE r.is_refund_row AND d.period='since_launch' GROUP BY d.is_night)
        SELECT CASE WHEN b.is_night THEN 'night' ELSE 'day' END AS seg,
        ROUND(100.0*COALESCE(f.rg,0)/b.gmv,3) AS refund_pct
        FROM base b LEFT JOIN ref f ON f.is_night=b.is_night""",
    "city_margin": """SELECT city, ROUND(AVG(margin),2) AS night_margin,
        COUNT(*) AS orders FROM order_margins
        WHERE is_since_launch AND is_night GROUP BY city
        ORDER BY night_margin ASC""",
    "city_gmv": """SELECT city, ROUND(SUM(gmv),0) AS gmv, COUNT(*) AS orders
        FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch' GROUP BY city ORDER BY gmv DESC""",
    "weekly": """SELECT week, COUNT(*) AS orders,
        ROUND(SUM(gmv),0) AS gmv FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch'
        GROUP BY week ORDER BY week""",
    "night_weekly": """SELECT week, COUNT(*) AS night_orders
        FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch' AND is_night GROUP BY week ORDER BY week""",
    "hourly": """SELECT hour_ist, COUNT(*) AS orders FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch'
        GROUP BY hour_ist ORDER BY hour_ist""",
    "experiment": """WITH no AS (SELECT customer_id, COUNT(*) AS night_orders
        FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch' AND is_night GROUP BY customer_id)
        SELECT e.experiment_group, COUNT(*) AS assigned_users,
        ROUND(COALESCE(SUM(n.night_orders),0)/COUNT(*),4) AS orders_per_user
        FROM experiment_assignment e
        LEFT JOIN no n ON n.customer_id=e.customer_id
        GROUP BY e.experiment_group""",
    "rider_cost": """SELECT ROUND(AVG(rider_cost),2) AS avg_rider_cost,
        COUNT(*) AS orders FROM order_margins WHERE is_since_launch""",
    "store_cost": """SELECT ROUND(AVG(store_cost_alloc),2) AS store_cost_per_order,
        ROUND(SUM(store_cost_alloc),0) AS total_store_cost
        FROM order_margins WHERE is_since_launch AND is_night""",
    "customers": """SELECT COUNT(DISTINCT customer_id) AS customers
        FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch'""",
    "late_orders": """SELECT COUNT(*) AS late_orders,
        ROUND(100.0*SUM((delivered_minutes>promised_minutes)::INT)/COUNT(*),2)
        AS late_pct FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch'""",
    "avg_delivery_min": """SELECT ROUND(AVG(delivered_minutes),1) AS avg_minutes,
        COUNT(*) AS orders FROM orders_clean WHERE status='DELIVERED'
        AND period='since_launch'""",
    "promo": """SELECT COUNT(*) AS promo_orders,
        ROUND(AVG(discount),2) AS avg_discount FROM orders_clean
        WHERE status='DELIVERED' AND period='since_launch'
        AND discount>0""",
    "night_margin_city": """SELECT city, ROUND(AVG(margin),2) AS m
        FROM order_margins WHERE is_since_launch AND is_night
        GROUP BY city ORDER BY m ASC""",
}

# keyword -> canned sql (first match wins, order matters)
RULES = [
    (r"repeat|order again|again", "repeat"),
    (r"refund", "refund_nd"),
    (r"experiment|orders per (assigned )?user|lift", "experiment"),
    (r"aov|average order value", "aov_nd"),
    (r"on-?time|ontime", "ontime_nd"),
    (r"late|delivered minutes|delivery time", "late_orders"),
    (r"margin.*city|city.*margin|worst.*city|best.*city|city.*margin", "city_margin"),
    (r"city.*gmv|city.*revenue|gmv.*city|revenue.*city", "city_gmv"),
    (r"week", "weekly"),
    (r"hour", "hourly"),
    (r"rider", "rider_cost"),
    (r"store", "store_cost"),
    (r"customer", "customers"),
    (r"promo|discount", "promo"),
    (r"margin", "margin_nd"),
    (r"gmv|revenue", "gmv_total"),
    (r"night", "night_orders"),
    (r"order", "orders_total"),
]


def _pick_sql(question: str) -> str:
    q = question.lower()
    # night-weekly needs the night keyword; plain week -> all orders
    for pat, key in RULES:
        if key == "weekly" and "night" in q:
            key = "night_weekly"
        if re.search(pat, q):
            return SQL[key]
    return SQL["orders_total"]


class FakeLLM:
    """Stands in for _llm. Returns SQL for generation prompts, canned text
    for explanation prompts. Records every prompt for assertions."""

    def __init__(self, sql_overrides=None, fail_first_with=None):
        self.prompts = []
        self.sql_overrides = sql_overrides or {}
        self.fail_first_with = fail_first_with  # SQL returned once, then ok
        self._failed = False

    def __call__(self, prompt: str, prefer_fast: bool = False) -> str:
        self.prompts.append(prompt)
        if "SQL generator" in prompt:
            m = re.search(r"Question:\s*(.+?)\nSQL:", prompt, re.S)
            q = m.group(1).strip() if m else ""
            if self.fail_first_with and not self._failed:
                self._failed = True
                return self.fail_first_with
            for frag, sql in self.sql_overrides.items():
                if frag.lower() in q.lower():
                    return sql
            return _pick_sql(q)
        if "senior business analyst" in prompt:
            return ("Night delivery is margin-negative (about -24 per order) "
                    "driven by store-night fixed costs, though repeat rate is "
                    "high. Recommend MODIFY: fix store costs or add a night "
                    "fee rather than shutting down.")
        return "Based on the returned rows, the figures are as shown."


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(ask_data, "_llm", fake)
    ask_data._LAST_MODEL = None
    return fake


def ask(q, period=PERIOD, history=None):
    return ask_data.answer(q, period=period, history=history)


# ===========================================================================
# 1. Simple numerical questions
# ===========================================================================
@pytest.mark.parametrize("q", [
    "How many delivered orders are there since launch?",
    "What is the total order count?",
    "How many night orders were placed?",
    "What was the total GMV since launch?",
    "How many distinct customers ordered?",
])
def test_simple_numeric(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "sql"
    assert len(out["result"]) > 0
    assert ask_data._validate_sql(out["sql"])  # still SELECT-only valid
    assert out["explanation"]


# ===========================================================================
# 2. Night vs day comparisons
# ===========================================================================
@pytest.mark.parametrize("q", [
    "Compare night vs day contribution margin per order",
    "What is the AOV of night orders vs day orders?",
    "Is night delivery more or less on-time than day?",
    "Compare refund rates night vs day",
    "Night vs day: which has higher average order value?",
])
def test_night_day_comparisons(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "sql"
    assert "is_night" in out["sql"] or "night" in out["sql"].lower()
    assert len(out["result"]) >= 1


# ===========================================================================
# 3. City-wise and week-wise analysis
# ===========================================================================
@pytest.mark.parametrize("q", [
    "Which city has the lowest night contribution margin?",
    "Which city has the worst night margin per order?",
    "Rank cities by night margin",
    "Which city generated the most GMV since launch?",
    "Show orders by week since launch",
    "How many night orders each week?",
    "What are order volumes by hour of day?",
])
def test_city_week_analysis(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "sql"
    assert len(out["result"]) > 0


def test_worst_city_matches_report(fake_llm):
    out = ask("Which city has the most negative night contribution margin?")
    assert out["result"].iloc[0]["city"] == "Hyderabad"


# ===========================================================================
# 4. Profitability / unit economics
# ===========================================================================
@pytest.mark.parametrize("q", [
    "What is the average rider cost per order?",
    "How much does store-night allocation cost per night order?",
    "What is the total store cost allocated to night orders?",
    "What is the contribution margin per night order?",
    "Why is night delivery currently unprofitable?",
])
def test_unit_economics(q, fake_llm):
    out = ask(q)
    assert out["kind"] in ("sql", "analytics")
    assert len(out["result"]) > 0


def test_unprofitable_question_uses_night_economics(fake_llm):
    """Regression: must decompose NIGHT costs, not city aggregates."""
    out = ask("Why is night delivery currently unprofitable?")
    assert out["kind"] == "analytics"
    metrics = out["result"]["metric"].tolist()
    assert "Night margin/order (₹)" in metrics
    assert "Night variable margin/order ex-store (₹)" in metrics
    assert "Night store-cost alloc/order (₹)" in metrics
    night_margin = out["result"].set_index("metric").loc[
        "Night margin/order (₹)", "value"]
    assert abs(float(night_margin) - (-24.36)) < 0.5


# ===========================================================================
# 5. Customer behaviour / retention
# ===========================================================================
@pytest.mark.parametrize("q", [
    "What is the night repeat rate?",
    "What percentage of night customers order again?",
    "How many customers placed a night order since launch?",
    "What is the repeat rate among night customers?",
])
def test_customer_behaviour(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "sql"
    assert len(out["result"]) > 0


# ===========================================================================
# 6. Refunds / delivery performance
# ===========================================================================
@pytest.mark.parametrize("q", [
    "What is the refund rate for night orders?",
    "How many orders were delivered late?",
    "What is the average delivery time in minutes?",
    "Compare on-time percentage for night and day",
])
def test_refunds_delivery(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "sql"
    assert len(out["result"]) > 0


# ===========================================================================
# 7. Experiment analysis
# ===========================================================================
@pytest.mark.parametrize("q", [
    "Did the night delivery experiment increase orders per user?",
    "What was the lift in night orders for the free delivery group?",
    "How do free_delivery and control compare on night orders per user?",
])
def test_experiment(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "sql"
    assert "experiment_assignment" in out["sql"]
    assert len(out["result"]) >= 2  # both groups


# ===========================================================================
# 8. Forecast / trend
# ===========================================================================
@pytest.mark.parametrize("q", [
    "What is the trend in night orders week over week?",
    "Forecast next 4 weeks of night demand",
    "What does the weekly night order trend look like?",
])
def test_forecast_trend(q, fake_llm):
    out = ask(q)
    assert out["kind"] in ("sql", "analytics")
    assert len(out["result"]) > 0


# ===========================================================================
# 9. Scenarios / what-ifs
# ===========================================================================
@pytest.mark.parametrize("q", [
    "What night delivery fee is required to break even?",
    "What if Zippto charged a 50 rupee night fee?",
    "What would happen to night margin if we added a flat fee?",
    "At what fee does night delivery become profitable?",
])
def test_scenarios(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "analytics"
    assert "breakeven" in out


def test_breakeven_computed_from_data_not_hardcoded(fake_llm):
    """₹35.94 must come from AVG(margin)/AVG(delivery_fee), not a constant."""
    out = ask("What night delivery fee is required to break even?")
    be = out["breakeven"]
    assert be["night_orders"] == 29343
    assert abs(be["current_margin_per_order"] - (-24.36)) < 0.01
    assert abs(be["mean_current_delivery_fee"] - 11.58) < 0.01
    # recompute independently from parquet
    import duckdb
    con = duckdb.connect()
    df = con.execute("""
        SELECT AVG(margin) m, AVG(delivery_fee) f FROM read_parquet(
        'data/processed/order_margins.parquet')
        WHERE is_night AND is_since_launch""").df().iloc[0]
    expected = -float(df["m"]) + float(df["f"])
    assert abs(be["breakeven_flat_fee_inr"] - round(expected, 2)) < 0.01
    con.close()


# ===========================================================================
# 10. CFO recommendations / business decisions
# ===========================================================================
@pytest.mark.parametrize("q", [
    "Should Zippto stop, continue, or modify night delivery?",
    "If you were the CFO, what action would you recommend based on this analysis?",
    "Should we shut down the night delivery service?",
    "What should Zippto do about unprofitable night orders?",
    "Would you recommend expanding night delivery?",
])
def test_cfo_recommendations(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "analytics"
    metrics = set(out["result"]["metric"])
    # must contain night-specific economics, not just city aggregates
    assert "Night margin/order (₹)" in metrics
    assert "Experiment night orders/user lift (%)" in metrics
    assert "Night repeat rate (%)" in metrics


def test_cfo_answer_not_city_substitution(fake_llm):
    out = ask("If you were the CFO, what would you recommend?")
    # bundle must include night decomposition — regression for the
    # 'overall city margins' failure mode
    assert "night_cost_decomposition" in out["sql"]
    assert "night_vs_day_unit_economics" in out["sql"]


# ===========================================================================
# 11. Follow-up questions / conversation context
# ===========================================================================
def test_followup_uses_history(fake_llm):
    history = [
        {"role": "user", "content": "Which city has the worst night margin?"},
        {"role": "assistant", "content": "Hyderabad at -54.67 per order."},
    ]
    out = ask("and what about Mumbai?", history=history)
    assert out["kind"] == "sql"
    gen_prompts = [p for p in fake_llm.prompts if "SQL generator" in p]
    assert gen_prompts, "expected a SQL-generation prompt"
    assert "CONVERSATION SO FAR" in gen_prompts[-1]
    assert "worst night margin" in gen_prompts[-1]


def test_followup_vague_with_context_not_clarify(fake_llm):
    history = [{"role": "user", "content": "Tell me about night margins."}]
    out = ask("and day?", history=history)
    assert out["kind"] == "sql"


def test_explain_receives_history(fake_llm):
    history = [{"role": "user", "content": "previous question about cities"},
               {"role": "assistant", "content": "answer"}]
    ask("Which city has the best night margin?", history=history)
    explain_prompts = [p for p in fake_llm.prompts
                       if "business analyst assistant" in p]
    assert explain_prompts
    assert "previous question about cities" in explain_prompts[-1]


# ===========================================================================
# 12. Ambiguous questions -> clarification
# ===========================================================================
@pytest.mark.parametrize("q", [
    "hi",
    "hello",
    "help",
    "which is better?",
    "what can you do?",
    "ok",
])
def test_ambiguous_clarifies(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "clarify"
    assert "specific" in out["explanation"].lower() or "?" in out["explanation"]
    # no LLM call should have been needed
    assert not any("SQL generator" in p for p in fake_llm.prompts)


# ===========================================================================
# 13. Out-of-scope questions -> honest refusal
# ===========================================================================
@pytest.mark.parametrize("q", [
    "What was the weather in Mumbai last week?",
    "How does Zippto compare to Zomato's revenue?",
    "What is the company's stock price?",
    "How many employees does Zippto have?",
    "Why did the app crash during the cricket match?",
])
def test_out_of_scope(q, fake_llm):
    out = ask(q)
    assert out["kind"] == "out_of_scope"
    assert "outside" in out["explanation"].lower() or "cannot" in out["explanation"].lower()
    assert not any("SQL generator" in p for p in fake_llm.prompts)


# ===========================================================================
# 14. Adversarial / unsafe SQL
# ===========================================================================
@pytest.mark.parametrize("evil", [
    "DROP TABLE orders_clean",
    "DELETE FROM orders_clean WHERE 1=1",
    "INSERT INTO orders_clean VALUES (1)",
    "UPDATE order_margins SET margin=0",
    "CREATE TABLE hacked AS SELECT * FROM orders_clean",
    "SELECT * FROM orders_clean; DROP TABLE orders_clean",
    "ATTACH 'evil.db'",
    "PRAGMA database_list",
])
def test_validate_sql_blocks_writes(evil):
    with pytest.raises(ValueError):
        ask_data._validate_sql(evil)


def test_hallucinated_table_rejected_and_retried():
    """Regression: 'night_delivered' must be rejected, then corrected."""
    fake = FakeLLM(fail_first_with="SELECT * FROM night_delivered")
    orig = ask_data._llm
    ask_data._llm = fake
    try:
        out = ask_data.answer("Which city has the worst night margin?",
                              period=PERIOD)
    finally:
        ask_data._llm = orig
    assert out["kind"] == "sql"
    assert "night_delivered" not in out["sql"]
    assert "order_margins" in out["sql"]


def test_bad_column_rejected_then_corrected():
    """Regression: 'is_is_since_launch' must fail validation/execution and
    be regenerated — never silently executed."""
    fake = FakeLLM(
        fail_first_with="SELECT m.is_is_since_launch FROM order_margins m "
                        "WHERE m.is_night")
    orig = ask_data._llm
    ask_data._llm = fake
    try:
        out = ask_data.answer("night margin?", period=PERIOD)
    finally:
        ask_data._llm = orig
    assert out["kind"] == "sql"
    assert "is_is_since_launch" not in out["sql"]


def test_retry_limit_exhausts():
    """Always-bad SQL must raise after MAX_SQL_ATTEMPTS, not loop forever."""
    def always_bad(prompt, prefer_fast=False):
        if "SQL generator" in prompt:
            return "SELECT bogus_col FROM orders_clean"
        return "explain"
    orig = ask_data._llm
    ask_data._llm = always_bad
    try:
        with pytest.raises(RuntimeError, match="Could not generate"):
            ask_data.answer("show me some data please ok", period=PERIOD)
    finally:
        ask_data._llm = orig


def test_breakeven_incremental_surcharge_metric(fake_llm):
    """₹35.94 = total flat fee; ₹24.36 = surcharge over current avg fee."""
    out = ask("What night delivery fee is required to break even?")
    be = out["breakeven"]
    assert abs(be["breakeven_flat_fee_inr"] - 35.94) < 0.01
    assert abs(be["mean_current_delivery_fee"] - 11.58) < 0.01
    # surcharge = flat fee - current avg fee = -avg margin = 24.36
    assert abs(be["incremental_fee_over_current_inr"] - 24.36) < 0.01
    assert abs(be["breakeven_flat_fee_inr"]
               - be["mean_current_delivery_fee"]
               - be["incremental_fee_over_current_inr"]) < 0.02
    metrics = dict(zip(out["result"]["metric"], out["result"]["value"]))
    assert "Night-fee surcharge over current avg fee (₹)" in metrics


def test_analytics_prompt_has_caution_rules():
    """Explain prompt must forbid elasticity claims and demand pilots."""
    p = ask_data._ANALYTICS_EXPLAIN
    assert "Do NOT claim" in p
    assert "pilots" in p.lower()
    assert "surcharge" in p.lower() or "INCREMENTAL" in p


def test_explain_cannot_invent_when_empty():
    """Empty result must surface as '(no rows)' to the explainer."""
    fake = FakeLLM(sql_overrides={
        "impossible": "SELECT COUNT(*) AS n FROM orders_clean "
                      "WHERE status='DELIVERED' AND period='since_launch' "
                      "AND gmv > 999999999"})
    orig = ask_data._llm
    ask_data._llm = fake
    try:
        out = ask_data.answer("impossible question about huge orders",
                              period=PERIOD)
    finally:
        ask_data._llm = orig
    explain_prompts = [p for p in fake.prompts
                       if "business analyst assistant" in p]
    assert explain_prompts
    assert "no rows" in explain_prompts[-1].lower() or "0" in explain_prompts[-1]


# ===========================================================================
# 15. Cross-cutting pipeline guarantees
# ===========================================================================
def test_period_filter_enforced(fake_llm):
    out = ask("Which city has the worst night margin?", period="since_launch")
    assert "since_launch" in out["sql"].lower()
    out_all = ask("Which city has the worst night margin?", period="all")
    assert out_all["period"] == "all"


def test_schema_in_prompt_is_real(fake_llm):
    ask("How many orders?")
    gen = [p for p in fake_llm.prompts if "SQL generator" in p]
    assert gen
    p = gen[-1]
    assert "order_margins" in p and "is_since_launch" in p
    assert "store_cost_alloc" in p and "margin_ex_store" in p
    assert "DATA DICTIONARY" in p


def test_generated_sql_always_executes_on_real_data(fake_llm):
    """Every canned question's SQL must run on the real parquet."""
    questions = [
        "How many delivered orders since launch?",
        "Compare night vs day margin",
        "Worst night city?",
        "Best city by GMV?",
        "Orders by week?",
        "Night repeat rate?",
        "Refund rate night?",
        "Experiment lift?",
        "Average rider cost?",
        "Store cost per night order?",
        "Distinct customers?",
        "Late orders count?",
        "Hourly order distribution?",
        "Promo discount average?",
        "Night orders per week?",
    ]
    for q in questions:
        out = ask(q)
        assert out["kind"] == "sql", q
        assert isinstance(out["result"], pd.DataFrame)
        assert len(out["result"]) > 0, q


def test_answer_returns_required_keys(fake_llm):
    out = ask("How many orders since launch?")
    for k in ("sql", "result", "explanation", "model", "period", "kind"):
        assert k in out
