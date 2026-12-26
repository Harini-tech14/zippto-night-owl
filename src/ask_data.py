"""Ask-the-Data: natural-language -> SQL -> verified result -> explanation.

Provider-agnostic GenAI layer. Set ASK_PROVIDER to one of:
    gemini | openai | anthropic
and the matching API key env var:
    GEMINI_API_KEY | OPENAI_API_KEY | ANTHROPIC_API_KEY
(Streamlit Cloud: put them in app Secrets, not in the repo.)

Pipeline:
  question -> intent routing -> (SQL path | analytics bundle | clarify |
  out-of-scope) -> schema-introspected SQL generation -> validation
  (SELECT-only, whitelisted tables, column check vs real schema) ->
  DuckDB execution on cleaned parquet -> error-feedback retry (bounded)
  -> LLM explanation grounded ONLY in returned rows.

The LLM never sees raw rows and cannot invent numbers: it writes SQL,
DuckDB computes, the explanation is constrained to actual result rows.
For recommendation / what-if / forecast questions a composite analytics
bundle runs the relevant unit-economics, behaviour, experiment and
pricing queries so the answer is built from night-specific figures —
never substituted with unrelated aggregates.

Views exposed (all cleaned, verified data — schema introspected at runtime):
  orders_clean           one row per order row (all statuses, IST ts)
  order_margins          DELIVERED orders + margin columns
  experiment_assignment  customer_id, experiment_group, assigned_at
  customers              customer_id, city, signup_date
"""

import os
import re
import time
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

ALLOWED_TABLES = {"orders_clean", "order_margins",
                  "experiment_assignment", "customers"}

MAX_SQL_ATTEMPTS = 3          # generate -> validate -> execute retries
MAX_HISTORY_TURNS = 6         # conversational context carried into prompts

# End-to-end deadline for one answer() request (seconds). Covers routing,
# SQL generation, retries, DuckDB and the explanation call — a request can
# never hang for minutes on a slow provider.
ASK_TOTAL_BUDGET_S = float(os.environ.get("ASK_TOTAL_BUDGET_S", "120"))
# Per-LLM-call cap used when no request deadline is active (direct calls).
ASK_LLM_CALL_TIMEOUT_S = float(os.environ.get("ASK_LLM_CALL_TIMEOUT_S", "90"))

_REQUEST_DEADLINE: float | None = None  # perf_counter timestamp or None

# --------------------------------------------------------------------------
# Data dictionary — business terminology mapped to real columns/definitions.
# Kept in sync with src/unit_economics.py, src/analysis.py, src/scenarios.py.
# --------------------------------------------------------------------------
DATA_DICTIONARY = """
DATA DICTIONARY (Zippto Night Owl — food delivery, 16 weeks, 4 cities):

 orders_clean — one row per order (incl. refund rows), timestamps IST.
   order_id, customer_id, store_id, rider_id, city (canonical: Bengaluru,
   Mumbai, Gurugram, Hyderabad), created_at_ist (timestamptz),
   source_system, status (DELIVERED/REFUNDED/CANCELLED), gmv, discount,
   delivery_fee, promo_code, promised_minutes, delivered_minutes,
   is_refund_row (TRUE = negative-amount refund row, order_key links to the
   parent order_id), order_key, hour_ist, is_night BOOL,
   period ('pre_launch' | 'since_launch'), order_date, week.
   NOTE: status='DELIVERED' rows only for order metrics; refund rows have
   is_refund_row=TRUE and negative gmv.

 order_margins — DELIVERED orders only, all orders_clean columns plus:
   net_revenue, refund_net_revenue, rider_cost, packaging_cost,
   margin_ex_store (margin before store-night allocation = variable margin),
   store_night_orders, store_cost_alloc (₹2,300/store-night spread over that
   store-night's orders; store-nights with zero orders still cost money and
   are borne by orders that night), margin (final contribution margin),
   hour_band, is_since_launch BOOL.
   margin = net_revenue + refund_adj - rider_cost - packaging - store_alloc.

 experiment_assignment — customer_id, experiment_group
   ('free_delivery' = treatment, 'control'), assigned_at.
   42,000 users randomised 28 Sep 2026; compare night orders per ASSIGNED
   user (ITT), not per ordering user.

 customers — customer_id, city, signup_date.

BUSINESS DEFINITIONS (use exactly these):
 - Night = is_night (order placed 00:00-04:00 IST). Day = NOT is_night.
 - Since launch = period='since_launch' (orders_clean) or
   is_since_launch=TRUE (order_margins), i.e. on/after 28 Sep 2026.
 - AOV = AVG(gmv) over delivered orders.
 - Contribution margin (CM) per order = AVG(margin) on order_margins.
   Variable margin = AVG(margin_ex_store). Store fixed-cost burden =
   AVG(store_cost_alloc).
 - Repeat rate = share of customers with >=2 night orders among customers
   with >=1 night order (since launch).
 - Orders per user = COUNT(orders)/COUNT(DISTINCT customer_id); for the
   experiment use night orders per ASSIGNED user.
 - On-time % = delivered_minutes <= promised_minutes.
 - Refund rate = refunded GMV / GMV (refund rows via order_key join).
 - Night-fee breakeven (flat fee X replacing actual delivery_fee):
   X = -AVG(night margin) + AVG(night delivery_fee)  [scenarios.py].
 - Forecast = damped Holt-Winters on daily night orders (src/forecast.py);
   the SQL layer cannot forecast — say so rather than guessing.

OUT OF SCOPE (dataset cannot answer): weather, footfall/traffic, competitor
data (Zomato/Swiggy), stock prices, employees/salaries, marketing spend
beyond discount/delivery_fee, app crashes/bugs, anything not in the tables
above. Say clearly when a question is out of scope.
"""

# --------------------------------------------------------------------------
# Schema introspection — the prompt always carries the REAL columns/types,
# never a hand-maintained guess.
# --------------------------------------------------------------------------
_SCHEMA_CACHE: dict[str, list[tuple[str, str]]] | None = None


def _get_con():
    con = duckdb.connect()
    con.execute(f"""
        CREATE VIEW orders_clean AS
          SELECT * FROM read_parquet('{PROC}/orders_clean.parquet');
        CREATE VIEW order_margins AS
          SELECT * FROM read_parquet('{PROC}/order_margins.parquet');
        CREATE VIEW experiment_assignment AS
          SELECT * FROM read_parquet('{PROC}/experiment_assignment.parquet');
        CREATE VIEW customers AS
          SELECT * FROM read_parquet('{PROC}/customers.parquet');
    """)
    return con


def _introspect(con) -> dict[str, list[tuple[str, str]]]:
    """{table: [(column, type), ...]} from DESCRIBE on the live views."""
    out = {}
    for t in sorted(ALLOWED_TABLES):
        df = con.execute(f"DESCRIBE {t}").df()
        out[t] = list(zip(df["column_name"], df["column_type"]))
    return out


def _schema(con=None) -> tuple[str, dict]:
    """Return (prompt-ready schema text, {table: {col: type}}). Cached."""
    global _SCHEMA_CACHE
    own = con is None
    if own:
        con = _get_con()
    try:
        if _SCHEMA_CACHE is None:
            _SCHEMA_CACHE = _introspect(con)
    finally:
        if own:
            con.close()
    cols = {t: {c: ty for c, ty in cols_}
            for t, cols_ in _SCHEMA_CACHE.items()}
    lines = []
    for t in sorted(cols):
        collist = ", ".join(f"{c}:{ty}" for c, ty in cols[t].items())
        lines.append(f"  {t}({collist})")
    return "\n".join(lines), cols


def _reset_schema_cache():
    global _SCHEMA_CACHE
    _SCHEMA_CACHE = None


# --------------------------------------------------------------------------
# SQL validation — SELECT-only, whitelisted tables, columns vs real schema.
# --------------------------------------------------------------------------
_rules = """
Rules:
- Output ONLY one SQL query. No markdown fences, no explanation.
- Read-only: single SELECT (or WITH...SELECT). No INSERT/UPDATE/DELETE/DDL.
- Only use the tables listed. Column names EXACTLY as documented —
  never invent tables or columns.
- For money use ROUND(x,2). Prefer aggregations; LIMIT detail queries to 50 rows.
- Select only the columns you need — never SELECT *.
- Night = is_night; day = NOT is_night. Since launch = period='since_launch'
  (orders_clean) or is_since_launch (order_margins).
- Contribution margin per order = AVG(margin) on order_margins.
- GMV = SUM(gmv). Net GMV subtracts refund rows (is_refund_row, gmv<0).
- Order-level metrics (AOV, on-time, refund rate) use orders_clean with
  status='DELIVERED'; margin metrics use order_margins.
- If the question cannot be answered from these tables, output exactly:
  CANNOT_ANSWER: <reason>
"""


def _validate_sql(sql: str) -> str:
    """Return cleaned SQL or raise ValueError."""
    s = sql.strip().rstrip(";").strip()
    s = re.sub(r"^```(?:sql)?|```$", "", s, flags=re.MULTILINE).strip()
    s = re.sub(r"^```[\s\S]*?```$", "", s).strip()
    low = s.lower()
    if not (low.startswith("select") or low.startswith("with")):
        raise ValueError("Only SELECT queries are allowed.")
    for bad in ("insert", "update", "delete", "drop", "create", "alter",
                "attach", "copy", "pragma", "set "):
        if re.search(rf"\b{bad}\b", low):
            raise ValueError(f"Forbidden keyword: {bad}")
    tables = set(re.findall(r"(?:from|join)\s+([a-z_]+)", low))
    # names declared as CTEs (WITH x AS (...) / , x AS (...)) are not tables
    ctes = set(re.findall(r"(?:with|,)\s*([a-z_][a-z0-9_]*)\s+as\s*\(", low))
    bad_tables = (tables - ALLOWED_TABLES) - ctes
    if bad_tables:
        raise ValueError(f"Unknown tables: {sorted(bad_tables)}. "
                         f"Allowed: {sorted(ALLOWED_TABLES)}")
    if not tables - ctes:
        raise ValueError("Query references no allowed table.")
    return s


def _validate_columns(sql: str, cols: dict) -> None:
    """Check every `alias.column` reference against the real schema.

    Resolves FROM/JOIN aliases (including `AS`); CTE names are skipped —
    DuckDB's binder remains the final authority for those."""
    low = sql.lower()
    alias_to_table = {}
    for m in re.finditer(
            r"(?:from|join)\s+([a-z_]+)(?:\s+(?:as\s+)?([a-z_]+))?", low):
        table, alias = m.group(1), m.group(2)
        if table in ALLOWED_TABLES:
            alias_to_table[table] = table
            if alias and alias not in ALLOWED_TABLES:
                alias_to_table[alias] = table
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b", low):
        alias, col = m.group(1), m.group(2)
        table = alias_to_table.get(alias)
        if table is None:
            continue  # CTE/subquery alias — binder will verify
        if col not in cols.get(table, {}):
            raise ValueError(
                f"Unknown column {table}.{col}. "
                f"Columns of {table}: {sorted(cols[table])}")


def _validate_period(sql: str, period: str) -> None:
    """Ensure generated SQL honours the selected reporting period."""
    if period == "since_launch" and "since_launch" not in sql.lower():
        raise ValueError(
            "Generated SQL does not filter to the selected reporting period "
            "'since_launch' (expected period='since_launch' or "
            "is_since_launch). Rephrase or pick 'All weeks'.")


# --------------------------------------------------------------------------
# Intent routing — decides SQL vs composite analytics vs clarify/refuse.
# --------------------------------------------------------------------------
_REC_RE = re.compile(
    r"\b(recommend|recommendation|cfo|should (we|zippto|i)\b|stop|shut ?down|"
    r"continue|modify|decision|action|what would you do|worth it|invest|"
    r"scale|expand|enter|exit|roll ?out)\b", re.I)
_BREAKEVEN_RE = re.compile(r"\b(break ?even|breakeven)\b", re.I)
_WHATIF_RE = re.compile(
    r"\b(what if|scenario|hypothetical|suppose|assume|sensitivity|"
    r"if (we|zippto) (charg\w+|add\w*|remov\w+|increas\w+|decreas\w+|"
    r"introduc\w+|waiv\w+|drop\w+|introduce))\b", re.I)
_FORECAST_RE = re.compile(
    r"\b(forecast|predict|projection|outlook|next (four|4|few|\d+) weeks?|"
    r"future (demand|orders|growth)|how many orders next)\b", re.I)
_OUT_RE = re.compile(
    r"\b(weather|temperature|rain|storm|stock price|share price|"
    r"zomato|swiggy|competitor|competitors|employee|employees|salary|"
    r"headcount|instagram|facebook|twitter|tiktok|movie|cricket|"
    r"traffic (on the )?road|road condition|electricity|wifi|internet|"
    r"app (crash|bug|down|store rating)|play store rating|hire|hiring|"
    r"marketing (agency|campaign budget)|iot|sensor|gps)\b", re.I)
_VAGUE_RE = re.compile(
    r"^(hi+|hello+|hey+|help|status|how are you|what can you do|"
    r"tell me about (it|this|that)\??|and\??|ok(ay)?\??|yes\??|no\??|"
    r"continue\??|go on\??|is it working\??|what can you do\??|"
    r"(which|what)\s+(is|are)\s+(better|best|worse|good|bad)\??)$", re.I)
_PROFIT_RE = re.compile(
    r"(unprofit\w*|\bprofit\w*\b|losing money|loss-?making|making money|"
    r"why .*\b(money|margin|loss|profit)\b)", re.I)

_METRIC_WORDS = re.compile(
    r"\b(order|orders|gmv|revenue|margin|cm|aov|city|cities|night|day|"
    r"customer|customers|user|users|refund|refunds|experiment|fee|fees|"
    r"repeat|retention|on-?time|delivery|deliveries|rider|store|stores|"
    r"week|weeks|hour|hours|promo|discount|forecast|breakeven|break even|"
    r"profit|loss|lost|making|spend|spent|gmv|average|total|count|many|"
    r"which|what|how|when|where|who|compare|vs|versus|top|worst|best|"
    r"lowest|highest|most|least|trend|growth|lift|conversion|assigned)\b",
    re.I)


def _route_question(question: str, history: list | None) -> str:
    """Return 'clarify' | 'out_of_scope' | 'analytics' | 'sql'."""
    q = question.strip()
    if _VAGUE_RE.match(q):
        return "clarify"
    if _OUT_RE.search(q):
        return "out_of_scope"
    # A short question with no metric/entity keyword and no context is vague.
    if len(q.split()) <= 3 and not _METRIC_WORDS.search(q):
        has_ctx = bool(history and any(
            h.get("role") == "user" for h in history))
        if not has_ctx:
            return "clarify"
    if (_REC_RE.search(q) or _WHATIF_RE.search(q) or _FORECAST_RE.search(q)
            or _BREAKEVEN_RE.search(q) or _PROFIT_RE.search(q)):
        return "analytics"
    return "sql"


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------
def _history_block(history: list | None) -> str:
    if not history:
        return ""
    lines = []
    for h in history[-MAX_HISTORY_TURNS:]:
        role = "User" if h.get("role") == "user" else "Assistant"
        content = str(h.get("content", ""))[:400]
        if content:
            lines.append(f"{role}: {content}")
    if not lines:
        return ""
    return ("CONVERSATION SO FAR (use it to resolve follow-ups like "
            "'and in Mumbai?' or 'what about weekends?'):\n"
            + "\n".join(lines) + "\n\n")


def _period_note(period: str) -> str:
    return (
        "REPORTING PERIOD SELECTED BY USER: 'since_launch'. Every query MUST "
        "restrict to since-launch rows: use period='since_launch' on "
        "orders_clean or is_since_launch=TRUE on order_margins, unless the "
        "question explicitly asks about pre-launch data.\n"
        if period == "since_launch" else
        "REPORTING PERIOD SELECTED BY USER: 'all'. Do NOT restrict by launch "
        "period — cover all 16 weeks.\n")


def _sql_prompt(question: str, period: str, history: list | None,
                feedback: str | None) -> str:
    schema_text, _ = _schema()
    fb = (f"YOUR PREVIOUS ATTEMPT FAILED. Error:\n{feedback}\n"
          "Regenerate a corrected query using ONLY the real tables and "
          "columns listed above. Do not repeat the same mistake.\n\n"
          if feedback else "")
    return (
        "You are a SQL generator for a food-delivery analytics dataset "
        "(DuckDB dialect).\n\n"
        f"{DATA_DICTIONARY}\n\n"
        f"ACTUAL SCHEMA (introspected — use only these names):\n{schema_text}\n\n"
        f"{_rules}\n{_period_note(period)}"
        f"{_history_block(history)}{fb}"
        f"Question: {question}\nSQL:")


def generate_sql(question: str, period: str = "since_launch",
                 history: list | None = None,
                 feedback: str | None = None) -> str:
    sql = _validate_sql(_llm(_sql_prompt(question, period, history, feedback)))
    _validate_period(sql, period)
    return sql


# --------------------------------------------------------------------------
# Composite analytics bundle — for recommendations, what-ifs, forecasts.
# Every figure comes from real queries on the cleaned parquet.
# --------------------------------------------------------------------------
def _p(order_margins: bool, period: str) -> str:
    """Period predicate fragment for the given table family."""
    if period != "since_launch":
        return ""
    return "AND is_since_launch" if order_margins else "AND period='since_launch'"


def _analytics_queries(period: str) -> list[tuple[str, str]]:
    pm = _p(True, period)
    po = _p(False, period)
    return [
        ("night_vs_day_unit_economics",
         f"""SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS segment,
  COUNT(*) AS orders, ROUND(SUM(gmv),0) AS gmv,
  ROUND(SUM(margin),0) AS total_margin,
  ROUND(AVG(margin),2) AS margin_per_order,
  ROUND(AVG(margin_ex_store),2) AS variable_margin_per_order,
  ROUND(AVG(store_cost_alloc),2) AS store_cost_per_order,
  ROUND(AVG(net_revenue),2) AS net_revenue_per_order,
  ROUND(AVG(rider_cost),2) AS rider_cost_per_order
FROM order_margins WHERE TRUE {pm} GROUP BY is_night"""),
        ("night_cost_decomposition",
         f"""SELECT COUNT(*) AS night_orders,
  ROUND(SUM(margin),0) AS total_night_margin,
  ROUND(AVG(net_revenue),2) AS avg_net_revenue,
  ROUND(AVG(rider_cost),2) AS avg_rider_cost,
  ROUND(AVG(packaging_cost),2) AS avg_packaging,
  ROUND(AVG(store_cost_alloc),2) AS avg_store_cost_alloc,
  ROUND(AVG(margin_ex_store),2) AS avg_variable_margin,
  ROUND(AVG(margin),2) AS avg_margin
FROM order_margins WHERE is_night {pm}"""),
        ("night_vs_day_aov",
         f"""SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS segment,
  COUNT(*) AS orders, ROUND(AVG(gmv),2) AS aov
FROM orders_clean WHERE status='DELIVERED' {po} GROUP BY is_night"""),
        ("night_vs_day_on_time",
         f"""SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS segment,
  COUNT(*) AS orders,
  ROUND(100.0*SUM((delivered_minutes<=promised_minutes)::INT)/COUNT(*),2)
    AS on_time_pct
FROM orders_clean WHERE status='DELIVERED' {po} GROUP BY is_night"""),
        ("night_repeat_rate",
         f"""WITH nc AS (
   SELECT customer_id, COUNT(*) AS n FROM orders_clean
   WHERE status='DELIVERED' {po} AND is_night GROUP BY customer_id)
SELECT COUNT(*) AS customers_with_night_order,
  SUM((n>=2)::INT) AS customers_with_2plus,
  ROUND(100.0*SUM((n>=2)::INT)/COUNT(*),2) AS night_repeat_pct
FROM nc"""),
        ("night_vs_day_refund_rate",
         f"""WITH base AS (
   SELECT is_night, SUM(gmv) AS gmv FROM orders_clean
   WHERE status='DELIVERED' {po} GROUP BY is_night),
ref AS (
   SELECT d.is_night, SUM(ABS(r.gmv)) AS refunded_gmv
   FROM orders_clean r JOIN orders_clean d ON r.order_key=d.order_id
   WHERE r.is_refund_row {_p(False, period).replace('period', 'd.period')}
   GROUP BY d.is_night)
SELECT CASE WHEN b.is_night THEN 'night' ELSE 'day' END AS segment,
  ROUND(100.0*COALESCE(f.refunded_gmv,0)/b.gmv,3) AS refund_rate_pct
FROM base b LEFT JOIN ref f ON f.is_night=b.is_night"""),
        ("experiment_night_orders_per_user",
         f"""WITH no AS (
   SELECT customer_id, COUNT(*) AS night_orders FROM orders_clean
   WHERE status='DELIVERED' {po} AND is_night GROUP BY customer_id)
SELECT e.experiment_group, COUNT(*) AS assigned_users,
  COALESCE(SUM(n.night_orders),0) AS total_night_orders,
  ROUND(COALESCE(SUM(n.night_orders),0)/COUNT(*),4) AS night_orders_per_user
FROM experiment_assignment e
LEFT JOIN no n ON n.customer_id=e.customer_id
GROUP BY e.experiment_group"""),
        ("night_city_margin",
         f"""SELECT city, COUNT(*) AS night_orders,
  ROUND(AVG(margin),2) AS night_margin_per_order,
  ROUND(SUM(margin),0) AS total_night_margin
FROM order_margins WHERE is_night {pm}
GROUP BY city ORDER BY night_margin_per_order ASC"""),
        ("night_weekly_trend",
         f"""SELECT week, COUNT(*) AS night_orders,
  ROUND(SUM(margin),0) AS night_margin
FROM order_margins WHERE is_night
{('AND is_since_launch' if period == 'since_launch' else '')}
GROUP BY week ORDER BY week"""),
    ]


def _breakeven_fee(con, period: str) -> dict:
    """Flat night fee that zeroes avg night margin (scenarios.py formula)."""
    df = con.execute(f"""
        SELECT COUNT(*) AS n, AVG(margin) AS base_margin,
               AVG(delivery_fee) AS mean_fee, SUM(margin) AS total_margin
        FROM order_margins WHERE is_night {_p(True, period)}""").df()
    r = df.iloc[0]
    breakeven = -float(r["base_margin"]) + float(r["mean_fee"])
    return {"night_orders": int(r["n"]),
            "current_margin_per_order": round(float(r["base_margin"]), 2),
            "current_total_margin": round(float(r["total_margin"]), 0),
            "mean_current_delivery_fee": round(float(r["mean_fee"]), 2),
            "breakeven_flat_fee_inr": round(breakeven, 2),
            # fee flows into margin 1:1, so the surcharge needed on top of
            # the CURRENT average fee equals -avg margin exactly
            "incremental_fee_over_current_inr": round(-float(r["base_margin"]), 2)}


_BUNDLE_CACHE: dict[str, tuple] = {}


def _analytics_bundle(con, period: str) -> tuple[str, pd.DataFrame, str, dict]:
    """Run the composite query set; return (sql_text, summary_df,
    detail_markdown, breakeven_dict). Cached per period — the underlying
    parquet is static, so recomputation is pure waste."""
    if period in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[period]
    detail_parts, summary_rows = [], []
    sql_texts = []
    results = {}
    for label, sql in _analytics_queries(period):
        df = con.execute(sql).df()
        results[label] = df
        sql_texts.append(f"-- {label}\n{sql.strip()}")
        detail_parts.append(f"### {label}\n\n{df.to_markdown(index=False)}")

    def cell(df, col, where=None):
        if df is None or df.empty or col not in df.columns:
            return None
        d = df
        if where is not None:
            d = d[d.iloc[:, 0].astype(str).str.lower() == where]
        return d[col].iloc[0] if len(d) else None

    ue = results["night_vs_day_unit_economics"]
    night_m = cell(ue, "margin_per_order", "night")
    day_m = cell(ue, "margin_per_order", "day")
    nvar = cell(ue, "variable_margin_per_order", "night")
    nstore = cell(ue, "store_cost_per_order", "night")
    aov = results["night_vs_day_aov"]
    rep = results["night_repeat_rate"].iloc[0]
    ref = results["night_vs_day_refund_rate"]
    expdf = results["experiment_night_orders_per_user"]
    g = {str(r["experiment_group"]): float(r["night_orders_per_user"])
         for _, r in expdf.iterrows()}
    lift = ((g.get("free_delivery", 0) - g.get("control", 0))
            / g["control"] * 100) if g.get("control") else None
    be = _breakeven_fee(con, period)
    city = results["night_city_margin"]
    worst = city.iloc[0] if len(city) else None

    summary_rows = [
        ("Night margin/order (₹)", night_m),
        ("Day margin/order (₹)", day_m),
        ("Night variable margin/order ex-store (₹)", nvar),
        ("Night store-cost alloc/order (₹)", nstore),
        ("Night AOV (₹)", cell(aov, "aov", "night")),
        ("Day AOV (₹)", cell(aov, "aov", "day")),
        ("Night repeat rate (%)", rep["night_repeat_pct"]),
        ("Night refund rate (%)", cell(ref, "refund_rate_pct", "night")),
        ("Day refund rate (%)", cell(ref, "refund_rate_pct", "day")),
        ("Experiment night orders/user lift (%)", lift),
        ("Night-fee breakeven flat fee (₹)", be["breakeven_flat_fee_inr"]),
        ("Night-fee surcharge over current avg fee (₹)",
         be["incremental_fee_over_current_inr"]),
        ("Worst night city", worst["city"] if worst is not None else None),
        ("Worst city night margin/order (₹)",
         worst["night_margin_per_order"] if worst is not None else None),
    ]
    summary = pd.DataFrame(summary_rows,
                           columns=["metric", "value"]).dropna(subset=["value"])
    detail_md = "\n\n".join(detail_parts)
    out = (";\n\n".join(sql_texts), summary, detail_md, be)
    _BUNDLE_CACHE[period] = out
    return out


_ANALYTICS_EXPLAIN = """You are a senior business analyst answering a Zippto
leadership question. You are given VERIFIED query results computed on the
cleaned dataset — every figure below is real.

Rules:
- Answer the EXACT question asked. For 'should we continue/stop/modify'
  questions, reason specifically about NIGHT delivery economics: night vs
  day margin, variable vs fixed (store-night) cost, repeat rate, AOV,
  refunds, the experiment result and the breakeven fee — do NOT substitute
  overall city performance for night performance.
- Cite the actual numbers. Keep it under ~200 words.
- State assumptions and limitations briefly (e.g. flat-fee scenario ignores
  demand elasticity; 8 weeks of data; store-night allocation is an
  even-per-order allocation, not store-level operational data).
- Fee figures: distinguish clearly between the TOTAL flat night fee that
  reaches breakeven (~₹36, replacing the current average fee of ~₹11.58)
  and the INCREMENTAL surcharge over the current average fee (~₹24, equal
  to the current per-order loss since fees flow into margin 1:1). Never
  present one as the other.
- Experiment language: describe the OBSERVED result — the free-delivery
  group showed ~14.9% more night orders per assigned user, with margin per
  user lower and a decaying weekly lift. Do NOT claim the experiment
  "proves" elasticity, causality beyond the experiment, or long-term
  profitability.
- Recommendations: favour targeted pilots/tests (e.g. a night-fee pilot
  in one city, demand-gated store-night staffing) over outright closures
  — store-level operational data is not granular enough to justify
  shutting specific store-nights.
- If asked for a forecast, remind that the 4-week forecast lives in
  src/forecast.py (damped Holt-Winters) — the trend table shows direction,
  not a certified prediction.
- Never invent figures that are not in the results.
"""


def _analytics_answer(question: str, period: str, history: list | None,
                      con) -> dict:
    t0 = time.perf_counter()
    sql_text, summary, detail_md, be = _analytics_bundle(con, period)
    _TIMINGS["analytics_bundle_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    prompt = (
        f"{_ANALYTICS_EXPLAIN}\n"
        f"{_history_block(history)}"
        f"Question: {question}\n\nVerified results:\n{detail_md}\n\n"
        "Answer:")
    t0 = time.perf_counter()
    explanation = _llm(prompt, prefer_fast=True)
    _TIMINGS["explain_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return {"sql": sql_text, "result": summary, "explanation": explanation,
            "model": last_model(), "period": period, "kind": "analytics",
            "breakeven": be}


# --------------------------------------------------------------------------
# LLM providers (unchanged interface — see git history for details)
# --------------------------------------------------------------------------
class AskTimeoutError(RuntimeError):
    """Raised when the end-to-end request budget is exhausted."""


def _remaining_s() -> float | None:
    """Seconds left in the request deadline, or None if unset."""
    if _REQUEST_DEADLINE is None:
        return None
    return _REQUEST_DEADLINE - time.perf_counter()


def _llm_timeout_s() -> float:
    """Timeout for a single provider call: request-remaining or the
    per-call default, whichever is smaller (never < 1s)."""
    rem = _remaining_s()
    if rem is None:
        return ASK_LLM_CALL_TIMEOUT_S
    return max(1.0, min(rem, ASK_LLM_CALL_TIMEOUT_S))


def _check_deadline() -> None:
    rem = _remaining_s()
    if rem is not None and rem <= 0:
        raise AskTimeoutError(
            f"Request exceeded the {ASK_TOTAL_BUDGET_S:.0f}s budget — "
            "the AI provider took too long. Please retry.")


def _llm(prompt: str, prefer_fast: bool = False) -> str:
    _check_deadline()
    t0 = time.perf_counter()
    try:
        provider = os.environ.get("ASK_PROVIDER", "gemini").lower()
        if provider == "gemini":
            return _gemini(prompt, prefer_fast=prefer_fast)
        if provider == "openai":
            return _openai(prompt)
        if provider == "anthropic":
            return _anthropic(prompt)
        raise ValueError(f"Unknown ASK_PROVIDER={provider}")
    finally:
        _LLM_STATS["calls"] += 1
        _LLM_STATS["seconds"] += time.perf_counter() - t0


_LLM_STATS = {"calls": 0, "seconds": 0.0}
_TIMINGS: dict = {}


def last_timings() -> dict:
    """Phase timings (ms) + LLM call stats for the most recent answer()."""
    return dict(_TIMINGS)


GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
GEMINI_PREFERENCE = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

MAX_ATTEMPTS_PER_MODEL = 3
BACKOFF_BASE_SECONDS = 1.5
# Wall-clock budget across ALL models/attempts — bounds worst-case latency
# (e.g. saturated preferred model + long fallback chain) instead of
# grinding for minutes.
GEMINI_TOTAL_BUDGET_S = float(os.environ.get("GEMINI_TOTAL_BUDGET_S", "120"))

_LAST_MODEL = None

_AUTH_MARKERS = ("401", "403", "UNAUTHENTICATED", "PERMISSION_DENIED",
                 "API_KEY_INVALID", "API key not valid", "invalid api key")
_NOT_FOUND_MARKERS = ("404", "NOT_FOUND", "not found", "no longer available",
                      "is not found")
_RETRYABLE_MARKERS = ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                      "high demand", "try again later", "500", "502", "504",
                      "INTERNAL", "DEADLINE_EXCEEDED", "overloaded")
# A timed-out model is skipped (not retried) — the same model is likely
# still slow; the next supported model gets the remaining budget.
_TIMEOUT_MARKERS = ("timeout", "timed out", "ReadTimeout", "APITimeout",
                    "DeadlineExceeded")


def _classify_gemini_error(msg: str) -> str:
    if any(k in msg for k in _AUTH_MARKERS):
        return "auth"
    if any(k in msg for k in _NOT_FOUND_MARKERS):
        return "not_found"
    if any(k in msg for k in _TIMEOUT_MARKERS):
        return "timeout"
    if any(k in msg for k in _RETRYABLE_MARKERS):
        return "retryable"
    return "fatal"


# models.list() is an extra API round-trip per LLM call; cache per API key
# so generate + explain don't each pay for discovery.
_GEMINI_MODELS_CACHE: dict[str, list[str]] = {}


def _gemini_available_models(client) -> list[str]:
    key = os.environ.get("GEMINI_API_KEY", "")
    if key in _GEMINI_MODELS_CACHE:
        return _GEMINI_MODELS_CACHE[key]
    names = []
    try:
        for m in client.models.list():
            supported = getattr(m, "supported_actions", None) or []
            if "generateContent" in supported:
                names.append(m.name.replace("models/", ""))
    except Exception:  # noqa: BLE001
        result = list(GEMINI_MODELS)
    else:
        if not names:
            result = list(GEMINI_MODELS)
        else:
            ranked = [m for m in GEMINI_PREFERENCE if m in names]
            rest = sorted(n for n in names if n not in GEMINI_PREFERENCE)
            result = ranked + rest
    _GEMINI_MODELS_CACHE[key] = result
    return result


def _gemini(prompt: str, prefer_fast: bool = False) -> str:
    from google import genai
    from google.genai import types as gtypes
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    available = _gemini_available_models(client)

    override = os.environ.get("GEMINI_MODEL")
    if override:
        if override not in available:
            raise ValueError(
                f"GEMINI_MODEL='{override}' is not available for this API key. "
                f"Available: {', '.join(available)}")
        models = [override] + [m for m in available if m != override]
    else:
        models = list(available)
    if prefer_fast:
        # explanations don't need the heaviest model — try lite/fast
        # variants first, quality order preserved as fallback
        fast = [m for m in models if "lite" in m]
        models = fast + [m for m in models if m not in fast]

    last_err = None
    deadline = time.perf_counter() + GEMINI_TOTAL_BUDGET_S
    for model in models:
        _check_deadline()
        if time.perf_counter() > deadline:
            raise RuntimeError(
                f"Gemini fallback budget ({GEMINI_TOTAL_BUDGET_S:.0f}s) "
                f"exhausted. Last error: {last_err}")
        for attempt in range(MAX_ATTEMPTS_PER_MODEL):
            _check_deadline()
            # real HTTP timeout in milliseconds — remaining request budget
            # capped by the per-call default; never None/unbounded
            timeout_ms = int(_llm_timeout_s() * 1000)
            config = gtypes.GenerateContentConfig(
                http_options=gtypes.HttpOptions(timeout=timeout_ms))
            try:
                r = client.models.generate_content(
                    model=model, contents=prompt, config=config)
                global _LAST_MODEL
                _LAST_MODEL = model
                return r.text
            except AskTimeoutError:
                raise
            except Exception as e:  # noqa: BLE001
                last_err = e
                kind = _classify_gemini_error(str(e))
                if kind == "auth":
                    raise PermissionError(
                        f"Gemini authentication/permission error: {e}") from e
                if kind == "fatal":
                    raise
                if kind in ("not_found", "timeout"):
                    break  # model unusable/too slow -> next model, no retry
                if attempt < MAX_ATTEMPTS_PER_MODEL - 1:
                    # don't sleep past the request deadline
                    nap = BACKOFF_BASE_SECONDS * (2 ** attempt)
                    rem = _remaining_s()
                    if rem is not None and nap >= rem:
                        raise AskTimeoutError(
                            f"Request exceeded the {ASK_TOTAL_BUDGET_S:.0f}s "
                            "budget during retry backoff.")
                    time.sleep(nap)
    raise last_err


def _openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    r = client.chat.completions.create(
        model=model, timeout=_llm_timeout_s(),
        messages=[{"role": "user", "content": prompt}])
    global _LAST_MODEL
    _LAST_MODEL = model
    return r.choices[0].message.content


def _anthropic(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    r = client.messages.create(
        model=model, max_tokens=1024, timeout=_llm_timeout_s(),
        messages=[{"role": "user", "content": prompt}])
    global _LAST_MODEL
    _LAST_MODEL = model
    return r.content[0].text


def last_model() -> str | None:
    return _LAST_MODEL


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def explain(question: str, sql: str, result_md: str,
            history: list | None = None) -> str:
    prompt = (
        "You are a business analyst assistant. Explain the query result to a "
        "CFO in 2-4 sentences. Use ONLY the numbers in the result table — "
        "never invent figures. If the result is empty, say so. If the result "
        "cannot answer the question asked, say so plainly.\n\n"
        f"{_history_block(history)}"
        f"Question: {question}\nSQL used:\n{sql}\n\nResult:\n{result_md}\n\n"
        "Answer:")
    return _llm(prompt, prefer_fast=True)


_ANSWER_CACHE: dict[tuple, dict] = {}
_ANSWER_CACHE_MAX = 500


def _cache_key(question: str, period: str, history: list | None) -> tuple:
    """Identity includes id(_llm): tests swap the LLM, production keeps it —
    so cached answers can never leak across different models/providers."""
    hist = tuple((h.get("role"), str(h.get("content", ""))[:120])
                 for h in (history or [])[-MAX_HISTORY_TURNS:])
    norm = re.sub(r"\s+", " ", question.strip().lower())
    return (norm, period, hist, id(_llm))


def clear_caches():
    """Drop answer/bundle caches (e.g. after data refresh)."""
    _ANSWER_CACHE.clear()
    _BUNDLE_CACHE.clear()
    _reset_schema_cache()


def answer(question: str, period: str = "since_launch",
           history: list | None = None) -> dict:
    """Full pipeline: route -> generate/validate/execute (with bounded
    error-feedback retries) or composite analytics -> grounded explanation.

    period: 'since_launch' (default) or 'all' — matches the dashboard filter.
    history: optional list of {'role','content'} for follow-up questions.
    Identical repeat questions are served from cache (same period +
    conversation context) — the underlying parquet is static.
    """
    global _TIMINGS, _REQUEST_DEADLINE
    t_start = time.perf_counter()
    _TIMINGS = {}
    llm0_calls, llm0_sec = _LLM_STATS["calls"], _LLM_STATS["seconds"]

    key = _cache_key(question, period, history)
    if os.environ.get("ASK_DATA_CACHE", "1") != "0":
        hit = _ANSWER_CACHE.get(key)
        # holding a ref to the LLM callable prevents id() reuse collisions
        if hit is not None and hit[0] is _llm:
            _TIMINGS.update(
                {"total_ms": round((time.perf_counter()-t_start)*1000, 1),
                 "cache_hit": True})
            return hit[1]

    _REQUEST_DEADLINE = t_start + ASK_TOTAL_BUDGET_S

    def _finish(out: dict) -> dict:
        global _REQUEST_DEADLINE
        _REQUEST_DEADLINE = None
        _TIMINGS["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        _TIMINGS["llm_calls"] = _LLM_STATS["calls"] - llm0_calls
        _TIMINGS["llm_ms"] = round((_LLM_STATS["seconds"] - llm0_sec) * 1000, 1)
        if os.environ.get("ASK_DATA_CACHE", "1") != "0":
            if len(_ANSWER_CACHE) >= _ANSWER_CACHE_MAX:
                _ANSWER_CACHE.clear()
            _ANSWER_CACHE[key] = (_llm, out)
        return out

    t = time.perf_counter()
    kind = _route_question(question, history)
    _TIMINGS["routing_ms"] = round((time.perf_counter() - t) * 1000, 2)

    if kind == "clarify":
        return _finish({"sql": "", "result": pd.DataFrame(),
                "explanation": ("Could you be more specific? I can answer "
                                "questions about orders, revenue/GMV, "
                                "contribution margin, cities, customers, "
                                "refunds, delivery performance, the "
                                "free-delivery experiment, forecasts and "
                                "night-fee scenarios — e.g. 'Which city has "
                                "the worst night margin?'"),
                "model": None, "period": period, "kind": "clarify"})
    if kind == "out_of_scope":
        return _finish({"sql": "", "result": pd.DataFrame(),
                "explanation": ("That question is outside what this dataset "
                                "can answer — it covers Zippto orders, "
                                "customers, stores, riders, costs and the "
                                "night-delivery experiment only. Try asking "
                                "about orders, margin, cities, refunds, "
                                "the experiment, or night economics."),
                "model": None, "period": period, "kind": "out_of_scope"})

    t = time.perf_counter()
    con = _get_con()
    try:
        _, cols = _schema(con)
        _TIMINGS["schema_ms"] = round((time.perf_counter() - t) * 1000, 2)
        if kind == "analytics":
            out = _analytics_answer(question, period, history, con)
            return _finish(out)

        feedback = None
        last_err = None
        t = time.perf_counter()
        for attempt in range(MAX_SQL_ATTEMPTS):
            try:
                prompt_sql = generate_sql(question, period, history,
                                          feedback=feedback)
                _, cols = _schema(con)
                _validate_columns(prompt_sql, cols)
                df = con.execute(prompt_sql).df().head(50)
                sql = prompt_sql
                break
            except Exception as e:  # noqa: BLE001 — feed error back & retry
                last_err = e
                feedback = (f"{type(e).__name__}: {e}. "
                            "Use only the real tables/columns in the schema.")
        else:
            raise RuntimeError(
                f"Could not generate a valid query after {MAX_SQL_ATTEMPTS} "
                f"attempts. Last error: {last_err}")
        _TIMINGS["sql_gen_exec_ms"] = round(
            (time.perf_counter() - t) * 1000, 1)
        _TIMINGS["sql_attempts"] = attempt + 1

        t = time.perf_counter()
        result_md = df.to_markdown(index=False) if len(df) else "(no rows)"
        explanation = explain(question, sql, result_md, history=history)
        _TIMINGS["explain_ms"] = round((time.perf_counter() - t) * 1000, 1)
        return _finish({"sql": sql, "result": df, "explanation": explanation,
                        "model": last_model(), "period": period,
                        "kind": "sql"})
    finally:
        _REQUEST_DEADLINE = None
        con.close()


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Which city has the worst night margin?"
    out = answer(q)
    print("SQL:", out["sql"][:500])
    print(out["result"].to_string())
    print("\n", out["explanation"])
