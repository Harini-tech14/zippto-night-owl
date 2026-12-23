"""Ask-the-Data: natural-language -> SQL -> verified result -> explanation.

Provider-agnostic GenAI layer. Set ASK_PROVIDER to one of:
    gemini | openai | anthropic
and the matching API key env var:
    GEMINI_API_KEY | OPENAI_API_KEY | ANTHROPIC_API_KEY
(Streamlit Cloud: put them in app Secrets, not in the repo.)

Flow:
  1. User question -> LLM generates a single read-only DuckDB SQL query
     against the whitelisted views below.
  2. The SQL is validated (SELECT/WITH only, whitelisted tables, no writes)
     and executed on the real parquet data.
  3. The LLM explains the *returned rows* — it never sees raw data and
     cannot invent numbers; every figure in the answer comes from SQL.

Views exposed to the model (all cleaned, verified data):
  orders_clean        one row per order_id (all statuses, IST timestamps)
  order_margins       delivered orders + margin columns (see unit_economics.py)
  experiment_assignment  customer_id, experiment_group, assigned_at
  customers           customer_id, city, signup_date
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

SCHEMA_DOC = """
orders_clean(order_id, customer_id, store_id, rider_id, city, created_at_ist,
  source_system, status, gmv, discount, delivery_fee, promo_code,
  promised_minutes, delivered_minutes, is_test, city_raw, is_refund_row,
  order_key, hour_ist, is_night BOOL, period TEXT ['pre_launch','since_launch'],
  order_date DATE, week INT)
  - status in DELIVERED/REFUNDED/CANCELLED; delivered orders: status='DELIVERED'
  - is_refund_row=TRUE rows are negative-amount refunds linked via order_key
  - is_night=TRUE means order placed 00:00-04:00 IST; period='since_launch'
    means on/after 28 Sep 2026
order_margins(same order cols + net_revenue, refund_net_revenue, rider_cost,
  packaging_cost, margin_ex_store, store_night_orders, store_cost_alloc,
  margin, hour_band, is_since_launch BOOL)  -- DELIVERED ORDERS ONLY
experiment_assignment(customer_id, experiment_group ['free_delivery','control'],
  assigned_at)
customers(customer_id, city, signup_date)
"""

_rules = """
Rules:
- Output ONLY one SQL query. No markdown fences, no explanation.
- Read-only: single SELECT (or WITH...SELECT). No INSERT/UPDATE/DELETE/DDL.
- Only use the tables listed. Column names exactly as documented.
- For money use ROUND(x,2). Prefer aggregations; LIMIT detail queries to 50 rows.
- Night = is_night; day = NOT is_night. Since launch = period='since_launch'
  (orders_clean) or is_since_launch (order_margins).
- Contribution margin per order = AVG(margin) on order_margins.
- GMV = SUM(gmv). Net GMV subtracts refund rows (is_refund_row, gmv<0).
"""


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


def _validate_sql(sql: str) -> str:
    """Return cleaned SQL or raise ValueError."""
    s = sql.strip().rstrip(";").strip()
    s = re.sub(r"^```(?:sql)?|```$", "", s, flags=re.MULTILINE).strip()
    # strip markdown fences if model wrapped the whole thing
    s = re.sub(r"^```[\s\S]*?```$", "", s).strip()
    low = s.lower()
    if not (low.startswith("select") or low.startswith("with")):
        raise ValueError("Only SELECT queries are allowed.")
    for bad in ("insert", "update", "delete", "drop", "create", "alter",
                "attach", "copy", "pragma", "set "):
        if re.search(rf"\b{bad}\b", low):
            raise ValueError(f"Forbidden keyword: {bad}")
    # table whitelist: every FROM/JOIN target must be allowed
    tables = set(re.findall(r"(?:from|join)\s+([a-z_]+)", low))
    bad_tables = tables - ALLOWED_TABLES
    if bad_tables:
        raise ValueError(f"Unknown tables: {bad_tables}")
    if not tables:
        raise ValueError("Query references no allowed table.")
    return s


def _validate_period(sql: str, period: str) -> None:
    """Ensure generated SQL honours the selected reporting period.

    period='since_launch'  -> query must filter to since-launch rows
                              (period='since_launch' on orders_clean or
                              is_since_launch on order_margins).
    period='all'           -> no restriction required; the prompt instructs
                              the model not to add one.
    """
    if period == "since_launch" and "since_launch" not in sql.lower():
        raise ValueError(
            "Generated SQL does not filter to the selected reporting period "
            "'since_launch' (expected period='since_launch' or "
            "is_since_launch). Rephrase or pick 'All weeks'.")


def _llm(prompt: str) -> str:
    provider = os.environ.get("ASK_PROVIDER", "gemini").lower()
    if provider == "gemini":
        return _gemini(prompt)
    if provider == "openai":
        return _openai(prompt)
    if provider == "anthropic":
        return _anthropic(prompt)
    raise ValueError(f"Unknown ASK_PROVIDER={provider}")


# Static fallback only — used solely if models.list() itself fails.
# Retired models (1.5/2.0/2.5-flash) intentionally excluded.
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

# Preferred order; anything else generateContent-capable is appended after.
GEMINI_PREFERENCE = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

MAX_ATTEMPTS_PER_MODEL = 3          # 1 try + 2 retries
BACKOFF_BASE_SECONDS = 1.5          # exponential: 1.5s, 3s

_LAST_MODEL = None  # set by provider fns; surfaced in the UI for debugging

_AUTH_MARKERS = ("401", "403", "UNAUTHENTICATED", "PERMISSION_DENIED",
                 "API_KEY_INVALID", "API key not valid", "invalid api key")
_NOT_FOUND_MARKERS = ("404", "NOT_FOUND", "not found", "no longer available",
                      "is not found")
_RETRYABLE_MARKERS = ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                      "high demand", "try again later", "500", "502", "504",
                      "INTERNAL", "DEADLINE_EXCEEDED", "overloaded")


def _classify_gemini_error(msg: str) -> str:
    """Return 'auth' | 'not_found' | 'retryable' | 'fatal'."""
    if any(k in msg for k in _AUTH_MARKERS):
        return "auth"
    if any(k in msg for k in _NOT_FOUND_MARKERS):
        return "not_found"
    if any(k in msg for k in _RETRYABLE_MARKERS):
        return "retryable"
    return "fatal"


def _gemini_available_models(client) -> list[str]:
    """Models this API key can call via generateContent, preference-ranked.

    Falls back to the static list only if models.list() fails entirely.
    Embedding-only models are excluded via supported_actions."""
    names = []
    try:
        for m in client.models.list():
            supported = getattr(m, "supported_actions", None) or []
            if "generateContent" in supported:
                names.append(m.name.replace("models/", ""))
    except Exception:  # noqa: BLE001 - listing failure is not fatal
        return list(GEMINI_MODELS)
    if not names:
        return list(GEMINI_MODELS)
    ranked = [m for m in GEMINI_PREFERENCE if m in names]
    rest = sorted(n for n in names if n not in GEMINI_PREFERENCE)
    return ranked + rest


def _gemini(prompt: str) -> str:
    from google import genai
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
        models = available

    last_err = None
    for model in models:
        for attempt in range(MAX_ATTEMPTS_PER_MODEL):
            try:
                r = client.models.generate_content(model=model, contents=prompt)
                global _LAST_MODEL
                _LAST_MODEL = model
                return r.text
            except Exception as e:  # noqa: BLE001 - classified below
                last_err = e
                kind = _classify_gemini_error(str(e))
                if kind == "auth":
                    raise PermissionError(
                        f"Gemini authentication/permission error: {e}") from e
                if kind == "fatal":
                    raise
                if kind == "not_found":
                    break  # model unusable -> next model, no retry
                # retryable: bounded exponential backoff, then next model
                if attempt < MAX_ATTEMPTS_PER_MODEL - 1:
                    time.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))
        # exhausted attempts or not_found -> try next supported model
    raise last_err


def _openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}])
    global _LAST_MODEL
    _LAST_MODEL = model
    return r.choices[0].message.content


def _anthropic(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    r = client.messages.create(
        model=model, max_tokens=1024,
        messages=[{"role": "user", "content": prompt}])
    global _LAST_MODEL
    _LAST_MODEL = model
    return r.content[0].text


def last_model() -> str | None:
    """Model used for the most recent LLM call (for UI debugging)."""
    return _LAST_MODEL


def generate_sql(question: str, period: str = "since_launch") -> str:
    period_note = (
        "REPORTING PERIOD SELECTED BY USER: 'since_launch'. Every query MUST "
        "restrict to since-launch rows: use period='since_launch' on "
        "orders_clean or is_since_launch=TRUE on order_margins, unless the "
        "question explicitly asks about pre-launch data.\n"
        if period == "since_launch" else
        "REPORTING PERIOD SELECTED BY USER: 'all'. Do NOT restrict by launch "
        "period — cover all 16 weeks.\n")
    prompt = (f"You are a SQL generator for a food-delivery analytics dataset."
              f"{SCHEMA_DOC}{_rules}\n{period_note}Question: {question}\nSQL:")
    sql = _validate_sql(_llm(prompt))
    _validate_period(sql, period)
    return sql


def explain(question: str, sql: str, result_md: str) -> str:
    prompt = (
        "You are a business analyst assistant. Explain the query result to a "
        "CFO in 2-4 sentences. Use ONLY the numbers in the result table — "
        "never invent figures. If the result is empty, say so.\n\n"
        f"Question: {question}\nSQL used:\n{sql}\n\nResult:\n{result_md}\n\n"
        "Answer:")
    return _llm(prompt)


def answer(question: str, period: str = "since_launch") -> dict:
    """Full pipeline: question -> SQL -> execute -> explanation.

    period: 'since_launch' (default) or 'all' — must match the dashboard's
    period filter so answers cover the same window as the charts."""
    sql = generate_sql(question, period=period)
    con = _get_con()
    try:
        df = con.execute(sql).df()
    finally:
        con.close()
    df = df.head(50)
    result_md = df.to_markdown(index=False) if len(df) else "(no rows)"
    explanation = explain(question, sql, result_md)
    return {"sql": sql, "result": df, "explanation": explanation,
            "model": last_model(), "period": period}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Which city has the worst night margin?"
    out = answer(q)
    print("SQL:", out["sql"])
    print(out["result"].to_string())
    print("\n", out["explanation"])
