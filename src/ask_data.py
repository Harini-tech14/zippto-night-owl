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


def _llm(prompt: str) -> str:
    provider = os.environ.get("ASK_PROVIDER", "gemini").lower()
    if provider == "gemini":
        return _gemini(prompt)
    if provider == "openai":
        return _openai(prompt)
    if provider == "anthropic":
        return _anthropic(prompt)
    raise ValueError(f"Unknown ASK_PROVIDER={provider}")


GEMINI_MODELS = [  # static fallback only; live list is fetched via models.list()
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]


def _gemini_available_models(client) -> list[str]:
    """Ask the API which models this key can actually call (generateContent).
    Falls back to the static list if listing fails."""
    names = []
    try:
        for m in client.models.list():
            supported = getattr(m, "supported_actions", None) or []
            if "generateContent" in supported:
                names.append(m.name.replace("models/", ""))
    except Exception:  # noqa: BLE001
        pass
    if not names:
        return list(GEMINI_MODELS)
    # prefer flash-tier models, then anything else that supports generateContent
    flash = [n for n in names if "flash" in n.lower()]
    other = [n for n in names if "flash" not in n.lower()]
    return flash + other


def _gemini(prompt: str) -> str:
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    available = _gemini_available_models(client)
    # env override first, then every model the API says this key supports
    if os.environ.get("GEMINI_MODEL"):
        models = [os.environ["GEMINI_MODEL"]] + [
            m for m in available if m != os.environ["GEMINI_MODEL"]]
    else:
        models = available
    last_err = None
    for model in models:
        try:
            r = client.models.generate_content(model=model, contents=prompt)
            return r.text
        except Exception as e:  # noqa: BLE001 - try next model on retryable errors
            last_err = e
            msg = str(e)
            retryable = any(k in msg for k in (
                "404", "NOT_FOUND", "no longer available", "not found",
                "FAILED_PRECONDITION",
                "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                "high demand", "try again later"))
            if not retryable:
                raise  # auth/quota/config errors should surface immediately
            time.sleep(2)  # brief backoff before trying the next model
    raise last_err


def _openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    r = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content


def _anthropic(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    r = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}])
    return r.content[0].text


def generate_sql(question: str) -> str:
    prompt = (f"You are a SQL generator for a food-delivery analytics dataset."
              f"{SCHEMA_DOC}{_rules}\nQuestion: {question}\nSQL:")
    return _validate_sql(_llm(prompt))


def explain(question: str, sql: str, result_md: str) -> str:
    prompt = (
        "You are a business analyst assistant. Explain the query result to a "
        "CFO in 2-4 sentences. Use ONLY the numbers in the result table — "
        "never invent figures. If the result is empty, say so.\n\n"
        f"Question: {question}\nSQL used:\n{sql}\n\nResult:\n{result_md}\n\n"
        "Answer:")
    return _llm(prompt)


def answer(question: str) -> dict:
    """Full pipeline: question -> SQL -> execute -> explanation."""
    sql = generate_sql(question)
    con = _get_con()
    try:
        df = con.execute(sql).df()
    finally:
        con.close()
    df = df.head(50)
    result_md = df.to_markdown(index=False) if len(df) else "(no rows)"
    explanation = explain(question, sql, result_md)
    return {"sql": sql, "result": df, "explanation": explanation}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Which city has the worst night margin?"
    out = answer(q)
    print("SQL:", out["sql"])
    print(out["result"].to_string())
    print("\n", out["explanation"])
