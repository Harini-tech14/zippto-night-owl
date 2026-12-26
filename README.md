# Zippto Night Owl — Are late-night orders making or losing money?

Data analytics project for **India AI Open · Round 2 · Data Analyst (Gen AI)**.
Question: do orders placed **00:00–04:00 IST** make money for Zippto's 10-minute
grocery app? Answer, backed by a cleaned dataset, SQL, unit economics, an
experiment readout, a Streamlit dashboard and a CFO memo.

## Headline findings (verified against the data)

| Metric | Night (00–04 IST) | Day |
|---|---|---|
| Delivered orders since launch (28 Sep 2026) | 29,343 | 144,383 |
| Share of orders | 16.9% | 83.1% |
| AOV (GMV) | ₹475 | ₹575 |
| On-time delivery | **80.3%** | 66.6% |
| **Contribution margin / order** | **−₹24.36** | **+₹94.88** |
| Refund rate (refunded GMV / GMV) | 2.72% | 1.81% |

- Night is margin-negative in **all 4 cities** (worst: Hyderabad −₹54.7/order;
  best: Bengaluru −₹4.7/order). Variable margin before the night-store fixed
  cost is +₹45.9/order — the ₹2,300/store-night cost (₹70/night-order) is what
  flips night negative.
- **Night repeat rate: 85.7%** — night customers reorder far more than typical.
- **Experiment:** free delivery lifts night orders per assigned user by
  **+14.9%** (p ≈ 2e-10) but *lowers* margin per user (₹302 vs ₹316) and the
  lift decays toward zero by week 16 — a **formally tested** novelty effect
  (slope −0.0034/user/week, p=0.0018).
- **Forecast:** Holt-Winters on 56 days of night orders → ~505 night
  orders/day over the next 4 weeks (~14.1K total, −1% vs last 28d).
- **Pricing:** breakeven flat night delivery fee ≈ **₹36**; at ₹50 fee night
  margin flips to +₹14/order.
- **Ask-the-Data (GenAI bonus):** natural-language → validated read-only SQL →
  DuckDB → LLM explanation grounded only in query results. Provider-agnostic
  (`ASK_PROVIDER=gemini|openai|anthropic`, key via Streamlit Secrets).
- **Decision (see `reports/cfo_memo.md`): MODIFY** — reprice night, fix
  store-night cost, don't expand the free-delivery promo.

## Project structure

```
data/raw/            original challenge files (git-ignored, re-downloadable)
data/processed/      cleaned parquet outputs (reproducible)
src/
  data_cleaning.py   raw -> cleaned orders (timestamps, cities, dedupe, tests)
  data_validation.py 17 automated consistency checks
  unit_economics.py  order-level contribution margin + store-night allocation
  analysis.py        the 12 business questions (DuckDB)
  experiment_analysis.py  A/B readout: lift, CIs, significance, weekly trend,
                          pre-launch balance checks, novelty-decay test
  forecast.py           4-week night-demand forecast (Holt-Winters, in-file)
  scenarios.py          night-fee profitability scenarios
  ask_data.py           GenAI ask-the-data: NL -> SQL -> verified answer
  make_report.py        HTML + PDF report generator
sql/business_questions.sql   every question as a standalone SQL query
dashboard/app.py     Streamlit dashboard (`streamlit run dashboard/app.py`)
reports/             answers table, DQ report, validation results, CFO memo
tests/               pytest smoke tests
```

## Methodology highlights

**Cleaning** (`src/data_cleaning.py`):
- `legacy_pos` rows carry UTC (`...Z`) timestamps; `app` rows are IST. All
  converted to `Asia/Kolkata` before any night/day classification — without
  this, ~102k rows would be mis-bucketed around midnight.
- 13 city spellings → 4 canonical cities; test orders dropped; one row kept
  per `order_id` (duplicates verified identical after normalisation).
- Refunds stay as separate negative rows (`order_id-R`), attributed to the
  parent order for net GMV, refund rate and margin.

**Margin** (`src/unit_economics.py`):
`net_revenue = 22% × (GMV − discount) + delivery_fee`, minus rider cost
(`cost_rider_by_hour.csv` by IST hour), ₹7 packaging, and the night-store cost
allocated per store-night (₹2,300 × night-enabled store × night since launch,
split over that store-night's orders; empty store-nights still count — there
were none, but the logic handles them).

## Reproduce

```bash
pip install -r requirements.txt
python src/data_cleaning.py        # needs data/raw/*.csv
python src/unit_economics.py
python src/analysis.py             # writes reports/answers.csv + .md
python src/experiment_analysis.py
python src/forecast.py              # 4-week night forecast
python src/scenarios.py             # night-fee scenarios
python src/data_validation.py      # 17 checks
pytest tests/ -q
python src/make_report.py           # regenerates reports/night_owl_report.{html,pdf}
streamlit run dashboard/app.py
```

## AI usage & judgment (honest disclosure)
- **Ask-the-Data feature** (`src/ask_data.py` + dashboard "Ask the Data" tab):
  a real LLM call (Gemini/OpenAI/Anthropic) converts the question to SQL; the
  SQL is validated (SELECT-only, whitelisted tables + schema-checked columns)
  and executed on the cleaned parquet data; a second LLM call explains
  **only the returned rows**, so no figure can be invented. API key lives in
  Streamlit Secrets. Latency: schema introspection is cached, the analytics
  bundle is cached per period, and identical repeat questions are served
  from an answer cache (`ASK_DATA_CACHE=0` disables); per-phase timings are
  shown in the dashboard's Performance expander. Benchmark:
  `python src/benchmark_askdata.py [--fake]`.
  For faster responses set `GEMINI_MODEL` in Streamlit Secrets
  (e.g. `gemini-3.5-flash-lite`); `ASK_PROVIDER` selects the provider.
- AI also assisted with pipeline scaffolding and dashboard code; **every number
  was recomputed and cross-checked** — the 17 validation checks and the SQL
  answer table exist precisely so results don't depend on trusting generated
  code.
- One place AI-style assumptions could have gone wrong: whether refund rows
  count as "delivered orders" (they don't — they're `-R` rows) and whether UTC
  timestamps needed conversion (they did — verified via duplicate pairs that
  differ by exactly 5:30).

## Limitations
- 8 weeks post-launch; possible seasonality untested.
- Store-night cost allocation assumes even split across a store-night's orders.
- Repeat-rate and experiment results are correlational/ITT; no switchback or
  geo-experiment to fully isolate the promo effect.
