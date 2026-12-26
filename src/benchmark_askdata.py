"""Benchmark Ask-the-Data latency across representative questions.

Usage:
    python src/benchmark_askdata.py            # real LLM (needs GEMINI_API_KEY)
    python src/benchmark_askdata.py --fake     # stub LLM: measures pipeline
                                             # overhead only (routing, schema,
                                             # DuckDB, caches) — LLM ~0ms
    ASK_DATA_CACHE=0 python ... --fake        # disable caches for A/B

Prints per-question kind, total ms, LLM ms/calls, cache hit, model, and
summary stats (avg / p50 / slowest). Accuracy is checked structurally:
each question must return its expected `kind` and a non-empty result.
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ask_data  # noqa: E402

QUESTIONS = [
    # (question, expected_kind)
    ("How many delivered orders are there since launch?", "sql"),
    ("What is the total GMV since launch?", "sql"),
    ("Compare night vs day contribution margin per order", "sql"),
    ("What is the AOV of night orders vs day orders?", "sql"),
    ("Which city has the lowest night contribution margin?", "sql"),
    ("What is the night repeat rate?", "sql"),
    ("Did the night delivery experiment increase orders per user?", "sql"),
    ("What is the refund rate for night orders?", "sql"),
    ("Show orders by week since launch", "sql"),
    ("Why is night delivery currently unprofitable?", "analytics"),
    ("What night delivery fee is required to break even?", "analytics"),
    ("Should Zippto stop, continue, or modify night delivery?", "analytics"),
    ("If you were the CFO, what action would you recommend?", "analytics"),
    ("Forecast next 4 weeks of night demand", "analytics"),
    ("What was the weather in Mumbai?", "out_of_scope"),
    ("hi", "clarify"),
]


def _fake_llm(prompt: str, prefer_fast: bool = False) -> str:
    if "SQL generator" in prompt:
        return ("SELECT COUNT(*) AS n FROM orders_clean "
                "WHERE status='DELIVERED' AND period='since_launch'")
    return "Benchmark stub answer grounded in the returned rows."


def main():
    fake = "--fake" in sys.argv
    if fake:
        ask_data._llm = _fake_llm
    elif not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY not set — run with --fake for pipeline "
              "overhead, or set the key for end-to-end timing.")
        sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
        from test_ask_data_e2e import FakeLLM, _pick_sql  # noqa
        ask_data._llm = FakeLLM()

    rows = []
    for q, expected in QUESTIONS:
        t0 = time.perf_counter()
        try:
            out = ask_data.answer(q, period="since_launch")
            wall = (time.perf_counter() - t0) * 1000
            tm = ask_data.last_timings()
            ok = out["kind"] == expected and (
                expected in ("clarify", "out_of_scope")
                or len(out["result"]) > 0)
            rows.append({
                "question": q[:52], "kind": out["kind"],
                "expected": expected, "ok": ok,
                "total_ms": tm.get("total_ms", round(wall, 1)),
                "llm_ms": tm.get("llm_ms", 0),
                "llm_calls": tm.get("llm_calls", 0),
                "cache": "hit" if tm.get("cache_hit") else "-",
                "model": out.get("model") or "-",
            })
        except Exception as e:  # noqa: BLE001
            rows.append({"question": q[:52], "kind": "ERROR",
                         "expected": expected, "ok": False,
                         "total_ms": round((time.perf_counter()-t0)*1000, 1),
                         "llm_ms": 0, "llm_calls": 0, "cache": "-",
                         "model": f"{type(e).__name__}: {e}"[:40]})

    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    good = df[df["ok"]]
    print(f"\nquestions: {len(df)}  passed-kind-check: {len(good)}"
          f"/{len(df)}")
    if len(good):
        t = good["total_ms"].astype(float)
        print(f"avg {t.mean():.0f} ms | p50 {t.median():.0f} ms | "
              f"slowest {t.max():.0f} ms | "
              f"llm total {good['llm_ms'].astype(float).sum():.0f} ms "
              f"over {good['llm_calls'].astype(float).sum():.0f} calls")
    print("\n(cache hits show ~0 ms — repeat questions skip all LLM calls)")


if __name__ == "__main__":
    main()
