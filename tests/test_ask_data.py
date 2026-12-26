"""Tests for the Ask-the-Data Gemini model discovery/fallback layer.

The Google GenAI client is fully mocked — no network, no API key needed.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ask_data  # noqa: E402


def _model(name, actions=("generateContent",)):
    return SimpleNamespace(name=f"models/{name}", supported_actions=list(actions))


def _resp(text="SELECT 1"):
    return SimpleNamespace(text=text)


def _err(msg):
    return Exception(msg)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(ask_data.time, "sleep", lambda *_: None)
    ask_data._GEMINI_MODELS_CACHE.clear()
    ask_data._LAST_MODEL = None
    yield
    ask_data._LAST_MODEL = None
    ask_data._GEMINI_MODELS_CACHE.clear()


def _patch_client(models, generate_side_effect):
    """Patch google.genai.Client; generate_content(model=...) -> side_effect."""
    client = MagicMock()
    client.models.list.return_value = iter(models)
    client.models.generate_content.side_effect = generate_side_effect
    return patch("google.genai.Client", return_value=client), client


def test_discovery_prefers_38_flash_and_skips_embedding_only():
    models = [
        _model("gemini-embedding-001", actions=("embedContent",)),
        _model("gemini-2.0-flash"),
        _model("gemini-3.5-flash-lite"),
        _model("gemini-3.8-flash"),
    ]
    gen = MagicMock(return_value=_resp("ok"))
    p, client = _patch_client(models, gen)
    with p:
        out = ask_data._gemini("hi")
    assert out == "ok"
    assert ask_data.last_model() == "gemini-3.8-flash"
    # embedding-only model must never be attempted
    attempted = [c.kwargs["model"] for c in client.models.generate_content.call_args_list]
    assert "gemini-embedding-001" not in attempted


def test_discovery_fallback_order_when_38_unavailable():
    models = [_model("gemini-3.5-flash-lite"), _model("gemini-2.5-pro")]

    def gen(model, contents, config=None):
        if "3.5-flash-lite" in model:
            raise _err("404 NOT_FOUND model retired")
        return _resp("fallback-ok")

    p, client = _patch_client(models, gen)
    with p:
        out = ask_data._gemini("hi")
    assert out == "fallback-ok"
    assert ask_data.last_model() == "gemini-2.5-pro"
    # 404 model tried exactly once (no retry on not_found)
    calls = [c.kwargs["model"] for c in client.models.generate_content.call_args_list]
    assert calls.count("gemini-3.5-flash-lite") == 1


def test_rate_limit_retries_with_backoff_then_next_model():
    models = [_model("gemini-3.8-flash"), _model("gemini-3.5-flash-lite")]
    state = {"n": 0}

    def gen(model, contents, config=None):
        if "3.8-flash" in model:
            state["n"] += 1
            if state["n"] <= 3:  # exhaust MAX_ATTEMPTS_PER_MODEL
                raise _err("503 UNAVAILABLE high demand, try again later")
        return _resp("lite-ok")

    p, client = _patch_client(models, gen)
    sleeps = []
    with p, patch.object(ask_data.time, "sleep", lambda s: sleeps.append(s)):
        out = ask_data._gemini("hi")
    assert out == "lite-ok"
    assert ask_data.last_model() == "gemini-3.5-flash-lite"
    # 3 attempts on first model, exponential backoff between them
    assert state["n"] == 3
    assert sleeps == [1.5, 3.0]


def test_rate_limit_recovers_on_same_model():
    models = [_model("gemini-3.8-flash")]
    state = {"n": 0}

    def gen(model, contents, config=None):
        state["n"] += 1
        if state["n"] == 1:
            raise _err("429 RESOURCE_EXHAUSTED quota")
        return _resp("recovered")

    p, _ = _patch_client(models, gen)
    with p:
        out = ask_data._gemini("hi")
    assert out == "recovered"
    assert state["n"] == 2


def test_auth_error_stops_immediately():
    models = [_model("gemini-3.8-flash"), _model("gemini-3.5-flash-lite")]
    gen = MagicMock(side_effect=_err("403 PERMISSION_DENIED invalid api key"))
    p, client = _patch_client(models, gen)
    with p, pytest.raises(PermissionError):
        ask_data._gemini("hi")
    assert client.models.generate_content.call_count == 1  # no retries, no fallback


def test_gemini_model_override_must_be_available(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-does-not-exist")
    models = [_model("gemini-3.8-flash")]
    gen = MagicMock(return_value=_resp("ok"))
    p, _ = _patch_client(models, gen)
    with p, pytest.raises(ValueError, match="not available"):
        ask_data._gemini("hi")
    gen.assert_not_called()


def test_gemini_model_override_valid(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    models = [_model("gemini-3.8-flash"), _model("gemini-3.5-flash-lite")]
    gen = MagicMock(return_value=_resp("override-ok"))
    p, client = _patch_client(models, gen)
    with p:
        out = ask_data._gemini("hi")
    assert out == "override-ok"
    first_call = client.models.generate_content.call_args_list[0]
    assert first_call.kwargs["model"] == "gemini-3.5-flash-lite"


def test_available_models_cached_per_api_key():
    """models.list() must run once per process/key, not per LLM call."""
    models = [_model("gemini-3.8-flash")]
    gen = MagicMock(return_value=_resp("ok"))
    p, client = _patch_client(models, gen)
    with p:
        ask_data._gemini("first")
        ask_data._gemini("second")
        ask_data._gemini("third")
    assert client.models.list.call_count == 1
    assert gen.call_count == 3


def test_http_timeout_is_passed_to_generate_content():
    """Every Gemini call must carry a real millisecond timeout — the 232s
    hang happened because HttpOptions.timeout defaulted to None."""
    models = [_model("gemini-3.8-flash")]
    gen = MagicMock(return_value=_resp("ok"))
    p, client = _patch_client(models, gen)
    with p:
        ask_data._gemini("hi")
    cfg = client.models.generate_content.call_args.kwargs["config"]
    timeout_ms = cfg.http_options.timeout
    assert timeout_ms is not None and timeout_ms > 0
    assert timeout_ms <= int(ask_data.ASK_LLM_CALL_TIMEOUT_S * 1000)


def test_prefer_fast_tries_lite_model_first():
    models = [_model("gemini-3.8-flash"), _model("gemini-3.5-flash-lite")]
    gen = MagicMock(return_value=_resp("ok"))
    p, client = _patch_client(models, gen)
    with p:
        ask_data._gemini("explain this", prefer_fast=True)
    first = client.models.generate_content.call_args_list[0]
    assert "lite" in first.kwargs["model"]


def test_prefer_fast_false_keeps_quality_order():
    models = [_model("gemini-3.5-flash-lite"), _model("gemini-3.8-flash")]
    # available list ranks 3.8 first via GEMINI_PREFERENCE regardless
    gen = MagicMock(return_value=_resp("ok"))
    p, client = _patch_client(models, gen)
    with p:
        ask_data._gemini("generate sql")
    first = client.models.generate_content.call_args_list[0]
    assert "3.8" in first.kwargs["model"]


def test_request_deadline_enforced():
    """An expired request deadline must abort before any provider call."""
    ask_data._REQUEST_DEADLINE = 0.0  # epoch — already past
    try:
        with pytest.raises(ask_data.AskTimeoutError):
            ask_data._llm("hello")
    finally:
        ask_data._REQUEST_DEADLINE = None


def test_standalone_llm_works_after_answer(monkeypatch):
    """Deadline must not leak: direct _gemini calls after answer() run."""
    monkeypatch.setattr(ask_data, "_llm",
                        lambda prompt, prefer_fast=False:
                        "SELECT COUNT(*) AS n FROM orders_clean "
                        "WHERE status='DELIVERED' AND period='since_launch'"
                        if "SQL generator" in prompt else "done")
    ask_data.answer("how many orders?", period="since_launch")
    assert ask_data._REQUEST_DEADLINE is None


def test_timeout_error_skips_model_without_retry():
    models = [_model("gemini-3.8-flash"), _model("gemini-3.5-flash-lite")]

    def gen(model, contents, config=None):
        if "3.8" in model:
            raise _err("ReadTimeout: request timed out")
        return _resp("lite-ok")

    p, client = _patch_client(models, gen)
    with p:
        out = ask_data._gemini("hi")
    assert out == "lite-ok"
    calls = [c.kwargs["model"] for c in
             client.models.generate_content.call_args_list]
    assert calls.count("gemini-3.8-flash") == 1  # no retry on timeout


def test_static_fallback_when_listing_fails():
    client = MagicMock()
    client.models.list.side_effect = Exception("list failed")
    client.models.generate_content.return_value = _resp("static-ok")
    with patch("google.genai.Client", return_value=client):
        out = ask_data._gemini("hi")
    assert out == "static-ok"
    attempted = [c.kwargs["model"] for c in client.models.generate_content.call_args_list]
    assert attempted[0] == "gemini-3.8-flash"


def test_all_models_fail_raises_last_error():
    models = [_model("gemini-3.8-flash"), _model("gemini-3.5-flash-lite")]

    def gen(model, contents, config=None):
        raise _err("404 NOT_FOUND model retired")

    p, _ = _patch_client(models, gen)
    with p, pytest.raises(Exception, match="404"):
        ask_data._gemini("hi")


# ---------------- reporting-period awareness ---------------------------------

GOOD_SQL = ("SELECT city, ROUND(AVG(margin),2) AS m FROM order_margins "
            "WHERE is_since_launch AND is_night GROUP BY city ORDER BY m ASC")
UNFILTERED_SQL = ("SELECT city, ROUND(AVG(margin),2) AS m FROM order_margins "
                  "WHERE is_night GROUP BY city ORDER BY m ASC")


def test_generate_sql_injects_since_launch_instruction(monkeypatch):
    prompts = []

    def fake_llm(prompt, prefer_fast=False):
        prompts.append(prompt)
        return GOOD_SQL

    monkeypatch.setattr(ask_data, "_llm", fake_llm)
    sql = ask_data.generate_sql("worst night city?", period="since_launch")
    assert "since_launch" in prompts[0]
    assert "MUST" in prompts[0]
    assert "since_launch" in sql.lower()


def test_generate_sql_all_period_no_restriction_instruction(monkeypatch):
    prompts = []

    def fake_llm(prompt, prefer_fast=False):
        prompts.append(prompt)
        return UNFILTERED_SQL

    monkeypatch.setattr(ask_data, "_llm", fake_llm)
    sql = ask_data.generate_sql("worst night city ever?", period="all")
    assert "Do NOT restrict" in prompts[0]
    assert sql == UNFILTERED_SQL  # no period filter forced


def test_validate_period_rejects_unfiltered_sql():
    with pytest.raises(ValueError, match="reporting period"):
        ask_data._validate_period(UNFILTERED_SQL, "since_launch")
    ask_data._validate_period(GOOD_SQL, "since_launch")  # passes
    ask_data._validate_period(UNFILTERED_SQL, "all")      # unrestricted ok


def test_answer_end_to_end_since_launch(monkeypatch):
    """Since launch + night-margin question must match report Q7 = Hyderabad."""
    monkeypatch.setattr(ask_data, "_llm",
                        lambda prompt, prefer_fast=False: GOOD_SQL if "SQL:" in prompt
                        else "Hyderabad has the worst night margin.")
    out = ask_data.answer("Which city has the lowest night contribution margin?",
                          period="since_launch")
    assert out["period"] == "since_launch"
    assert "since_launch" in out["sql"].lower()
    assert out["result"].iloc[0]["city"] == "Hyderabad"
    assert abs(out["result"].iloc[0]["m"] - (-54.67)) < 1.0


def test_answer_period_returned_for_all(monkeypatch):
    monkeypatch.setattr(ask_data, "_llm",
                        lambda prompt, prefer_fast=False: UNFILTERED_SQL if "SQL:" in prompt
                        else "done")
    out = ask_data.answer("night margin by city?", period="all")
    assert out["period"] == "all"
    assert "since_launch" not in out["sql"].lower()
