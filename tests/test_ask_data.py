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
    ask_data._LAST_MODEL = None
    yield
    ask_data._LAST_MODEL = None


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

    def gen(model, contents):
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

    def gen(model, contents):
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

    def gen(model, contents):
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

    def gen(model, contents):
        raise _err("404 NOT_FOUND model retired")

    p, _ = _patch_client(models, gen)
    with p, pytest.raises(Exception, match="404"):
        ask_data._gemini("hi")
