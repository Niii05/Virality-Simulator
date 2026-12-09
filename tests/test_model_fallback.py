import pytest

from core import llm


@pytest.fixture(autouse=True)
def reset_routing(monkeypatch):
    llm._unavailable_models.clear()
    llm._model_failures.clear()
    llm._model_circuit_until.clear()
    llm.reset_model_routing()
    monkeypatch.setattr(llm, "_rate_limit_call", lambda: None)



@pytest.mark.parametrize("status, message", [
    (404, "NOT_FOUND"),
    (403, "permission denied"),
    (429, "RESOURCE_EXHAUSTED: free-tier quota is 0 for this model"),
])
def test_unavailable_primary_switches_once_and_sticks(monkeypatch, status, message):
    calls = []

    class ProviderError(Exception):
        code = status

    class Models:
        def generate_content(self, **kwargs):
            model = kwargs["model"]
            calls.append(model)
            if model == "primary":
                raise ProviderError(message)
            return type("Response", (), {"text": "ok"})()

    monkeypatch.setenv("GEMINI_MODEL", "primary")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "_get_client", lambda timeout_sec=None: type("Client", (), {"models": Models()})())
    event_start = len(llm.CALL_EVENTS)
    assert llm.ask("prompt", retries=4) == "ok"
    assert llm.ask("next prompt", retries=4) == "ok"
    assert calls == ["primary", "backup", "backup"]
    assert [event["reason"] for event in llm.CALL_EVENTS[event_start:]] == [
        "initial", "fallback", "fallback",
    ]


def test_429_without_retry_delay_is_rate_limited_without_retry(monkeypatch):
    class RateLimited(Exception):
        code = 429

    calls = []
    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            raise RateLimited("too many requests")

    monkeypatch.setenv("GEMINI_MODEL", "primary")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "_get_client", lambda timeout_sec=None: type("Client", (), {"models": Models()})())
    with pytest.raises(RuntimeError, match="Rate limit reached"):
        llm.ask("prompt", retries=5)
    assert calls == ["primary"]


def test_429_with_retry_delay_retries(monkeypatch):
    class RateLimited(Exception):
        code = 429
        retry_delay = 1

    calls, delays = [], []
    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            if len(calls) == 1:
                raise RateLimited("retry after delay")
            return type("Response", (), {"text": "ok"})()

    monkeypatch.setenv("GEMINI_MODEL", "primary")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "")
    monkeypatch.setattr(llm, "_get_client", lambda timeout_sec=None: type("Client", (), {"models": Models()})())
    monkeypatch.setattr(llm.time, "sleep", delays.append)
    monkeypatch.setattr(llm, "_rate_limit_call", lambda: None)
    assert llm.ask("prompt", retries=2) == "ok"
    assert len(calls) == 2
    assert delays == [1]


def test_both_models_unavailable_has_specific_message(monkeypatch):
    class Missing(Exception):
        code = 404

    calls = []
    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            raise Missing("NOT_FOUND")

    monkeypatch.setenv("GEMINI_MODEL", "primary")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "_get_client", lambda timeout_sec=None: type("Client", (), {"models": Models()})())
    with pytest.raises(RuntimeError, match="Model unavailable"):
        llm.ask("prompt")
    assert calls == ["primary", "backup"]
