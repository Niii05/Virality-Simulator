import pytest

from core.pipeline import _vision_failure_message


@pytest.mark.parametrize(("error", "expected"), [
    ("Model unavailable: primary was not found; backup was not permitted", "Model unavailable"),
    ("Rate limit reached for both configured models", "Rate limit reached"),
    ("Gemini request timed out after 120 seconds", "Timed out"),
])
def test_vision_failure_message_is_specific(error, expected):
    errors = [{"stage": "vision_brief", "error": error}]
    assert _vision_failure_message(errors).startswith(expected)
