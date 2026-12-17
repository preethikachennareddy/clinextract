"""Gemini extractor with a mocked google-genai client: JSON repair and the single automatic retry."""

from types import SimpleNamespace

import pytest

from src.extraction.base import ExtractionError
from src.extraction.gemini import GeminiExtractor

GOOD = '{"medications": [{"name": "losartan", "dose": 50, "unit": "mg", "route": "PO", "frequency": "daily", ' \
       '"status": "current"}], "conditions": [], "allergies": [], "vitals": [{"type": "BP", "value": "148/92"}], ' \
       '"no_known_allergies": true}'


class FakeModels:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(contents)
        text = self.outputs.pop(0)
        return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(prompt_token_count=1000,
                                                                         candidates_token_count=200))


def make(outputs):
    fake = SimpleNamespace(models=FakeModels(outputs))
    return GeminiExtractor(client=fake, model="gemini-test"), fake.models


def test_first_try_success():
    ex, models = make([GOOD])
    out = ex.extract("BP 148/92 losartan 50 mg PO daily NKDA")
    assert len(models.calls) == 1 and out.usage.attempts == 1
    assert [v.type for v in out.result.vitals] == ["systolic_bp", "diastolic_bp"]
    assert out.usage.cost_usd > 0


def test_fenced_json_is_repaired_without_retry():
    ex, models = make([f"```json\n{GOOD}\n```"])
    out = ex.extract("note")
    assert len(models.calls) == 1 and out.usage.repaired_json


def test_validation_failure_retries_exactly_once():
    bad = '{"allergies": [{"substance": "NKDA"}]}'  # forbidden: NKDA as an allergen
    ex, models = make([bad, GOOD])
    out = ex.extract("note")
    assert len(models.calls) == 2 and out.usage.attempts == 2
    assert "rejected by the validator" in models.calls[1]
    assert out.usage.input_tokens == 2000


def test_gives_up_after_one_retry():
    ex, models = make(["not json at all", "still not json", GOOD])
    with pytest.raises(ExtractionError) as ei:
        ex.extract("note")
    assert len(models.calls) == 2  # never a third call
    assert len(ei.value.raw_outputs) == 2


def test_missing_api_key_raises(monkeypatch):
    from src.config import Settings

    monkeypatch.setattr("src.extraction.gemini.get_settings", lambda: Settings(_env_file=None, gemini_api_key=None))
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiExtractor()
