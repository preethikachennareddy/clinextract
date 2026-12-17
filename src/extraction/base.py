"""Extractor interface and the shared validate-with-one-retry loop."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from src.extraction.json_repair import JSONRepairError, parse_json_lenient
from src.extraction.prompt import build_prompt, build_retry_prompt
from src.schemas import ExtractionResult, LLMUsage

log = logging.getLogger(__name__)

MAX_RETRIES = 1  # at most one automatic retry on JSON / validation failure


class ExtractionError(RuntimeError):
    def __init__(self, message: str, raw_outputs: list[str] | None = None):
        super().__init__(message)
        self.raw_outputs = raw_outputs or []


@dataclass
class ExtractionOutput:
    result: ExtractionResult
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw_outputs: list[str] = field(default_factory=list)


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class Extractor:
    name: str = "base"

    def extract(self, note: str) -> ExtractionOutput:  # pragma: no cover - interface
        raise NotImplementedError


def generate_and_validate(
    note: str,
    generate: Callable[[str], Generation],
    *,
    model: str | None = None,
    price_in: float = 0.0,
    price_out: float = 0.0,
    max_retries: int = MAX_RETRIES,
) -> ExtractionOutput:
    """Call ``generate`` with the extraction prompt; parse, repair and validate the JSON.

    On JSON or Pydantic validation failure, retry **once** with the error fed back to the model.
    """
    usage = LLMUsage(model=model, attempts=0)
    raw_outputs: list[str] = []
    prompt = build_prompt(note)
    last_error = ""
    for attempt in range(max_retries + 1):
        usage.attempts = attempt + 1
        gen = generate(prompt)
        raw_outputs.append(gen.text)
        usage.input_tokens += gen.input_tokens
        usage.output_tokens += gen.output_tokens
        try:
            obj, repaired = parse_json_lenient(gen.text)
            result = ExtractionResult.model_validate(obj)
            usage.repaired_json = usage.repaired_json or repaired
            usage.cost_usd = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000
            return ExtractionOutput(result=result, usage=usage, raw_outputs=raw_outputs)
        except (JSONRepairError, ValidationError, TypeError) as exc:
            last_error = str(exc)
            log.warning("extraction attempt %d failed validation: %s", attempt + 1, last_error[:300])
            prompt = build_retry_prompt(note, gen.text, last_error)
    usage.cost_usd = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000
    raise ExtractionError(f"extraction failed after {usage.attempts} attempts: {last_error}", raw_outputs)
