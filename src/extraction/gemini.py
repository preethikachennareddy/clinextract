"""Pipeline A: structured extraction with the Gemini API (google-genai SDK)."""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.extraction.base import ExtractionOutput, Extractor, Generation, generate_and_validate


class GeminiExtractor(Extractor):
    name = "gemini"

    def __init__(self, client: Any | None = None, model: str | None = None, api_key: str | None = None):
        settings = get_settings()
        self.model = model or settings.gemini_model
        self.price_in = settings.gemini_input_price_per_mtok
        self.price_out = settings.gemini_output_price_per_mtok
        if client is None:
            key = api_key or settings.gemini_api_key
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set; use the 'rules' extractor or set the key")
            from google import genai  # imported lazily so the package is optional for offline use

            client = genai.Client(api_key=key)
        self.client = client

    def _generate(self, prompt: str) -> Generation:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                max_output_tokens=4096,
            ),
        )
        meta = getattr(resp, "usage_metadata", None)
        return Generation(
            text=resp.text or "",
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        )

    def extract(self, note: str) -> ExtractionOutput:
        return generate_and_validate(
            note, self._generate, model=self.model, price_in=self.price_in, price_out=self.price_out
        )
