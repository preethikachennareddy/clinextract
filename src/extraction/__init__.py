"""Extractor registry."""

from __future__ import annotations

from functools import lru_cache

from src.extraction.base import ExtractionError, ExtractionOutput, Extractor

AVAILABLE_EXTRACTORS = ("rules", "gemini", "local")


@lru_cache(maxsize=4)
def get_extractor(name: str) -> Extractor:
    name = (name or "rules").lower()
    if name == "rules":
        from src.extraction.rules import RuleBasedExtractor

        return RuleBasedExtractor()
    if name == "gemini":
        from src.extraction.gemini import GeminiExtractor

        return GeminiExtractor()
    if name == "local":
        from src.extraction.local_model import LocalLoRAExtractor

        return LocalLoRAExtractor()
    raise ValueError(f"unknown extractor {name!r}; choose from {AVAILABLE_EXTRACTORS}")


__all__ = ["AVAILABLE_EXTRACTORS", "ExtractionError", "ExtractionOutput", "Extractor", "get_extractor"]
