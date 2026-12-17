"""End-to-end pipeline: note -> extraction (validated) -> grounding check -> FHIR R4 bundle (validated)."""

from __future__ import annotations

import time

from src.extraction import Extractor, get_extractor
from src.fhir_builder import build_bundle, validate_bundle
from src.grounding import ground
from src.schemas import PipelineResult


def run_pipeline(note: str, extractor: Extractor | str = "rules", patient_ref: str = "Patient/example") -> PipelineResult:
    ex = get_extractor(extractor) if isinstance(extractor, str) else extractor
    t0 = time.perf_counter()
    out = ex.extract(note)
    latency_ms = (time.perf_counter() - t0) * 1000
    report = ground(out.result, note)
    bundle = build_bundle(out.result, patient_ref=patient_ref)
    errors = validate_bundle(bundle)
    return PipelineResult(
        extractor=ex.name,
        extraction=out.result,
        grounding=report,
        fhir_bundle=bundle,
        fhir_valid=not errors,
        fhir_errors=errors,
        usage=out.usage,
        latency_ms=round(latency_ms, 2),
    )
