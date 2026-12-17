"""Request / response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobCreate(BaseModel):
    note: str = Field(min_length=1, description="Free-text clinical note")
    extractor: Literal["rules", "gemini", "local"] | None = Field(
        default=None, description="Extraction backend; defaults to the server's DEFAULT_EXTRACTOR")
    patient_ref: str = Field(default="Patient/example", pattern=r"^[A-Za-z]+/[A-Za-z0-9\-.]{1,64}$")


class JobCreated(BaseModel):
    job_id: str
    status: str
    idempotent_replay: bool = False


class JobView(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    extractor: str
    created_at: datetime
    updated_at: datetime
    error: str | None = None
    latency_ms: float | None = None
    fhir: dict[str, Any] | None = Field(default=None, description="FHIR R4 Bundle (collection)")
    extraction: dict[str, Any] | None = None
    grounding: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    redis: bool
    version: str
