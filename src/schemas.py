"""Pydantic v2 models for the four extraction domains.

These models are the contract between every extractor (Gemini, rules, fine-tuned model) and the
rest of the system. Validation normalises abbreviations and splits compound blood pressures, so
downstream code (grounding, FHIR, evaluation) only ever sees canonical values.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.normalize import (
    VITAL_LOINC,
    VITAL_TYPES,
    normalize_frequency,
    normalize_route,
    normalize_unit,
    normalize_vital_type,
)

VitalType = Literal[
    "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "temperature",
    "oxygen_saturation", "weight", "height", "bmi",
]

_BP_RE = re.compile(r"^\s*(\d{2,3}(?:\.\d+)?)\s*/\s*(\d{2,3}(?:\.\d+)?)\s*$")


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class Medication(_Base):
    name: str = Field(min_length=1, max_length=200, description="Drug name as written (generic or brand)")
    dose: float | None = Field(default=None, ge=0, description="Numeric strength, e.g. 10 for '10 mg'")
    unit: str | None = Field(default=None, description="Dose unit, e.g. mg, mcg, units")
    route: str | None = Field(default=None, description="Canonical route code, e.g. PO, IV, SC")
    frequency: str | None = Field(default=None, description="Canonical frequency, e.g. QD, BID, PRN")
    status: Literal["current", "past"] = Field(
        default="current", description="current = patient is taking it now; past = stopped/switched/previously"
    )

    @field_validator("dose", mode="before")
    @classmethod
    def _parse_dose(cls, v: Any) -> Any:
        if v is None or v == "":
            return None
        if isinstance(v, str):
            m = re.search(r"\d+(?:\.\d+)?", v.replace(",", ""))
            return float(m.group()) if m else None
        return v

    @field_validator("unit", mode="after")
    @classmethod
    def _unit(cls, v: str | None) -> str | None:
        return normalize_unit(v)

    @field_validator("route", mode="after")
    @classmethod
    def _route(cls, v: str | None) -> str | None:
        return normalize_route(v)

    @field_validator("frequency", mode="after")
    @classmethod
    def _freq(cls, v: str | None) -> str | None:
        return normalize_frequency(v)

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip().lower()
            if s in {"active", "current", "taking", "ongoing", "continue", "continued", "new", "started"}:
                return "current"
            if s in {"past", "historical", "history", "stopped", "discontinued", "previous", "former", "completed"}:
                return "past"
        return v


class Condition(_Base):
    name: str = Field(min_length=1, max_length=200)
    active_or_history: Literal["active", "history"] = "active"

    @field_validator("active_or_history", mode="before")
    @classmethod
    def _status(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip().lower()
            if s in {"active", "current", "ongoing", "chronic"}:
                return "active"
            if s in {"history", "historical", "past", "resolved", "inactive", "prior", "remote"}:
                return "history"
        return v


class Allergy(_Base):
    substance: str = Field(min_length=1, max_length=200)
    reaction: str | None = None

    @field_validator("substance")
    @classmethod
    def _not_nkda(cls, v: str) -> str:
        # Guard against the classic hallucination: turning "NKDA" into an allergen.
        if re.fullmatch(r"(?i)\s*(nkda|nka|none|no known (drug )?allergies|n/?a)\s*", v):
            raise ValueError("NKDA/none is not a substance; set no_known_allergies=true instead")
        return v

    @field_validator("reaction", mode="before")
    @classmethod
    def _empty_reaction(cls, v: Any) -> Any:
        if isinstance(v, str) and v.strip().lower() in {"", "unknown", "none", "n/a", "unspecified"}:
            return None
        return v


class Vital(_Base):
    type: VitalType
    value: float
    unit: str | None = None

    @field_validator("type", mode="before")
    @classmethod
    def _type(cls, v: Any) -> Any:
        return normalize_vital_type(v) if isinstance(v, str) else v

    @field_validator("value", mode="before")
    @classmethod
    def _value(cls, v: Any) -> Any:
        if isinstance(v, str):
            m = re.search(r"-?\d+(?:\.\d+)?", v)
            if not m:
                raise ValueError(f"vital value is not numeric: {v!r}")
            return float(m.group())
        return v

    @model_validator(mode="after")
    def _unit_default(self) -> Vital:
        unit = normalize_unit(self.unit)
        if unit is None:
            unit = VITAL_LOINC[self.type][2]
            if self.type == "temperature" and self.value > 45:
                unit = "degF"
            if self.type == "weight" and self.value > 250:
                unit = "lb"
        self.unit = unit
        return self


class ExtractionResult(_Base):
    medications: list[Medication] = Field(default_factory=list)
    conditions: list[Condition] = Field(default_factory=list)
    allergies: list[Allergy] = Field(default_factory=list)
    vitals: list[Vital] = Field(default_factory=list)
    no_known_allergies: bool = Field(
        default=False, description="True when the note documents NKDA / no known allergies"
    )

    @field_validator("vitals", mode="before")
    @classmethod
    def _split_compound_bp(cls, v: Any) -> Any:
        """Split {"type": "blood_pressure", "value": "148/92"} into systolic + diastolic vitals."""
        if not isinstance(v, list):
            return v
        out: list[Any] = []
        for item in v:
            if isinstance(item, dict):
                vtype = normalize_vital_type(str(item.get("type", "")))
                raw = str(item.get("value", ""))
                m = _BP_RE.match(raw)
                if vtype == "blood_pressure" or m:
                    if not m:
                        raise ValueError(f"blood pressure must look like 120/80, got {raw!r}")
                    unit = item.get("unit") or "mmHg"
                    out.append({"type": "systolic_bp", "value": float(m.group(1)), "unit": unit})
                    out.append({"type": "diastolic_bp", "value": float(m.group(2)), "unit": unit})
                    continue
            out.append(item)
        return out

    @model_validator(mode="after")
    def _dedupe(self) -> ExtractionResult:
        def uniq(items: list, key) -> list:
            seen, res = set(), []
            for it in items:
                k = key(it)
                if k not in seen:
                    seen.add(k)
                    res.append(it)
            return res

        self.medications = uniq(self.medications, lambda m: (m.name.lower(), m.dose, m.unit, m.status))
        self.conditions = uniq(self.conditions, lambda c: c.name.lower())
        self.allergies = uniq(self.allergies, lambda a: a.substance.lower())
        self.vitals = uniq(self.vitals, lambda x: (x.type, x.value))
        return self

    def counts(self) -> dict[str, int]:
        return {
            "medications": len(self.medications),
            "conditions": len(self.conditions),
            "allergies": len(self.allergies),
            "vitals": len(self.vitals),
        }


assert set(VITAL_TYPES) == set(VitalType.__args__)  # keep vocab and Literal in sync


class GroundingFlag(_Base):
    entity: Literal["medication", "condition", "allergy", "vital"]
    index: int
    field: str
    value: str
    grounded: bool
    score: float
    evidence: str | None = None


class GroundingReport(_Base):
    flags: list[GroundingFlag] = Field(default_factory=list)
    hallucination_count: int = 0
    grounded_ratio: float = 1.0

    def ungrounded(self) -> list[GroundingFlag]:
        return [f for f in self.flags if not f.grounded]


class LLMUsage(_Base):
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    repaired_json: bool = False
    cost_usd: float = 0.0
    model: str | None = None


class PipelineResult(_Base):
    extractor: str
    extraction: ExtractionResult
    grounding: GroundingReport
    fhir_bundle: dict[str, Any]
    fhir_valid: bool
    fhir_errors: list[str] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = 0.0
