"""Extraction prompt shared by Pipeline A (Gemini) and Pipeline B (fine-tuned model).

Written from scratch for this project; it encodes the public labeling rules in docs/labeling_rules.md.
"""

from __future__ import annotations

import json

from src.schemas import ExtractionResult

SYSTEM_INSTRUCTIONS = """You are a clinical information extraction system. Read the clinical note and return ONE JSON
object with exactly these keys: medications, conditions, allergies, vitals, no_known_allergies.

Rules:
- Extract only what is explicitly stated in the note. Never infer, never invent.
- medications: {name, dose (number or null), unit, route, frequency, status}
  * status = "current" if the patient takes it now (including newly started); "past" if it was stopped,
    discontinued, switched away from, or described as "was on"/"previously on".
    Example: "was on lisinopril, switched to losartan" -> lisinopril status "past", losartan status "current".
  * Keep abbreviations as canonical codes: route PO/IV/IM/SC/SL/TOP/INH/PR/TD; frequency QD/BID/TID/QID/QHS/PRN/Q4H...
- conditions: {name, active_or_history}
  * Do NOT extract negated findings ("denies chest pain", "no history of diabetes", "negative for ...").
  * "history" only for resolved or remote problems (e.g. "prior MI", "s/p appendectomy", "pneumonia in 2019");
    ongoing chronic disease in the past medical history (e.g. hypertension) is "active".
- allergies: {substance, reaction or null}
  * If the note says NKDA / no known allergies, return allergies: [] and no_known_allergies: true.
    Never output "NKDA" as a substance.
- vitals: {type, value (number), unit}
  * type is one of systolic_bp, diastolic_bp, heart_rate, respiratory_rate, temperature, oxygen_saturation,
    weight, height, bmi.
  * Split blood pressure "148/92" into systolic_bp 148 and diastolic_bp 92 (unit mmHg).
- Output JSON only. No markdown, no commentary."""


def json_schema_hint() -> str:
    return json.dumps(ExtractionResult.model_json_schema(), separators=(",", ":"))


def build_prompt(note: str) -> str:
    return f"{SYSTEM_INSTRUCTIONS}\n\nCLINICAL NOTE:\n\"\"\"\n{note.strip()}\n\"\"\"\n\nJSON:"


def build_retry_prompt(note: str, previous_output: str, error: str) -> str:
    return (
        f"{build_prompt(note)}\n\nYour previous answer was rejected by the validator.\n"
        f"Validation error: {error[:1500]}\nPrevious answer: {previous_output[:3000]}\n"
        "Return a corrected JSON object only."
    )
