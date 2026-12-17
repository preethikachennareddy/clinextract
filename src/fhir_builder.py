"""Map validated extractions to FHIR R4 resources and validate them with ``fhir.resources``.

``fhir.resources`` >= 7 ships R5 as its default package; the R4-compatible models live in
``fhir.resources.R4B`` (FHIR 4.3.0). For the four resources used here (MedicationStatement, Condition,
AllergyIntolerance, Observation) R4B is structurally identical to R4 4.0.1 — notably
``MedicationStatement.medicationCodeableConcept`` (R5 replaced it with ``medication``), which is why we
import from R4B and never from the R5 default.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fhir.resources.R4B.allergyintolerance import AllergyIntolerance
from fhir.resources.R4B.bundle import Bundle
from fhir.resources.R4B.condition import Condition as FhirCondition
from fhir.resources.R4B.medicationstatement import MedicationStatement
from fhir.resources.R4B.observation import Observation
from pydantic import ValidationError

from src.normalize import FREQUENCY_TABLE, ROUTE_SNOMED, UCUM, VITAL_LOINC
from src.schemas import Allergy, Condition, ExtractionResult, Medication, Vital

FHIR_VERSION = "4.0.1-compatible (R4B 4.3.0 models)"
SNOMED = "http://snomed.info/sct"
LOINC = "http://loinc.org"
UCUM_SYSTEM = "http://unitsofmeasure.org"
GTS = "http://terminology.hl7.org/CodeSystem/v3-GTSAbbreviation"
COND_CLINICAL = "http://terminology.hl7.org/CodeSystem/condition-clinical"
COND_VER = "http://terminology.hl7.org/CodeSystem/condition-ver-status"
COND_CAT = "http://terminology.hl7.org/CodeSystem/condition-category"
ALLERGY_CLINICAL = "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical"
ALLERGY_VER = "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification"
OBS_CAT = "http://terminology.hl7.org/CodeSystem/observation-category"
NO_KNOWN_ALLERGY = ("716186003", "No known allergy (situation)")
BP_PANEL = ("85354-9", "Blood pressure panel with all children optional")

ALLOWED_MED_STATUS = {"active", "completed", "entered-in-error", "intended", "stopped", "on-hold", "unknown", "not-taken"}


class FHIRValidationError(ValueError):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


def _num(v: float) -> int | float:
    return int(v) if float(v).is_integer() else v


def medication_statement(m: Medication, patient_ref: str) -> MedicationStatement:
    dosage: dict[str, Any] = {}
    text_parts = [p for p in [f"{_num(m.dose)} {m.unit or ''}".strip() if m.dose is not None else None,
                              m.route, m.frequency] if p]
    if text_parts:
        dosage["text"] = " ".join(text_parts)
    if m.route:
        code = ROUTE_SNOMED.get(m.route)
        dosage["route"] = {"text": m.route, **({"coding": [{"system": SNOMED, "code": code[0], "display": code[1]}]}
                                                if code else {})}
    if m.frequency:
        timing: dict[str, Any] = {"code": {"text": m.frequency}}
        if m.frequency == "PRN":
            dosage["asNeededBoolean"] = True
        elif m.frequency in FREQUENCY_TABLE:
            _, freq, period, unit = FREQUENCY_TABLE[m.frequency]
            timing["code"]["coding"] = [{"system": GTS, "code": m.frequency}]
            timing["repeat"] = {"frequency": freq, "period": period, "periodUnit": unit}
        dosage["timing"] = timing
    if m.dose is not None:
        q: dict[str, Any] = {"value": _num(m.dose)}
        if m.unit:
            q["unit"] = m.unit
            if m.unit in UCUM:
                q.update(system=UCUM_SYSTEM, code=UCUM[m.unit])
        dosage["doseAndRate"] = [{"doseQuantity": q}]
    status = "active" if m.status == "current" else "stopped"
    assert status in ALLOWED_MED_STATUS
    return MedicationStatement.model_validate({
        "resourceType": "MedicationStatement",
        "id": _uuid(),
        "status": status,
        "medicationCodeableConcept": {"text": m.name},
        "subject": {"reference": patient_ref},
        **({"dosage": [dosage]} if dosage else {}),
    })


def condition(c: Condition, patient_ref: str) -> FhirCondition:
    clinical = "active" if c.active_or_history == "active" else "inactive"
    return FhirCondition.model_validate({
        "resourceType": "Condition",
        "id": _uuid(),
        "clinicalStatus": {"coding": [{"system": COND_CLINICAL, "code": clinical}]},
        "verificationStatus": {"coding": [{"system": COND_VER, "code": "confirmed"}]},
        "category": [{"coding": [{"system": COND_CAT, "code": "problem-list-item"}]}],
        "code": {"text": c.name},
        "subject": {"reference": patient_ref},
    })


def allergy(a: Allergy, patient_ref: str) -> AllergyIntolerance:
    data: dict[str, Any] = {
        "resourceType": "AllergyIntolerance",
        "id": _uuid(),
        "clinicalStatus": {"coding": [{"system": ALLERGY_CLINICAL, "code": "active"}]},
        "verificationStatus": {"coding": [{"system": ALLERGY_VER, "code": "unconfirmed"}]},
        "code": {"text": a.substance},
        "patient": {"reference": patient_ref},
    }
    if a.reaction:
        data["reaction"] = [{"manifestation": [{"text": a.reaction}]}]
    return AllergyIntolerance.model_validate(data)


def no_known_allergy(patient_ref: str) -> AllergyIntolerance:
    """NKDA is represented as a single 'No known allergy' assertion — never as a fabricated allergen."""
    return AllergyIntolerance.model_validate({
        "resourceType": "AllergyIntolerance",
        "id": _uuid(),
        "clinicalStatus": {"coding": [{"system": ALLERGY_CLINICAL, "code": "active"}]},
        "verificationStatus": {"coding": [{"system": ALLERGY_VER, "code": "confirmed"}]},
        "code": {"coding": [{"system": SNOMED, "code": NO_KNOWN_ALLERGY[0], "display": NO_KNOWN_ALLERGY[1]}],
                 "text": "No known drug allergies"},
        "patient": {"reference": patient_ref},
    })


def _quantity(v: Vital) -> dict[str, Any]:
    q: dict[str, Any] = {"value": _num(v.value)}
    if v.unit:
        q["unit"] = v.unit
        if v.unit in UCUM:
            q.update(system=UCUM_SYSTEM, code=UCUM[v.unit])
    return q


def observation(v: Vital, patient_ref: str, effective: str | None = None) -> Observation:
    code, display, _ = VITAL_LOINC[v.type]
    return Observation.model_validate({
        "resourceType": "Observation",
        "id": _uuid(),
        "status": "final",
        "category": [{"coding": [{"system": OBS_CAT, "code": "vital-signs", "display": "Vital Signs"}]}],
        "code": {"coding": [{"system": LOINC, "code": code, "display": display}], "text": display},
        "subject": {"reference": patient_ref},
        **({"effectiveDateTime": effective} if effective else {}),
        "valueQuantity": _quantity(v),
    })


def build_resources(result: ExtractionResult, patient_ref: str = "Patient/example",
                    effective: str | None = None) -> list[Any]:
    """Build FHIR resources. Systolic and diastolic BP are separate Observations (one per component)."""
    res: list[Any] = []
    res += [medication_statement(m, patient_ref) for m in result.medications]
    res += [condition(c, patient_ref) for c in result.conditions]
    res += [allergy(a, patient_ref) for a in result.allergies]
    if result.no_known_allergies and not result.allergies:
        res.append(no_known_allergy(patient_ref))
    res += [observation(v, patient_ref, effective) for v in result.vitals]
    return res


def build_bundle(result: ExtractionResult, patient_ref: str = "Patient/example") -> dict[str, Any]:
    effective = datetime.now(UTC).replace(microsecond=0).isoformat()
    resources = build_resources(result, patient_ref, effective)
    bundle = Bundle.model_validate({
        "resourceType": "Bundle",
        "id": _uuid(),
        "type": "collection",
        "timestamp": effective,
        "entry": [{"fullUrl": f"urn:uuid:{r.id}", "resource": r.model_dump(mode="json", exclude_none=True)}
                  for r in resources],
    })
    return bundle.model_dump(mode="json", exclude_none=True)


_RESOURCE_TYPES = {
    "MedicationStatement": MedicationStatement,
    "Condition": FhirCondition,
    "AllergyIntolerance": AllergyIntolerance,
    "Observation": Observation,
}


def validate_bundle(bundle: dict[str, Any]) -> list[str]:
    """Re-validate a bundle (e.g. after a DB round-trip). Returns a list of error strings (empty = valid)."""
    errors: list[str] = []
    try:
        Bundle.model_validate(bundle)
    except ValidationError as exc:
        errors.append(f"Bundle: {exc.errors()[:3]}")
    for i, entry in enumerate(bundle.get("entry", [])):
        res = entry.get("resource", {})
        model = _RESOURCE_TYPES.get(res.get("resourceType"))
        if model is None:
            errors.append(f"entry[{i}]: unsupported resourceType {res.get('resourceType')!r}")
            continue
        try:
            model.model_validate(res)
        except ValidationError as exc:
            errors.append(f"entry[{i}] {res.get('resourceType')}: {exc.errors()[:3]}")
        if res.get("resourceType") == "MedicationStatement" and res.get("status") not in ALLOWED_MED_STATUS:
            errors.append(f"entry[{i}]: invalid MedicationStatement.status {res.get('status')!r}")
    return errors
