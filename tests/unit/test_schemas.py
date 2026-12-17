import pytest
from pydantic import ValidationError

from src.schemas import Allergy, Condition, ExtractionResult, Medication, Vital


def test_medication_normalises_abbreviations():
    m = Medication(name="Lisinopril", dose="10", unit="MG", route="p.o.", frequency="q.d.")
    assert (m.dose, m.unit, m.route, m.frequency, m.status) == (10.0, "mg", "PO", "QD", "current")
    assert Medication(name="x", route="by mouth", frequency="twice daily").model_dump()["frequency"] == "BID"
    assert Medication(name="x", frequency="q6h").frequency == "QID"
    assert Medication(name="x", frequency="q 3 hours").frequency == "Q3H"


@pytest.mark.parametrize("raw,expected", [("discontinued", "past"), ("was on", "was on"), ("active", "current")])
def test_medication_status_aliases(raw, expected):
    if expected == "was on":
        with pytest.raises(ValidationError):
            Medication(name="x", status=raw)
    else:
        assert Medication(name="x", status=raw).status == expected


def test_negative_dose_rejected():
    with pytest.raises(ValidationError):
        Medication(name="x", dose=-1)


def test_compound_bp_is_split():
    r = ExtractionResult.model_validate({"vitals": [{"type": "BP", "value": "148/92"}]})
    assert [(v.type, v.value, v.unit) for v in r.vitals] == [("systolic_bp", 148, "mmHg"), ("diastolic_bp", 92, "mmHg")]


def test_bp_without_slash_is_rejected():
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate({"vitals": [{"type": "blood pressure", "value": "148"}]})


def test_nkda_is_not_an_allergen():
    for bad in ["NKDA", "none", "No known drug allergies"]:
        with pytest.raises(ValidationError):
            Allergy(substance=bad)
    assert ExtractionResult(no_known_allergies=True).allergies == []


def test_vital_unit_defaults():
    assert Vital(type="temp", value=98.6).unit == "degF"
    assert Vital(type="temperature", value=37.0).unit == "Cel"
    assert Vital(type="SpO2", value="97%").unit == "%"
    assert Vital(type="pulse", value=80).type == "heart_rate"


def test_unknown_vital_type_rejected():
    with pytest.raises(ValidationError):
        Vital(type="mood", value=5)


def test_condition_status_aliases_and_dedupe():
    r = ExtractionResult(conditions=[Condition(name="HTN", active_or_history="chronic"),
                                     Condition(name="htn", active_or_history="resolved")])
    assert len(r.conditions) == 1 and r.conditions[0].active_or_history == "active"
    assert Condition(name="MI", active_or_history="prior").active_or_history == "history"


def test_gold_fixtures_validate(gold_records):
    for rec in gold_records:
        ExtractionResult.model_validate(rec["gold"])
