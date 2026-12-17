from fhir.resources.R4B.bundle import Bundle
from fhir.resources.R4B.medicationstatement import MedicationStatement

from src.fhir_builder import NO_KNOWN_ALLERGY, build_bundle, build_resources, validate_bundle
from src.schemas import Allergy, Condition, ExtractionResult, Medication, Vital


def _types(bundle):
    return [e["resource"]["resourceType"] for e in bundle["entry"]]


def test_all_four_domains_map_to_valid_r4_resources():
    r = ExtractionResult(
        medications=[Medication(name="losartan", dose=50, unit="mg", route="PO", frequency="QD")],
        conditions=[Condition(name="hypertension")],
        allergies=[Allergy(substance="penicillin", reaction="rash")],
        vitals=[Vital(type="heart_rate", value=88)],
    )
    bundle = build_bundle(r)
    Bundle.model_validate(bundle)
    assert validate_bundle(bundle) == []
    assert _types(bundle) == ["MedicationStatement", "Condition", "AllergyIntolerance", "Observation"]


def test_medication_statement_r4_shape_and_status():
    current, past = build_resources(ExtractionResult(medications=[
        Medication(name="losartan", dose=50, unit="mg", route="PO", frequency="BID"),
        Medication(name="lisinopril", status="past"),
    ]))
    assert isinstance(current, MedicationStatement)
    d = current.model_dump(mode="json", exclude_none=True)
    assert d["status"] == "active"
    assert d["medicationCodeableConcept"]["text"] == "losartan"  # R4 field (R5 renamed it)
    dosage = d["dosage"][0]
    assert dosage["route"]["coding"][0]["code"] == "26643006"
    assert dosage["timing"]["repeat"] == {"frequency": 2, "period": 1.0, "periodUnit": "d"}
    assert dosage["doseAndRate"][0]["doseQuantity"]["value"] == 50
    assert past.status == "stopped"


def test_compound_bp_becomes_two_observations():
    r = ExtractionResult.model_validate({"vitals": [{"type": "blood_pressure", "value": "148/92", "unit": "mmHg"}]})
    obs = [x.model_dump(mode="json", exclude_none=True) for x in build_resources(r)]
    assert [o["code"]["coding"][0]["code"] for o in obs] == ["8480-6", "8462-4"]
    assert [o["valueQuantity"]["value"] for o in obs] == [148, 92]
    assert all(o["valueQuantity"]["code"] == "mm[Hg]" for o in obs)
    assert all(o["category"][0]["coding"][0]["code"] == "vital-signs" for o in obs)


def test_nkda_maps_to_no_known_allergy_not_fabricated_allergen():
    bundle = build_bundle(ExtractionResult(no_known_allergies=True))
    allergies = [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "AllergyIntolerance"]
    assert len(allergies) == 1
    assert allergies[0]["code"]["coding"][0]["code"] == NO_KNOWN_ALLERGY[0]
    assert "reaction" not in allergies[0]


def test_no_allergy_resource_when_nothing_documented():
    assert build_bundle(ExtractionResult()).get("entry", []) == []


def test_condition_history_maps_to_inactive():
    (c,) = build_resources(ExtractionResult(conditions=[Condition(name="MI", active_or_history="history")]))
    assert c.clinicalStatus.coding[0].code == "inactive"


def test_temperature_ucum_unit():
    (o,) = build_resources(ExtractionResult(vitals=[Vital(type="temperature", value=98.6)]))
    assert o.valueQuantity.code == "[degF]" and o.code.coding[0].code == "8310-5"


def test_validate_bundle_catches_bad_resource():
    bundle = build_bundle(ExtractionResult(medications=[Medication(name="x")]))
    bundle["entry"][0]["resource"]["status"] = "bogus"
    assert validate_bundle(bundle)
    bundle["entry"][0]["resource"] = {"resourceType": "Patient"}
    assert any("unsupported" in e for e in validate_bundle(bundle))


def test_gold_fixtures_produce_valid_bundles(gold_records):
    for rec in gold_records:
        assert validate_bundle(build_bundle(ExtractionResult.model_validate(rec["gold"]))) == []
