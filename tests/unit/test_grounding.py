from src.grounding import fuzzy_find, ground, number_in_note
from src.schemas import Allergy, Condition, ExtractionResult, Medication, Vital

NOTE = """HPI: Pt with HTN, on Lisinopril 10 mg p.o. daily and metformin 500mg twice daily.
Allergies: NKDA. BP 148/92, HR 88, Temp 98.6 F."""


def test_grounded_extraction_has_no_hallucinations():
    r = ExtractionResult(
        medications=[Medication(name="lisinopril", dose=10, unit="mg", route="PO", frequency="QD"),
                     Medication(name="metformin", dose=500, unit="mg", frequency="BID")],
        conditions=[Condition(name="hypertension")],
        vitals=[Vital(type="systolic_bp", value=148), Vital(type="diastolic_bp", value=92),
                Vital(type="heart_rate", value=88), Vital(type="temperature", value=98.6, unit="F")],
        no_known_allergies=True,
    )
    rep = ground(r, NOTE)
    assert rep.hallucination_count == 0, rep.ungrounded()
    assert rep.grounded_ratio == 1.0


def test_fabricated_items_are_flagged_and_counted():
    r = ExtractionResult(
        medications=[Medication(name="warfarin", dose=5, unit="mg")],
        conditions=[Condition(name="asthma")],
        allergies=[Allergy(substance="penicillin", reaction="anaphylaxis")],
        vitals=[Vital(type="respiratory_rate", value=22)],
    )
    rep = ground(r, NOTE)
    assert rep.hallucination_count == 4
    assert {(f.entity, f.field) for f in rep.ungrounded()} >= {("medication", "name"), ("condition", "name"),
                                                                 ("allergy", "substance"), ("vital", "value")}


def test_wrong_dose_is_field_level_flag_not_item_hallucination():
    rep = ground(ExtractionResult(medications=[Medication(name="lisinopril", dose=40, unit="mg")]), NOTE)
    assert rep.hallucination_count == 0
    assert [(f.field, f.grounded) for f in rep.flags if f.field == "dose"] == [("dose", False)]


def test_fuzzy_match_tolerates_typos_but_not_unrelated_words():
    note = "patient takes atorvastatn 40 mg nightly"
    assert fuzzy_find("atorvastatin", note)[0]
    assert not fuzzy_find("rosuvastatin", "patient takes metformin")[0]


def test_number_matching_is_exact_token():
    assert number_in_note(10, "dose 10 mg")
    assert number_in_note(0.4, "nitro .4 mg")
    assert not number_in_note(10, "dose 100 mg")
    assert number_in_note(98.6, "t 98.6 f")


def test_nkda_flag_must_be_grounded():
    rep = ground(ExtractionResult(no_known_allergies=True), "Allergies: penicillin.")
    assert rep.hallucination_count == 1
