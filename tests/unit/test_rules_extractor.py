from src.eval.metrics import aggregate, score_note
from src.extraction.rules import RuleBasedExtractor

ex = RuleBasedExtractor()


def _r(note):
    return ex.extract(note).result


def test_negations_are_not_extracted():
    r = _r("Patient denies chest pain. Denies diabetes. No history of asthma. Negative for pneumonia. Has GERD.")
    assert [c.name for c in r.conditions] == ["gastroesophageal reflux disease"]


def test_switched_medication_past_vs_current():
    r = _r("He was on lisinopril 10 mg PO daily, switched to losartan 50 mg PO QD.")
    status = {m.name: m.status for m in r.medications}
    assert status == {"lisinopril": "past", "losartan": "current"}


def test_discontinued_suffix_marks_past():
    r = _r("Spironolactone was discontinued last month. Furosemide 40 mg PO BID.")
    status = {m.name: m.status for m in r.medications}
    assert status == {"spironolactone": "past", "furosemide": "current"}


def test_abbreviations_route_frequency():
    (m,) = _r("Metformin 500 mg p.o. b.i.d.").medications
    assert (m.dose, m.unit, m.route, m.frequency) == (500, "mg", "PO", "BID")


def test_nkda_without_fabricated_allergen():
    r = _r("ALLERGIES: NKDA.\nMEDICATIONS: aspirin 81 mg daily")
    assert r.no_known_allergies is True and r.allergies == []


def test_allergy_with_reaction_not_counted_as_medication():
    r = _r("ALLERGIES: Penicillin (rash), sulfa - hives\nTakes aspirin 81 mg daily.")
    assert {(a.substance, a.reaction) for a in r.allergies} == {("penicillin", "rash"), ("sulfa", "hives")}
    assert [m.name for m in r.medications] == ["aspirin"]
    assert r.no_known_allergies is False


def test_compound_vitals():
    r = _r("VITALS: BP 148/92, HR 88, RR 16, T 98.6 F, SpO2 97% on RA, weight 92 kg.")
    got = {(v.type, v.value, v.unit) for v in r.vitals}
    assert got == {("systolic_bp", 148, "mmHg"), ("diastolic_bp", 92, "mmHg"), ("heart_rate", 88, "/min"),
                   ("respiratory_rate", 16, "/min"), ("temperature", 98.6, "degF"), ("oxygen_saturation", 97, "%"),
                   ("weight", 92, "kg")}


def test_family_history_excluded():
    r = _r("Family history: mother with breast cancer. Patient has asthma.")
    assert [c.name for c in r.conditions] == ["asthma"]


def test_rules_baseline_on_synthetic_fixtures(gold_records):
    agg = aggregate([score_note(_r(rec["text"]), rec["gold"]) for rec in gold_records])
    # regression guard for the offline baseline
    assert agg["micro_entity"]["f1"] >= 0.9
    assert agg["fields"]["medication.status"]["f1"] >= 0.9
