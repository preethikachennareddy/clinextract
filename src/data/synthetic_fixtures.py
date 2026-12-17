"""Hand-written SYNTHETIC clinical notes with gold labels (no real patient data).

These fixtures exercise every labeling rule (negation, NKDA, past vs current meds, abbreviations,
compound BP, units) and power the unit tests, the Streamlit demo and the offline benchmark.

Regenerate the JSONL with:  python -m src.data.synthetic_fixtures
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "synthetic_gold.jsonl"


def M(name, dose=None, unit=None, route=None, freq=None, status="current"):
    return dict(name=name, dose=dose, unit=unit, route=route, frequency=freq, status=status)


def C(name, status="active"):
    return dict(name=name, active_or_history=status)


def A(substance, reaction=None):
    return dict(substance=substance, reaction=reaction)


def V(vtype, value, unit):
    return dict(type=vtype, value=value, unit=unit)


NOTES = [
    ("syn-001", "Cardiology", """CHIEF COMPLAINT: Follow-up of hypertension.
HISTORY OF PRESENT ILLNESS: 62-year-old male with HTN and hyperlipidemia. He was on lisinopril 20 mg PO daily, switched to losartan 50 mg PO daily because of a dry cough. Continues atorvastatin 40 mg PO QHS. Denies chest pain or shortness of breath.
ALLERGIES: NKDA.
VITAL SIGNS: BP 148/92, HR 76, RR 14, Temp 98.2 F, SpO2 98% on room air.""",
     dict(medications=[M("lisinopril", 20, "mg", "PO", "QD", "past"), M("losartan", 50, "mg", "PO", "QD"),
                       M("atorvastatin", 40, "mg", "PO", "QHS")],
          conditions=[C("hypertension"), C("hyperlipidemia")], allergies=[], no_known_allergies=True,
          vitals=[V("systolic_bp", 148, "mmHg"), V("diastolic_bp", 92, "mmHg"), V("heart_rate", 76, "/min"),
                  V("respiratory_rate", 14, "/min"), V("temperature", 98.2, "degF"), V("oxygen_saturation", 98, "%")])),
    ("syn-002", "Endocrinology", """SUBJECTIVE: 55-year-old female with type 2 diabetes mellitus here for routine visit. Takes metformin 1000 mg BID and glipizide 5 mg PO QD. Denies polyuria. No history of hypertension.
ALLERGIES: Penicillin (rash); sulfa (hives).
OBJECTIVE: Weight 88 kg, height 165 cm, BMI 32.3. BP 128/78, pulse 82.""",
     dict(medications=[M("metformin", 1000, "mg", None, "BID"), M("glipizide", 5, "mg", "PO", "QD")],
          conditions=[C("type 2 diabetes mellitus")], allergies=[A("penicillin", "rash"), A("sulfa", "hives")],
          no_known_allergies=False,
          vitals=[V("weight", 88, "kg"), V("height", 165, "cm"), V("bmi", 32.3, "kg/m2"), V("systolic_bp", 128, "mmHg"),
                  V("diastolic_bp", 78, "mmHg"), V("heart_rate", 82, "/min")])),
    ("syn-003", "Emergency Medicine", """HPI: 71-year-old with COPD and atrial fibrillation presents with worsening dyspnea. He is on apixaban 5 mg PO BID and albuterol inhaler 2 puffs INH Q4H PRN. Previously on warfarin, stopped due to labile INR. Prior pneumonia in 2019. Denies fever.
ALLERGIES: Allergic to codeine causing nausea.
VITALS: T 99.1 F, HR 104, BP 136/84, RR 22, O2 sat 91% on RA.""",
     dict(medications=[M("apixaban", 5, "mg", "PO", "BID"), M("albuterol", 2, "puffs", "INH", "Q4H"),
                       M("warfarin", status="past")],
          conditions=[C("chronic obstructive pulmonary disease"), C("atrial fibrillation"), C("shortness of breath"),
                      C("pneumonia", "history")],
          allergies=[A("codeine", "nausea")], no_known_allergies=False,
          vitals=[V("temperature", 99.1, "degF"), V("heart_rate", 104, "/min"), V("systolic_bp", 136, "mmHg"),
                  V("diastolic_bp", 84, "mmHg"), V("respiratory_rate", 22, "/min"), V("oxygen_saturation", 91, "%")])),
    ("syn-004", "General Medicine", """ASSESSMENT: Patient denies diabetes and denies chest pain. Has GERD managed with omeprazole 20 mg PO daily. Hypothyroidism on levothyroxine 75 mcg PO QAM.
Allergies: No known drug allergies.
Vitals: BP 118/74, HR 68, temperature 36.8 C, weight 70 kg.""",
     dict(medications=[M("omeprazole", 20, "mg", "PO", "QD"), M("levothyroxine", 75, "mcg", "PO", "QAM")],
          conditions=[C("gastroesophageal reflux disease"), C("hypothyroidism")], allergies=[], no_known_allergies=True,
          vitals=[V("systolic_bp", 118, "mmHg"), V("diastolic_bp", 74, "mmHg"), V("heart_rate", 68, "/min"),
                  V("temperature", 36.8, "Cel"), V("weight", 70, "kg")])),
    ("syn-005", "Nephrology", """HISTORY: 68-year-old woman with chronic kidney disease and congestive heart failure. Furosemide 40 mg PO BID. Metoprolol succinate 50 mg PO daily. Spironolactone was discontinued last month for hyperkalemia.
ALLERGIES: lisinopril - angioedema
PHYSICAL EXAM: Blood pressure 142/88. Heart rate 64. Respiratory rate 18. Weight 176 lbs.""",
     dict(medications=[M("furosemide", 40, "mg", "PO", "BID"), M("metoprolol succinate", 50, "mg", "PO", "QD"),
                       M("spironolactone", status="past")],
          conditions=[C("chronic kidney disease"), C("congestive heart failure")],
          allergies=[A("lisinopril", "angioedema")], no_known_allergies=False,
          vitals=[V("systolic_bp", 142, "mmHg"), V("diastolic_bp", 88, "mmHg"), V("heart_rate", 64, "/min"),
                  V("respiratory_rate", 18, "/min"), V("weight", 176, "lb")])),
    ("syn-006", "Psychiatry", """HPI: 34-year-old with depression and anxiety. Was on fluoxetine 20 mg daily, changed to sertraline 50 mg PO QD. Takes trazodone 50 mg QHS PRN for sleep. Denies suicidal ideation. Negative for migraine.
ALLERGIES: NKA.
VITALS: BP 122/80, P 72.""",
     dict(medications=[M("fluoxetine", 20, "mg", None, "QD", "past"), M("sertraline", 50, "mg", "PO", "QD"),
                       M("trazodone", 50, "mg", None, "QHS")],
          conditions=[C("depression"), C("anxiety")], allergies=[], no_known_allergies=True,
          vitals=[V("systolic_bp", 122, "mmHg"), V("diastolic_bp", 80, "mmHg"), V("heart_rate", 72, "/min")])),
    ("syn-007", "Orthopedics", """CHIEF COMPLAINT: Low back pain.
HPI: 45-year-old male with osteoarthritis. Takes ibuprofen 600 mg PO TID PRN and cyclobenzaprine 10 mg PO QHS. History of stroke ruled out. Remote history of gout.
ALLERGIES: Aspirin (GI upset).
VITALS: BP 130/85, HR 80, RR 16, SpO2 99%.""",
     dict(medications=[M("ibuprofen", 600, "mg", "PO", "TID"), M("cyclobenzaprine", 10, "mg", "PO", "QHS")],
          conditions=[C("back pain"), C("osteoarthritis"), C("gout", "history")],
          allergies=[A("aspirin", "gi upset")], no_known_allergies=False,
          vitals=[V("systolic_bp", 130, "mmHg"), V("diastolic_bp", 85, "mmHg"), V("heart_rate", 80, "/min"),
                  V("respiratory_rate", 16, "/min"), V("oxygen_saturation", 99, "%")])),
    ("syn-008", "Pulmonology", """The patient has asthma and obstructive sleep apnea. She uses fluticasone 2 puffs INH BID and montelukast 10 mg PO nightly. Previously took prednisone, which was stopped in January. No evidence of pneumonia.
Allergies: NKDA
Vital signs: temp 37.2 C, pulse 90, BP 110/70, respirations 20, oxygen saturation 95%.""",
     dict(medications=[M("fluticasone", 2, "puffs", "INH", "BID"), M("montelukast", 10, "mg", "PO", "QHS"),
                       M("prednisone", status="past")],
          conditions=[C("asthma"), C("sleep apnea")], allergies=[], no_known_allergies=True,
          vitals=[V("temperature", 37.2, "Cel"), V("heart_rate", 90, "/min"), V("systolic_bp", 110, "mmHg"),
                  V("diastolic_bp", 70, "mmHg"), V("respiratory_rate", 20, "/min"), V("oxygen_saturation", 95, "%")])),
    ("syn-009", "Internal Medicine", """PAST MEDICAL HISTORY: Coronary artery disease, s/p myocardial infarction 2012, hypertension.
MEDICATIONS: Aspirin 81 mg PO daily, clopidogrel 75 mg PO daily, metoprolol tartrate 25 mg PO BID, nitroglycerin 0.4 mg SL PRN chest pain.
ALLERGIES: Iodine contrast (hives).
VITALS: BP 156/94, HR 58, Temp 97.9 F.""",
     dict(medications=[M("aspirin", 81, "mg", "PO", "QD"), M("clopidogrel", 75, "mg", "PO", "QD"),
                       M("metoprolol tartrate", 25, "mg", "PO", "BID"), M("nitroglycerin", 0.4, "mg", "SL", "PRN")],
          conditions=[C("coronary artery disease"), C("myocardial infarction", "history"), C("hypertension")],
          allergies=[A("iodine contrast", "hives")], no_known_allergies=False,
          vitals=[V("systolic_bp", 156, "mmHg"), V("diastolic_bp", 94, "mmHg"), V("heart_rate", 58, "/min"),
                  V("temperature", 97.9, "degF")])),
    ("syn-010", "Infectious Disease", """HPI: 29-year-old female with urinary tract infection. Started nitrofurantoin 100 mg PO BID. Denies fever or abdominal pain. No known allergies.
VITALS: T 98.9 F, HR 86, BP 116/72.""",
     dict(medications=[M("nitrofurantoin", 100, "mg", "PO", "BID")], conditions=[C("urinary tract infection")],
          allergies=[], no_known_allergies=True,
          vitals=[V("temperature", 98.9, "degF"), V("heart_rate", 86, "/min"), V("systolic_bp", 116, "mmHg"),
                  V("diastolic_bp", 72, "mmHg")])),
    ("syn-011", "Geriatrics", """ASSESSMENT/PLAN: 82-year-old with dementia and osteoporosis. Donepezil 10 mg PO QHS. Vitamin D 1000 units PO daily. Alendronate was held. Denies falls.
ALLERGIES: morphine - confusion
VITALS: BP 104/62, HR 70, weight 52 kg.""",
     dict(medications=[M("donepezil", 10, "mg", "PO", "QHS"), M("vitamin d", 1000, "units", "PO", "QD"),
                       M("alendronate", status="past")],
          conditions=[C("dementia"), C("osteoporosis")], allergies=[A("morphine", "confusion")], no_known_allergies=False,
          vitals=[V("systolic_bp", 104, "mmHg"), V("diastolic_bp", 62, "mmHg"), V("heart_rate", 70, "/min"),
                  V("weight", 52, "kg")])),
    ("syn-012", "Neurology", """HPI: 40-year-old with migraine headaches and seizure disorder. Currently taking levetiracetam 500 mg PO BID and topiramate 25 mg PO BID. She was previously on phenytoin. No history of stroke.
Allergies: Carbamazepine (rash)
VITALS: BP 124/76, HR 74, RR 12, SpO2 100%.""",
     dict(medications=[M("levetiracetam", 500, "mg", "PO", "BID"), M("topiramate", 25, "mg", "PO", "BID"),
                       M("phenytoin", status="past")],
          conditions=[C("migraine"), C("seizure disorder")], allergies=[A("carbamazepine", "rash")],
          no_known_allergies=False,
          vitals=[V("systolic_bp", 124, "mmHg"), V("diastolic_bp", 76, "mmHg"), V("heart_rate", 74, "/min"),
                  V("respiratory_rate", 12, "/min"), V("oxygen_saturation", 100, "%")])),
]


def records() -> list[dict]:
    return [{"id": i, "specialty": s, "source": "synthetic", "text": t, "gold": g} for i, s, t, g in NOTES]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in records():
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(NOTES)} synthetic notes -> {OUT}")


if __name__ == "__main__":
    main()
