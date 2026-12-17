# ClinExtract labeling rules

These rules define the gold standard for the held-out test set, the silver labels used for fine-tuning,
the extraction prompt (`src/extraction/prompt.py`) and the rule-based extractor. When a note is ambiguous,
**label only what is explicitly stated**. Never infer a value that a reader could not point to in the text.

Scope: four domains only (medications, conditions, allergies, vitals). Everything else (procedures, labs,
imaging, family history, social history) is out of scope.

## 1. Medications → `MedicationStatement`

| Field | Rule |
|---|---|
| `name` | Drug name as written, lower-case (generic or brand). Keep salt/formulation words that are part of the name (`metoprolol succinate`). Do not map brand → generic. |
| `dose` | The numeric strength per administration (`10` for "10 mg"). For ranges (`1-2 tabs`) use the lower bound. `null` if absent. |
| `unit` | Canonical unit: `mg`, `mcg`, `g`, `mL`, `units`, `mEq`, `puffs`, `tablet`, `capsule`, `drops`. |
| `route` | Canonical code (see §5). `null` if not stated — do **not** assume PO. |
| `frequency` | Canonical code (see §5). `null` if not stated. When both a schedule and PRN appear (`TID PRN`) label the schedule (`TID`). |
| `status` | `current` or `past` (below). |

**Current vs past**

* `current`: the patient takes it now, including newly started, continued or "will continue" drugs, and
  discharge medications.
* `past`: "was on", "previously on", "used to take", "stopped", "discontinued", "d/c'd", "held",
  "switched from", "changed from", "failed", "intolerant of".
* Switches produce two items: *"was on lisinopril, switched to losartan"* → `lisinopril` = `past`,
  `losartan` = `current`.
* Drugs that are only *recommended* or *considered* ("consider starting statin") are **not** labeled.
* Negated drugs ("not on aspirin", "no anticoagulation") are **not** labeled.
* Allergens listed in an allergy section are **not** medications.

## 2. Conditions → `Condition`

* Label diagnoses, problems and affirmed presenting symptoms/complaints (e.g. chest pain in the chief
  complaint) that apply **to the patient**. Family history is excluded.
* Use a canonical, expanded lower-case name: `HTN` → `hypertension`, `DM2`/`T2DM` → `type 2 diabetes mellitus`,
  `CAD` → `coronary artery disease`, `CHF` → `congestive heart failure`, `COPD` →
  `chronic obstructive pulmonary disease`, `GERD` → `gastroesophageal reflux disease`, `afib` →
  `atrial fibrillation`, `SOB`/`dyspnea` → `shortness of breath`.
* `active_or_history`:
  * `active` — current problems **and** chronic diseases listed in the past medical history that are not
    described as resolved (HTN, diabetes, CAD in a PMH list are `active`).
  * `history` — resolved or remote events: "prior MI", "s/p MI 2012", "history of pneumonia in 2019",
    "remote history of gout", "childhood asthma, resolved", "in remission".

**Negations (never labeled)** — a condition preceded in the same clause by a negation cue is excluded:
`denies`, `no`, `not`, `negative for`, `without`, `free of`, `no history of`, `no evidence of`,
`ruled out`, `r/o` (when meaning ruled out). Examples:

| Text | Label |
|---|---|
| "denies chest pain" | — |
| "denies diabetes" | — |
| "no history of asthma" | — |
| "history of stroke ruled out" | — |
| "denies chest pain but reports dyspnea" | `shortness of breath` (the cue scope ends at *but*) |

Cue scope ends at `but`, `however`, `although`, `except`, `;`, `:` or the end of the sentence.

## 3. Allergies → `AllergyIntolerance`

* `substance`: the allergen as written, lower-case (`penicillin`, `sulfa`, `iodine contrast`).
* `reaction`: the manifestation if stated (`rash`, `hives`, `angioedema`), otherwise `null`.
  Do not invent a reaction.
* **NKDA / NKA / "no known (drug) allergies" / "Allergies: none"** → `allergies: []` and
  `no_known_allergies: true`. NKDA is **never** an allergen. In FHIR it becomes a single
  `AllergyIntolerance` coded SNOMED CT `716186003` *No known allergy*.
* Intolerances listed as allergies (e.g. "codeine – nausea") are labeled as allergies with the reaction.

## 4. Vitals → `Observation`

| `type` | Typical text | Canonical unit | LOINC |
|---|---|---|---|
| `systolic_bp` | BP **148**/92 | mmHg | 8480-6 |
| `diastolic_bp` | BP 148/**92** | mmHg | 8462-4 |
| `heart_rate` | HR, pulse, P | /min | 8867-4 |
| `respiratory_rate` | RR, resp, R | /min | 9279-1 |
| `temperature` | T, temp, Tmax | degF or Cel (as written) | 8310-5 |
| `oxygen_saturation` | SpO2, O2 sat, pulse ox | % | 2708-6 |
| `weight` | weight, wt | kg or lb (as written) | 29463-7 |
| `height` | height, ht | cm or in (as written) | 8302-2 |
| `bmi` | BMI | kg/m2 | 39156-5 |

* **Compound vitals**: a blood pressure `148/92` is **two** items, `systolic_bp 148` and `diastolic_bp 92`,
  and becomes two `Observation` resources.
* Keep the unit as written; do not convert °F ↔ °C or lb ↔ kg. If the unit is omitted, temperature > 45 is
  °F, otherwise °C.
* When a vital is repeated, label the first (admission/initial) value only.
* Supplemental-oxygen context ("on 2 L") is not part of the value.

## 5. Abbreviations

| Route | Canonical | | Frequency | Canonical |
|---|---|---|---|---|
| PO, p.o., by mouth, oral | `PO` | | QD, q.d., daily, once a day | `QD` |
| IV | `IV` | | BID, b.i.d., twice daily, q12h | `BID` |
| IM | `IM` | | TID, three times daily, q8h | `TID` |
| SC, SQ, subq, subcutaneous | `SC` | | QID, four times daily, q6h | `QID` |
| SL, sublingual | `SL` | | QHS, at bedtime, nightly | `QHS` |
| topical | `TOP` | | QAM, every morning | `QAM` |
| inhaled, INH, via inhaler | `INH` | | q4h, every 4 hours | `Q4H` |
| PR, rectal | `PR` | | QOD, every other day | `QOD` |
| transdermal, patch | `TD` | | weekly | `QW` |
| | | | PRN, as needed | `PRN` |

Other: **NKDA** = no known drug allergies (§3); **s/p** = status post (→ `history`); **h/o** = history of
(chronic → `active`, event → `history`); **d/c** = discontinued (→ medication `past`; in a discharge context
"d/c home" is not a medication term).

## 6. Annotation process

1. `python -m src.data.prepare_mtsamples --input data/raw/mtsamples.csv` writes `test_to_label.jsonl`
   pre-filled by the rule extractor.
2. An annotator corrects every item against these rules (two annotators on a 20-note overlap to measure
   agreement; resolve disagreements by updating this document).
3. Save the corrected file as `data/processed/test_gold.jsonl`. The test split is never used for prompt
   tuning, silver labeling or training.
