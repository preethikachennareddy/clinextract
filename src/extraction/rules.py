"""Deterministic rule-based extractor.

Purpose:
  * an offline baseline that runs without any API key (so the API, worker and Streamlit demo work
    out of the box),
  * a cheap "silver label" fallback for training data when LLM output cannot be used for training,
  * a reference point in the A/B comparison.

It implements the labeling rules in docs/labeling_rules.md with a NegEx-style negation window,
past/current medication cue detection, NKDA handling and compound blood-pressure splitting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.extraction.base import ExtractionOutput, Extractor
from src.normalize import (
    FREQUENCY_TABLE,
    NKDA_PATTERNS,
    ROUTE_SYNONYMS,
)
from src.schemas import Allergy, Condition, ExtractionResult, LLMUsage, Medication, Vital

# ------------------------------------------------------------------ lexicons
_SINGLE_DRUGS = """
acetaminophen albuterol alendronate allopurinol alprazolam amiodarone amitriptyline amlodipine amoxicillin
amoxicillin-clavulanate ampicillin apixaban aripiprazole aspirin atenolol atorvastatin azithromycin
baclofen budesonide bumetanide buprenorphine bupropion buspirone captopril carbamazepine carvedilol
cefazolin ceftriaxone cephalexin cetirizine ciprofloxacin citalopram clonazepam clonidine clopidogrel
colchicine cyclobenzaprine dexamethasone diazepam diclofenac digoxin diltiazem diphenhydramine docusate
donepezil doxycycline duloxetine enalapril enoxaparin escitalopram esomeprazole estradiol famotidine
fentanyl finasteride fluconazole fluoxetine fluticasone furosemide gabapentin glimepiride glipizide
glyburide guaifenesin haloperidol heparin hydralazine hydrochlorothiazide hctz hydrocodone
hydroxychloroquine hydroxyzine ibuprofen insulin ipratropium isosorbide ketorolac labetalol lamotrigine
lansoprazole levetiracetam levofloxacin levothyroxine lidocaine lisinopril lithium loratadine lorazepam
losartan meclizine meloxicam metformin methadone methocarbamol methotrexate methylprednisolone
metoclopramide metolazone metoprolol metronidazole midazolam mirtazapine montelukast morphine naproxen
nifedipine nitrofurantoin nitroglycerin norco omeprazole ondansetron oxybutynin oxycodone pantoprazole
paroxetine penicillin phenytoin pioglitazone pravastatin prednisone pregabalin prochlorperazine
promethazine propranolol quetiapine ramipril ranitidine risperidone rivaroxaban rosuvastatin senna
sertraline sildenafil simvastatin sitagliptin spironolactone sucralfate sulfamethoxazole-trimethoprim
bactrim tamsulosin tiotropium topiramate tramadol trazodone valacyclovir valsartan vancomycin venlafaxine
verapamil warfarin zolpidem lipitor coumadin plavix synthroid lasix zoloft prozac xanax tylenol motrin
advil eliquis xarelto glucophage norvasc toprol zocor protonix prilosec flomax ambien lantus humalog
neurontin
"""
# multi-word drugs
_MULTI = [
    "ferrous sulfate", "folic acid", "insulin glargine", "insulin lispro", "isosorbide mononitrate",
    "magnesium oxide", "metoprolol succinate", "metoprolol tartrate", "potassium chloride", "vitamin d",
    "vitamin d3", "fish oil",
]
_DRUG_TERMS = sorted(set(_SINGLE_DRUGS.split()) | set(_MULTI), key=len, reverse=True)
_DRUG_RE = re.compile(r"\b(" + "|".join(re.escape(d) for d in _DRUG_TERMS) + r")\b", re.IGNORECASE)

_MED_UNITS = ["mg", "mcg", "µg", "ug", "gm", "g", "ml", "cc", "units", "unit", "iu", "meq", "puffs", "puff",
              "tabs", "tablets", "tablet", "tab", "caps", "capsule", "drops"]
_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(" + "|".join(re.escape(u) for u in _MED_UNITS) + r")\b", re.IGNORECASE)
_ROUTE_RE = re.compile(
    r"(?<![a-z])(" + "|".join(re.escape(f) for forms in ROUTE_SYNONYMS.values() for f in sorted(forms, key=len, reverse=True)
                              if f not in {"ou", "os", "od eye", "patch", "neb"}) + r")(?![a-z])",
    re.IGNORECASE,
)
_FREQ_FORMS = sorted({f for v in FREQUENCY_TABLE.values() for f in v[0]} | {"q4h", "q6h", "q8h", "q12h"},
                     key=len, reverse=True)
_FREQ_RE = re.compile(r"(?<![a-z])(" + "|".join(re.escape(f) for f in _FREQ_FORMS) + r"|q\s?\d{1,2}\s?h)(?![a-z])",
                      re.IGNORECASE)
_GENERIC_DOSED_RE = re.compile(
    r"\b([A-Za-z][A-Za-z\-]{3,})\s+(\d+(?:\.\d+)?)\s*(mg|mcg|units|meq)\b", re.IGNORECASE
)
_NOT_DRUGS = {
    "dose", "doses", "total", "about", "approximately", "given", "take", "takes", "taking", "daily", "with",
    "and", "then", "also", "was", "were", "the", "from", "weight", "lost", "gained", "over", "only",
    "every", "plus", "drip", "bolus", "receive", "received", "increase", "increased", "decrease",
    "decreased", "reduce", "reduced", "load", "loading",
}

CONDITIONS: dict[str, list[str]] = {
    "hypertension": ["hypertension", "htn", "high blood pressure"],
    "type 2 diabetes mellitus": ["type 2 diabetes mellitus", "type 2 diabetes", "type ii diabetes", "t2dm", "dm2",
                                 "dm ii", "niddm", "diabetes mellitus type 2", "non-insulin-dependent diabetes"],
    "type 1 diabetes mellitus": ["type 1 diabetes mellitus", "type 1 diabetes", "t1dm", "dm1", "iddm"],
    "diabetes mellitus": ["diabetes mellitus", "diabetes", "dm"],
    "hyperlipidemia": ["hyperlipidemia", "hld", "dyslipidemia", "hypercholesterolemia", "high cholesterol"],
    "coronary artery disease": ["coronary artery disease", "cad", "ischemic heart disease"],
    "myocardial infarction": ["myocardial infarction", "heart attack", "mi", "nstemi", "stemi"],
    "congestive heart failure": ["congestive heart failure", "chf", "heart failure", "hfref", "hfpef"],
    "atrial fibrillation": ["atrial fibrillation", "afib", "a-fib", "a fib", "af"],
    "chronic obstructive pulmonary disease": ["chronic obstructive pulmonary disease", "copd", "emphysema"],
    "asthma": ["asthma"],
    "chronic kidney disease": ["chronic kidney disease", "ckd", "chronic renal insufficiency"],
    "gastroesophageal reflux disease": ["gastroesophageal reflux disease", "gerd", "acid reflux", "reflux"],
    "hypothyroidism": ["hypothyroidism"],
    "hyperthyroidism": ["hyperthyroidism"],
    "depression": ["depression", "major depressive disorder", "mdd"],
    "anxiety": ["anxiety", "generalized anxiety disorder", "gad"],
    "osteoarthritis": ["osteoarthritis", "oa", "degenerative joint disease", "djd"],
    "rheumatoid arthritis": ["rheumatoid arthritis"],
    "obesity": ["obesity", "morbid obesity", "obese"],
    "stroke": ["stroke", "cerebrovascular accident", "cva"],
    "transient ischemic attack": ["transient ischemic attack", "tia"],
    "pneumonia": ["pneumonia"],
    "urinary tract infection": ["urinary tract infection", "uti"],
    "deep vein thrombosis": ["deep vein thrombosis", "dvt"],
    "pulmonary embolism": ["pulmonary embolism"],
    "anemia": ["anemia"],
    "migraine": ["migraine", "migraines", "migraine headaches"],
    "seizure disorder": ["seizure disorder", "epilepsy", "seizures"],
    "sleep apnea": ["obstructive sleep apnea", "sleep apnea", "osa"],
    "cancer": ["cancer", "carcinoma", "malignancy"],
    "breast cancer": ["breast cancer"],
    "prostate cancer": ["prostate cancer"],
    "benign prostatic hyperplasia": ["benign prostatic hyperplasia", "bph"],
    "gout": ["gout"],
    "cirrhosis": ["cirrhosis"],
    "hepatitis c": ["hepatitis c", "hcv"],
    "appendicitis": ["appendicitis"],
    "cholecystitis": ["cholecystitis"],
    "chest pain": ["chest pain"],
    "shortness of breath": ["shortness of breath", "sob", "dyspnea"],
    "abdominal pain": ["abdominal pain"],
    "headache": ["headache", "headaches"],
    "back pain": ["back pain", "low back pain"],
    "fever": ["fever", "fevers"],
    "nausea": ["nausea"],
    "cellulitis": ["cellulitis"],
    "osteoporosis": ["osteoporosis"],
    "dementia": ["dementia", "alzheimer's disease", "alzheimer disease"],
    "parkinson disease": ["parkinson's disease", "parkinson disease"],
}
# Ambiguous short abbreviations only count when written in upper case in the note.
_CASE_SENSITIVE = {"dm", "mi", "af", "oa", "gad", "mdd", "osa", "sob", "cad", "chf", "htn", "djd", "hld", "bph", "uti",
                   "dvt", "cva", "tia", "hcv"}

_COND_PATTERNS: list[tuple[re.Pattern, str]] = []
for canonical, forms in CONDITIONS.items():
    for form in sorted(forms, key=len, reverse=True):
        flags = 0 if form in _CASE_SENSITIVE else re.IGNORECASE
        text = form.upper() if form in _CASE_SENSITIVE else re.escape(form)
        _COND_PATTERNS.append((re.compile(r"(?<![A-Za-z])" + text + r"(?![A-Za-z])", flags), canonical))
_COND_PATTERNS.sort(key=lambda p: -len(p[0].pattern))

NEGATION_CUES = re.compile(
    r"\b(denies|denied|deny|denying|no|not|negative\s+for|without|free\s+of|ruled\s+out|rules\s+out|"
    r"r/o|no\s+history\s+of|no\s+hx\s+of|no\s+evidence\s+of|absence\s+of|never\s+had|nor|neither)\b",
    re.IGNORECASE,
)
NEG_TERMINATORS = re.compile(r"\b(but|however|although|except|aside\s+from|which|who|presents?\s+with|reports?)\b|[;:]",
                             re.IGNORECASE)
POST_NEGATION = re.compile(r"^\W{0,3}(was|were|has\s+been|is)?\s*(ruled\s+out|negative|absent|unlikely)\b", re.IGNORECASE)
HISTORY_CUES = re.compile(
    r"\b(prior|previous|previously|remote|resolved|s/p|status\s+post|childhood|former|in\s+remission|healed|"
    r"treated\s+for|years\s+ago|history\s+of\s+\w+\s+in\s+(19|20)\d\d)\b",
    re.IGNORECASE,
)
HISTORY_SUFFIX = re.compile(r"^[^.;]{0,30}\b(in\s+(19|20)\d\d|\d+\s+years\s+ago|resolved|as\s+a\s+child|in\s+the\s+past)\b",
                            re.IGNORECASE)

MED_PAST_CUES = re.compile(
    r"\b(was\s+on|were\s+on|had\s+been\s+on|previously\s+on|previously|formerly|used\s+to\s+take|stopped|"
    r"discontinued|d/c'?d|switched\s+from|changed\s+from|came\s+off|taken\s+off|off\s+of|failed|"
    r"intolerant\s+of|history\s+of\s+taking|held)\b",
    re.IGNORECASE,
)
MED_CURRENT_CUES = re.compile(
    r"\b(switched\s+to|changed\s+to|started\s+on|started|now\s+on|now\s+takes|transitioned\s+to|"
    r"replaced\s+with|continue|continues|currently\s+(on|takes|taking)|takes|taking|is\s+on|remains\s+on)\b",
    re.IGNORECASE,
)
MED_PAST_SUFFIX = re.compile(r"^[^.;]{0,25}\b(was|were|has\s+been|had\s+been)\s+(stopped|discontinued|held|switched)\b",
                             re.IGNORECASE)

HEADER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z /&]{2,40}):\s*")
ALLERGY_HEADER_RE = re.compile(r"^\s*(drug\s+)?allerg(y|ies)\s*(:|-)\s*(?P<rest>.*)$", re.IGNORECASE)
ALLERGIC_TO_RE = re.compile(
    r"\ballerg(?:ic|y)\s+to\s+(?P<sub>[A-Za-z][A-Za-z0-9\- ]{1,40}?)"
    r"(?:\s*\((?P<rx1>[^)]+)\)|\s+(?:causing|which\s+causes|with|resulting\s+in|that\s+causes|gives\s+(?:her|him|them)?)\s+"
    r"(?P<rx2>[A-Za-z ]{2,30}?))?(?=[,.;]|\s+and\s|$)",
    re.IGNORECASE,
)

VITAL_RES: list[tuple[str, re.Pattern]] = [
    ("bp", re.compile(r"\b(?:BP|B/P|blood\s+pressure)\s*(?:of|was|is|:|=)?\s*(\d{2,3})\s*/\s*(\d{2,3})", re.IGNORECASE)),
    ("heart_rate", re.compile(r"\b(?:HR|heart\s+rate|pulse(?:\s+rate)?|P)\s*(?:of|was|is|:|=)?\s*(\d{2,3})(?:\s*(bpm|/min|beats))?", re.IGNORECASE)),
    ("respiratory_rate", re.compile(r"\b(?:RR|resp(?:iratory)?\s*(?:rate)?|respirations|R)\s*(?:of|was|is|:|=)?\s*(\d{1,2})(?:\s*(/min|breaths))?", re.IGNORECASE)),
    ("temperature", re.compile(r"\b(?:T|temp(?:erature)?|Tmax)\s*(?:of|was|is|:|=)?\s*(\d{2,3}(?:\.\d{1,2})?)\s*(?:°|degrees)?\s*([FC])?\b", re.IGNORECASE)),
    ("oxygen_saturation", re.compile(r"\b(?:SpO2|SaO2|O2\s*sat(?:uration)?s?|oxygen\s+saturation|sat(?:uration)?s?|pulse\s+ox)\s*(?:of|was|is|:|=)?\s*(\d{2,3})\s*%", re.IGNORECASE)),
    ("weight", re.compile(r"\b(?:weight|wt)\s*(?:of|was|is|:|=)?\s*(\d{2,3}(?:\.\d{1,2})?)\s*(kg|kgs|lb|lbs|pounds)\b", re.IGNORECASE)),
    ("height", re.compile(r"\b(?:height|ht)\s*(?:of|was|is|:|=)?\s*(\d{1,3}(?:\.\d{1,2})?)\s*(cm|in|inches|m)\b", re.IGNORECASE)),
    ("bmi", re.compile(r"\b(?:BMI|body\s+mass\s+index)\s*(?:of|was|is|:|=)?\s*(\d{2}(?:\.\d{1,2})?)", re.IGNORECASE)),
]
_VITAL_RANGES = {
    "heart_rate": (25, 250), "respiratory_rate": (4, 70), "oxygen_saturation": (50, 100),
    "temperature": (30, 110), "bmi": (10, 90),
}


@dataclass
class _Clause:
    text: str
    start: int
    header: str | None = None


def _clauses(note: str) -> list[_Clause]:
    """Split into sentence-like clauses (lines, then sentence punctuation). Offsets are kept."""
    out: list[_Clause] = []
    for m in re.finditer(r"[^\n]+", note):
        line, base = m.group(), m.start()
        hm = HEADER_RE.match(line)
        skip = hm.end() if hm else 0
        pos = skip
        for part in re.split(r"(?<!\.[A-Za-z]\.)(?<=[.!?])\s+(?=[A-Z])", line[skip:]):
            idx = line.find(part, pos)
            out.append(_Clause(part, base + idx, hm.group(1).lower() if hm else None))
            pos = idx + len(part)
    return out


def _is_negated(clause: str, start: int, end: int) -> bool:
    window = clause[max(0, start - 80):start]
    # only consider the part after the last terminator
    parts = NEG_TERMINATORS.split(window)
    tail = parts[-1] if parts else window
    if NEGATION_CUES.search(tail):
        return True
    return bool(POST_NEGATION.search(clause[end:end + 30]))


class RuleBasedExtractor(Extractor):
    name = "rules"

    # ------------------------------------------------------------- medications
    def _medications(self, note: str) -> list[Medication]:
        meds: list[Medication] = []
        for cl in _clauses(note):
            if cl.header and "allerg" in cl.header:
                continue
            text = cl.text
            mentions = [(m.start(), m.end(), m.group(1)) for m in _DRUG_RE.finditer(text)]
            covered = [(s, e) for s, e, _ in mentions]
            for m in _GENERIC_DOSED_RE.finditer(text):
                word = m.group(1)
                if word.lower() in _NOT_DRUGS or any(s <= m.start() < e for s, e in covered):
                    continue
                if _COND_LOOKUP_RE.search(word):
                    continue
                mentions.append((m.start(1), m.end(1), word))
            mentions.sort()
            # drop mentions contained in an earlier one (e.g. "metoprolol" inside "metoprolol succinate")
            filtered: list[tuple[int, int, str]] = []
            for s, e, w in mentions:
                if filtered and s < filtered[-1][1]:
                    continue
                filtered.append((s, e, w))
            for i, (s, e, word) in enumerate(filtered):
                nxt = filtered[i + 1][0] if i + 1 < len(filtered) else len(text)
                window = text[e:min(nxt, e + 70)]
                window = re.split(r";|(?<!\.[A-Za-z])\.\s+(?=[A-Z])", window)[0]
                prev_end = filtered[i - 1][1] if i > 0 else 0
                prefix = text[prev_end:s]
                if re.search(r"(?i)allerg(ic|y|ies)\s+(to\s+)?$", text[max(0, s - 20):s]):
                    continue  # allergen, not a medication
                if NEGATION_CUES.search(prefix[-25:]) and re.search(r"\b(no|not|denies)\s*$", prefix, re.I):
                    continue  # "not on aspirin"
                dose = unit = route = freq = None
                dm = _DOSE_RE.search(window)
                if dm:
                    dose, unit = float(dm.group(1)), dm.group(2)
                rm = _ROUTE_RE.search(window)
                if rm:
                    route = rm.group(1)
                fm = _FREQ_RE.search(window)
                if fm:
                    freq = fm.group(1)
                status = "current"
                cues = [(c.start(), "past") for c in MED_PAST_CUES.finditer(prefix)]
                cues += [(c.start(), "current") for c in MED_CURRENT_CUES.finditer(prefix)]
                if cues:
                    status = max(cues)[1]
                if MED_PAST_SUFFIX.search(text[e:nxt]):
                    status = "past"
                meds.append(Medication(name=word.lower(), dose=dose, unit=unit, route=route, frequency=freq,
                                       status=status))
        return meds

    # ------------------------------------------------------------- conditions
    def _conditions(self, note: str) -> list[Condition]:
        found: dict[str, Condition] = {}
        for cl in _clauses(note):
            if cl.header and "allerg" in cl.header:
                continue  # reactions in an allergy list are not patient conditions
            text = cl.text
            taken: list[tuple[int, int]] = []
            for pat, canonical in _COND_PATTERNS:
                for m in pat.finditer(text):
                    if any(s < m.end() and m.start() < e for s, e in taken):
                        continue
                    taken.append((m.start(), m.end()))
                    if _is_negated(text, m.start(), m.end()):
                        continue
                    if re.search(r"(?i)family\s+history|mother|father|sister|brother", text[max(0, m.start() - 60):m.start()]):
                        continue  # family history is not the patient's condition
                    prefix = text[max(0, m.start() - 60):m.start()]
                    hist = bool(HISTORY_CUES.search(prefix)) or bool(HISTORY_SUFFIX.search(text[m.end():]))
                    status = "history" if hist else "active"
                    if canonical not in found or found[canonical].active_or_history == "history":
                        found[canonical] = Condition(name=canonical, active_or_history=status)
        # a generic "diabetes mellitus" is redundant when a typed diabetes was found
        if "diabetes mellitus" in found and ({"type 2 diabetes mellitus", "type 1 diabetes mellitus"} & found.keys()):
            found.pop("diabetes mellitus")
        return list(found.values())

    # ------------------------------------------------------------- allergies
    def _allergies(self, note: str) -> tuple[list[Allergy], bool]:
        nkda = bool(NKDA_PATTERNS.search(note))
        allergies: list[Allergy] = []
        lines = note.splitlines()
        for i, line in enumerate(lines):
            hm = ALLERGY_HEADER_RE.match(line)
            if not hm:
                continue
            rest = hm.group("rest").strip()
            if not rest and i + 1 < len(lines):
                rest = lines[i + 1].strip()
            if not rest or NKDA_PATTERNS.search(rest) or re.match(r"(?i)(none|no\b|denies)", rest):
                continue
            for item in re.split(r",|;|\band\b", rest):
                item = re.sub(r"(?i)^(is\s+)?allerg(ic|y)\s+to\s+", "", item.strip(" ."))
                if not item:
                    continue
                m = re.match(r"(?P<sub>[^()\-:]+?)\s*(?:\((?P<rx>[^)]+)\)|[-:]\s*(?P<rx2>.+)|\s+(?:causes|causing|gives)\s+(?P<rx3>.+))?$", item)
                if not m:
                    continue
                sub = m.group("sub").strip()
                rx = m.group("rx") or m.group("rx2") or m.group("rx3")
                if sub and len(sub) < 60 and not NKDA_PATTERNS.search(sub):
                    allergies.append(Allergy(substance=sub.lower(), reaction=rx.strip().lower() if rx else None))
        for m in ALLERGIC_TO_RE.finditer(note):
            sub = m.group("sub").strip().lower()
            rx = m.group("rx1") or m.group("rx2")
            if not any(a.substance == sub for a in allergies):
                allergies.append(Allergy(substance=sub, reaction=rx.strip().lower() if rx else None))
        if allergies:
            nkda = False if not NKDA_PATTERNS.search(note) else nkda
        return allergies, nkda and not allergies

    # ------------------------------------------------------------- vitals
    def _vitals(self, note: str) -> list[Vital]:
        vitals: list[Vital] = []
        seen: set[str] = set()
        for kind, pat in VITAL_RES:
            for m in pat.finditer(note):
                if kind == "bp":
                    if "systolic_bp" in seen:
                        continue
                    vitals += [Vital(type="systolic_bp", value=float(m.group(1)), unit="mmHg"),
                               Vital(type="diastolic_bp", value=float(m.group(2)), unit="mmHg")]
                    seen |= {"systolic_bp", "diastolic_bp"}
                    continue
                if kind in seen:
                    continue
                # single-letter labels (T, P, R) only count in a vitals-looking context
                label = m.group(0).split()[0].rstrip(":=").strip()
                if len(label) == 1 and not re.search(r"(?i)vital|bp|\d+/\d+", note[max(0, m.start() - 60):m.end() + 60]):
                    continue
                value = float(m.group(1))
                lo, hi = _VITAL_RANGES.get(kind, (0, 1000))
                if not lo <= value <= hi:
                    continue
                unit = m.group(2) if m.lastindex and m.lastindex >= 2 else None
                if kind == "temperature" and unit:
                    unit = "degF" if unit.upper() == "F" else "Cel"
                if kind == "oxygen_saturation":
                    unit = "%"
                vitals.append(Vital(type=kind, value=value, unit=unit))
                seen.add(kind)
        return vitals

    def extract(self, note: str) -> ExtractionOutput:
        allergies, nkda = self._allergies(note)
        result = ExtractionResult(
            medications=self._medications(note),
            conditions=self._conditions(note),
            allergies=allergies,
            vitals=self._vitals(note),
            no_known_allergies=nkda,
        )
        return ExtractionOutput(result=result, usage=LLMUsage(model="rules", attempts=1), raw_outputs=[])


_COND_LOOKUP_RE = re.compile(
    r"(?i)^(" + "|".join(re.escape(f) for forms in CONDITIONS.values() for f in forms) + r")$"
)
