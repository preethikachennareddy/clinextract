"""Canonical vocabularies and normalisers for routes, frequencies, units and vital types.

The same normalisers are used by the extractors, the grounding checker and the evaluation
harness so that "PO" == "by mouth" == "oral" and "QD" == "daily" == "once a day".
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------- routes
ROUTE_SYNONYMS: dict[str, list[str]] = {
    "PO": ["po", "p.o.", "p.o", "oral", "orally", "by mouth"],
    "IV": ["iv", "i.v.", "intravenous", "intravenously"],
    "IM": ["im", "i.m.", "intramuscular", "intramuscularly"],
    "SC": ["sc", "subq", "sq", "s.c.", "subcut", "subcutaneous", "subcutaneously"],
    "SL": ["sl", "sublingual", "sublingually"],
    "TOP": ["top", "topical", "topically"],
    "INH": ["inh", "inhaled", "inhalation", "via inhaler", "nebulized", "neb"],
    "PR": ["pr", "per rectum", "rectal", "rectally"],
    "TD": ["td", "transdermal", "patch"],
    "OPH": ["ophthalmic", "ou", "os", "od eye"],
}

# SNOMED CT route codes used in the FHIR mapping.
ROUTE_SNOMED: dict[str, tuple[str, str]] = {
    "PO": ("26643006", "Oral route"),
    "IV": ("47625008", "Intravenous route"),
    "IM": ("78421000", "Intramuscular route"),
    "SC": ("34206005", "Subcutaneous route"),
    "SL": ("37839007", "Sublingual route"),
    "TOP": ("6064005", "Topical route"),
    "INH": ("447694001", "Respiratory tract route"),
    "PR": ("37161004", "Rectal route"),
    "TD": ("45890007", "Transdermal route"),
    "OPH": ("54485002", "Ophthalmic route"),
}

# ---------------------------------------------------------------- frequencies
# canonical -> (surface forms, FHIR Timing.repeat frequency, period, periodUnit)
FREQUENCY_TABLE: dict[str, tuple[list[str], int | None, float | None, str | None]] = {
    "QD": (["qd", "q.d.", "daily", "once daily", "once a day", "every day", "qday", "q day", "od", "1x daily"], 1, 1, "d"),
    "BID": (["bid", "b.i.d.", "twice daily", "twice a day", "two times a day", "2x daily", "q12h", "q 12 h", "every 12 hours"], 2, 1, "d"),
    "TID": (["tid", "t.i.d.", "three times daily", "three times a day", "3x daily", "q8h", "every 8 hours"], 3, 1, "d"),
    "QID": (["qid", "q.i.d.", "four times daily", "four times a day", "4x daily", "q6h", "every 6 hours"], 4, 1, "d"),
    "QHS": (["qhs", "q.h.s.", "at bedtime", "nightly", "every night", "hs", "at night"], 1, 1, "d"),
    "QAM": (["qam", "q.a.m.", "every morning", "in the morning"], 1, 1, "d"),
    "Q4H": (["q4h", "q 4 h", "every 4 hours"], 1, 4, "h"),
    "QOD": (["qod", "every other day"], 1, 2, "d"),
    "QW": (["qw", "weekly", "once weekly", "once a week", "every week"], 1, 1, "wk"),
    "PRN": (["prn", "p.r.n.", "as needed", "as necessary"], None, None, None),
}

# ---------------------------------------------------------------- units
UNIT_SYNONYMS: dict[str, list[str]] = {
    "mg": ["mg", "milligram", "milligrams", "mgs"],
    "mcg": ["mcg", "µg", "ug", "microgram", "micrograms"],
    "g": ["g", "gm", "gram", "grams"],
    "mL": ["ml", "cc", "milliliter", "milliliters"],
    "units": ["unit", "units", "u", "iu", "international units"],
    "mEq": ["meq"],
    "puffs": ["puff", "puffs"],
    "tablet": ["tab", "tabs", "tablet", "tablets"],
    "capsule": ["cap", "caps", "capsule", "capsules"],
    "drops": ["drop", "drops", "gtt", "gtts"],
    "%": ["%", "percent"],
    # vitals
    "mmHg": ["mmhg", "mm hg", "mm[hg]"],
    "/min": ["/min", "bpm", "beats per minute", "breaths per minute", "per minute", "min-1"],
    "degF": ["f", "°f", "degf", "fahrenheit", "[degf]"],
    "Cel": ["c", "°c", "cel", "celsius", "degc"],
    "kg": ["kg", "kgs", "kilogram", "kilograms"],
    "lb": ["lb", "lbs", "pound", "pounds", "[lb_av]"],
    "cm": ["cm", "centimeter", "centimeters"],
    "in": ["in", "inch", "inches", "[in_i]", '"'],
    "m": ["m", "meter", "meters"],
    "kg/m2": ["kg/m2", "kg/m^2", "kg/m²"],
}

UCUM: dict[str, str] = {
    "mmHg": "mm[Hg]", "/min": "/min", "degF": "[degF]", "Cel": "Cel", "kg": "kg", "lb": "[lb_av]",
    "cm": "cm", "in": "[in_i]", "m": "m", "%": "%", "kg/m2": "kg/m2",
    "mg": "mg", "mcg": "ug", "g": "g", "mL": "mL", "units": "[IU]", "mEq": "meq",
}

# ---------------------------------------------------------------- vitals
VITAL_TYPES = (
    "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "temperature",
    "oxygen_saturation", "weight", "height", "bmi",
)

VITAL_SYNONYMS: dict[str, list[str]] = {
    "systolic_bp": ["systolic", "systolic blood pressure", "sbp", "systolic_bp"],
    "diastolic_bp": ["diastolic", "diastolic blood pressure", "dbp", "diastolic_bp"],
    "heart_rate": ["heart rate", "hr", "pulse", "heart_rate", "p"],
    "respiratory_rate": ["respiratory rate", "rr", "resp", "respirations", "respiratory_rate"],
    "temperature": ["temperature", "temp", "t", "tmax"],
    "oxygen_saturation": ["oxygen saturation", "spo2", "o2 sat", "sat", "sao2", "pulse ox", "oxygen_saturation"],
    "weight": ["weight", "wt"],
    "height": ["height", "ht"],
    "bmi": ["bmi", "body mass index"],
}

# LOINC code, display, default canonical unit
VITAL_LOINC: dict[str, tuple[str, str, str]] = {
    "systolic_bp": ("8480-6", "Systolic blood pressure", "mmHg"),
    "diastolic_bp": ("8462-4", "Diastolic blood pressure", "mmHg"),
    "heart_rate": ("8867-4", "Heart rate", "/min"),
    "respiratory_rate": ("9279-1", "Respiratory rate", "/min"),
    "temperature": ("8310-5", "Body temperature", "Cel"),
    "oxygen_saturation": ("2708-6", "Oxygen saturation in Arterial blood", "%"),
    "weight": ("29463-7", "Body weight", "kg"),
    "height": ("8302-2", "Body height", "cm"),
    "bmi": ("39156-5", "Body mass index (BMI) [Ratio]", "kg/m2"),
}

NKDA_PATTERNS = re.compile(
    r"\b(nkda|nka|nkma|no\s+known\s+(drug\s+|medication\s+)?allerg(y|ies)|no\s+allergies|"
    r"allergies\s*:\s*(none|denies|no))\b",
    re.IGNORECASE,
)


def _build_lookup(table: dict[str, list[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for canonical, forms in table.items():
        out[canonical.lower()] = canonical
        for f in forms:
            out[f.lower()] = canonical
    return out


_ROUTE_LOOKUP = _build_lookup(ROUTE_SYNONYMS)
_FREQ_LOOKUP = _build_lookup({k: v[0] for k, v in FREQUENCY_TABLE.items()})
_UNIT_LOOKUP = _build_lookup(UNIT_SYNONYMS)
_VITAL_LOOKUP = _build_lookup(VITAL_SYNONYMS)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def normalize_route(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    v = _clean(str(value))
    return _ROUTE_LOOKUP.get(v) or _ROUTE_LOOKUP.get(v.replace(".", "")) or str(value).strip()


def normalize_frequency(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    v = _clean(str(value))
    if v in _FREQ_LOOKUP:
        return _FREQ_LOOKUP[v]
    nodots = v.replace(".", "")
    if nodots in _FREQ_LOOKUP:
        return _FREQ_LOOKUP[nodots]
    m = re.fullmatch(r"q\s*(\d+)\s*h(ours?|rs?)?", nodots) or re.fullmatch(r"every (\d+) hours?", nodots)
    if m:
        return f"Q{m.group(1)}H"
    # compound e.g. "daily prn" -> keep first recognised token
    for token in re.split(r"[\s,]+", nodots):
        if token in _FREQ_LOOKUP:
            return _FREQ_LOOKUP[token]
    return str(value).strip()


def normalize_unit(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    v = _clean(str(value))
    return _UNIT_LOOKUP.get(v) or _UNIT_LOOKUP.get(v.rstrip(".")) or str(value).strip()


def normalize_vital_type(value: str | None) -> str | None:
    if value is None:
        return None
    v = _clean(str(value)).replace("-", " ")
    if v in ("bp", "blood pressure", "blood_pressure"):
        return "blood_pressure"
    return _VITAL_LOOKUP.get(v) or _VITAL_LOOKUP.get(v.replace(" ", "_")) or v.replace(" ", "_")


def normalize_name(value: str | None) -> str:
    """Lower-case, strip punctuation/extra whitespace; used for matching names across systems."""
    if not value:
        return ""
    v = value.lower()
    v = re.sub(r"[^a-z0-9/\- ]+", " ", v)
    return re.sub(r"\s+", " ", v).strip()


def surface_forms_route(canonical: str) -> list[str]:
    return [canonical.lower(), *ROUTE_SYNONYMS.get(canonical, [])]


def surface_forms_frequency(canonical: str) -> list[str]:
    forms = [canonical.lower()]
    if canonical in FREQUENCY_TABLE:
        forms += FREQUENCY_TABLE[canonical][0]
    m = re.fullmatch(r"Q(\d+)H", canonical)
    if m:
        forms += [f"q{m.group(1)}h", f"every {m.group(1)} hours", f"q {m.group(1)} h"]
    return forms


def surface_forms_unit(canonical: str) -> list[str]:
    return [canonical.lower(), *UNIT_SYNONYMS.get(canonical, [])]
