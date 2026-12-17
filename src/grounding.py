"""Grounding verification: is every extracted value supported by the source note?

Each item's *primary* field (medication name, condition name, allergy substance, vital value) must be
found in the note — via fuzzy matching for text and exact numeric matching for numbers. An item whose
primary field is not found is flagged as a potential hallucination. Secondary fields (dose, route,
frequency, reaction, unit) are checked too and reported as field-level flags.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from src.extraction.rules import CONDITIONS
from src.normalize import (
    normalize_name,
    surface_forms_frequency,
    surface_forms_route,
    surface_forms_unit,
)
from src.schemas import ExtractionResult, GroundingFlag, GroundingReport

DEFAULT_THRESHOLD = 85.0

_CONDITION_FORMS = {canonical: [canonical, *forms] for canonical, forms in CONDITIONS.items()}
_ABBREV_EXPANSIONS = {"nkda": ["no known drug allergies"]}


def _prep(note: str) -> str:
    return re.sub(r"\s+", " ", note.lower())


def fuzzy_find(value: str, note_l: str, threshold: float = DEFAULT_THRESHOLD) -> tuple[bool, float, str | None]:
    """Return (found, score, evidence) for ``value`` inside the (lower-cased) note."""
    v = normalize_name(value)
    if not v:
        return False, 0.0, None
    if re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", note_l):
        return True, 100.0, v
    if len(v) <= 3:  # short strings: exact only, fuzzy matching is meaningless
        return False, 0.0, None
    al = fuzz.partial_ratio_alignment(v, note_l)
    if al is None:
        return False, 0.0, None
    evidence = note_l[al.dest_start:al.dest_end]
    return al.score >= threshold, float(al.score), evidence


def number_in_note(value: float, note_l: str) -> bool:
    candidates = {f"{value:g}"}
    if float(value).is_integer():
        candidates.add(str(int(value)))
    else:
        candidates.add(f"{value:.1f}")
        candidates.add(f"{value:.2f}".rstrip("0"))
        if value < 1:
            candidates.add(f"{value:g}".lstrip("0"))
    return any(re.search(r"(?<![\d.])" + re.escape(c) + r"(?:\.0+)?(?![\d])", note_l) for c in candidates)


def _any_form(forms: list[str], note_l: str) -> bool:
    return any(re.search(r"(?<![a-z])" + re.escape(f.lower()) + r"(?![a-z])", note_l) for f in forms if f)


def ground(result: ExtractionResult, note: str, threshold: float = DEFAULT_THRESHOLD) -> GroundingReport:
    note_l = _prep(note)
    flags: list[GroundingFlag] = []
    hallucinated_items = 0
    total_items = 0

    def add(entity, idx, field, value, ok, score, ev=None, primary=False):
        flags.append(GroundingFlag(entity=entity, index=idx, field=field, value=str(value), grounded=ok,
                                   score=round(score, 1), evidence=ev))
        return (not ok) if primary else False

    for i, m in enumerate(result.medications):
        total_items += 1
        ok, sc, ev = fuzzy_find(m.name, note_l, threshold)
        hallucinated_items += add("medication", i, "name", m.name, ok, sc, ev, primary=True)
        if m.dose is not None:
            ok = number_in_note(m.dose, note_l)
            add("medication", i, "dose", m.dose, ok, 100.0 if ok else 0.0)
        if m.route:
            ok = _any_form(surface_forms_route(m.route), note_l)
            add("medication", i, "route", m.route, ok, 100.0 if ok else 0.0)
        if m.frequency:
            ok = _any_form(surface_forms_frequency(m.frequency), note_l)
            add("medication", i, "frequency", m.frequency, ok, 100.0 if ok else 0.0)

    for i, c in enumerate(result.conditions):
        total_items += 1
        forms = _CONDITION_FORMS.get(c.name.lower(), [c.name])
        best = (False, 0.0, None)
        for f in forms:
            if len(f) <= 3:  # abbreviations: require exact upper/lower-case token
                if re.search(r"(?<![A-Za-z])" + re.escape(f) + r"(?![A-Za-z])", note, re.IGNORECASE):
                    best = (True, 100.0, f)
                    break
                continue
            res = fuzzy_find(f, note_l, threshold)
            if res[1] > best[1]:
                best = res
            if res[0]:
                break
        hallucinated_items += add("condition", i, "name", c.name, best[0], best[1], best[2], primary=True)

    for i, a in enumerate(result.allergies):
        total_items += 1
        ok, sc, ev = fuzzy_find(a.substance, note_l, threshold)
        hallucinated_items += add("allergy", i, "substance", a.substance, ok, sc, ev, primary=True)
        if a.reaction:
            ok, sc, ev = fuzzy_find(a.reaction, note_l, threshold)
            add("allergy", i, "reaction", a.reaction, ok, sc, ev)

    for i, v in enumerate(result.vitals):
        total_items += 1
        ok = number_in_note(v.value, note_l)
        hallucinated_items += add("vital", i, "value", v.value, ok, 100.0 if ok else 0.0, primary=True)
        if v.unit and _any_form(surface_forms_unit(v.unit), note_l) is False and v.unit not in {"mmHg", "/min", "%"}:
            # implicit units (mmHg for BP, /min for rates) are routinely omitted in notes -> not flagged
            add("vital", i, "unit", v.unit, False, 0.0)

    if result.no_known_allergies:
        total_items += 1
        from src.normalize import NKDA_PATTERNS

        ok = bool(NKDA_PATTERNS.search(note))
        hallucinated_items += add("allergy", -1, "no_known_allergies", "true", ok, 100.0 if ok else 0.0, primary=True)

    grounded_ratio = 1.0 if total_items == 0 else round((total_items - hallucinated_items) / total_items, 4)
    return GroundingReport(flags=flags, hallucination_count=hallucinated_items, grounded_ratio=grounded_ratio)
