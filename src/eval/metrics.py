"""Precision / recall / F1 per entity and per field.

Matching:
  * items are aligned per entity on a key — normalised medication name, condition name, allergy substance,
    vital type — using fuzzy name matching (token-set ratio >= 90) for text keys;
  * entity-level scores count aligned items;
  * field-level scores compare every non-key field of aligned items after normalisation; a field value in an
    unaligned predicted (gold) item counts as a false positive (negative).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

from src.normalize import normalize_name
from src.schemas import ExtractionResult

ENTITY_SPECS: dict[str, tuple[str, str, list[str]]] = {
    # entity -> (list attribute, key field, compared fields)
    "medication": ("medications", "name", ["dose", "unit", "route", "frequency", "status"]),
    "condition": ("conditions", "name", ["active_or_history"]),
    "allergy": ("allergies", "substance", ["reaction"]),
    "vital": ("vitals", "type", ["value", "unit"]),
}


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, other: PRF) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def as_dict(self) -> dict[str, float]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "precision": round(self.precision, 4),
                "recall": round(self.recall, 4), "f1": round(self.f1, 4)}


def _key_match(a: str, b: str) -> bool:
    a, b = normalize_name(a), normalize_name(b)
    if a == b:
        return True
    return fuzz.token_set_ratio(a, b) >= 90 and min(len(a), len(b)) > 3


def _field_equal(name: str, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= max(0.051, 0.005 * abs(float(b)))
    if name in ("reaction",):
        return fuzz.token_set_ratio(normalize_name(str(a)), normalize_name(str(b))) >= 85
    return normalize_name(str(a)) == normalize_name(str(b))


def align(pred: list[dict], gold: list[dict], key: str) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    """Greedy one-to-one alignment on the key field. Returns (pairs, unmatched_pred, unmatched_gold)."""
    gold_left = list(gold)
    pairs, unmatched_pred = [], []
    for p in pred:
        idx = next((i for i, g in enumerate(gold_left) if _key_match(str(p.get(key, "")), str(g.get(key, "")))), None)
        if idx is None:
            unmatched_pred.append(p)
        else:
            pairs.append((p, gold_left.pop(idx)))
    return pairs, unmatched_pred, gold_left


@dataclass
class NoteScore:
    entity: dict[str, PRF] = field(default_factory=lambda: defaultdict(PRF))
    fields: dict[str, PRF] = field(default_factory=lambda: defaultdict(PRF))
    nkda: PRF = field(default_factory=PRF)


def score_note(pred: ExtractionResult | dict, gold: ExtractionResult | dict) -> NoteScore:
    p = pred.model_dump() if isinstance(pred, ExtractionResult) else ExtractionResult.model_validate(pred).model_dump()
    g = gold.model_dump() if isinstance(gold, ExtractionResult) else ExtractionResult.model_validate(gold).model_dump()
    s = NoteScore()
    for entity, (attr, key, fields) in ENTITY_SPECS.items():
        pairs, up, ug = align(p[attr], g[attr], key)
        s.entity[entity].add(PRF(tp=len(pairs), fp=len(up), fn=len(ug)))
        for f in fields:
            fk = f"{entity}.{f}"
            prf = PRF()
            for pi, gi in pairs:
                pv, gv = pi.get(f), gi.get(f)
                if pv is None and gv is None:
                    continue
                if _field_equal(f, pv, gv):
                    prf.tp += 1
                else:
                    if pv is not None:
                        prf.fp += 1
                    if gv is not None:
                        prf.fn += 1
            prf.fp += sum(1 for x in up if x.get(f) is not None)
            prf.fn += sum(1 for x in ug if x.get(f) is not None)
            s.fields[fk].add(prf)
    s.nkda = PRF(tp=int(p["no_known_allergies"] and g["no_known_allergies"]),
                 fp=int(p["no_known_allergies"] and not g["no_known_allergies"]),
                 fn=int(not p["no_known_allergies"] and g["no_known_allergies"]))
    return s


def aggregate(scores: list[NoteScore]) -> dict[str, Any]:
    entity: dict[str, PRF] = defaultdict(PRF)
    fields: dict[str, PRF] = defaultdict(PRF)
    nkda = PRF()
    for s in scores:
        for k, v in s.entity.items():
            entity[k].add(v)
        for k, v in s.fields.items():
            fields[k].add(v)
        nkda.add(s.nkda)
    micro = PRF()
    for v in entity.values():
        micro.add(v)
    return {
        "entity": {k: v.as_dict() for k, v in sorted(entity.items())},
        "fields": {k: v.as_dict() for k, v in sorted(fields.items())},
        "no_known_allergies": nkda.as_dict(),
        "micro_entity": micro.as_dict(),
    }
