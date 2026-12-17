"""Error analysis: categorise every disagreement in an evaluation run.

Categories
  negation        predicted a condition the note negates ("denies chest pain")
  abbreviation    route/frequency/unit mismatch, or an item missed whose mention is an abbreviation
  med_status      past vs current medication confused
  vitals_units    vital missed / wrong value / wrong unit (incl. BP not split)
  json_repair     raw output needed repair, needed the retry, or failed to parse at all
  hallucination   predicted item not grounded in the note
  missed          gold item not extracted (other)
  spurious        predicted item not in gold (other)
  field_mismatch  any other field disagreement

Usage:
    python -m src.eval.error_analysis reports/benchmark_gemini.json --out reports/error_analysis_gemini.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.eval.metrics import ENTITY_SPECS, _field_equal, align
from src.extraction.rules import CONDITIONS, NEGATION_CUES

ABBREV_FIELDS = {"route", "frequency", "unit"}
_ABBREV_RE = re.compile(r"\b[A-Z]{2,5}\b")


def _negated_in_note(name: str, text: str) -> bool:
    forms = [name, *CONDITIONS.get(name.lower(), [])]
    for f in forms:
        for m in re.finditer(r"(?i)(?<![a-z])" + re.escape(f) + r"(?![a-z])", text):
            if NEGATION_CUES.search(text[max(0, m.start() - 60):m.start()].split(".")[-1]):
                return True
    return False


def categorise(pred_record: dict) -> list[dict[str, Any]]:
    text, gold, pred = pred_record["text"], pred_record["gold"], pred_record["pred"]
    errors: list[dict[str, Any]] = []

    def err(cat: str, entity: str, detail: str) -> None:
        errors.append({"id": pred_record.get("id"), "category": cat, "entity": entity, "detail": detail})

    if pred_record.get("failed"):
        err("json_repair", "-", "output could not be parsed/validated after retry")
    elif pred_record.get("repaired_json") or pred_record.get("attempts", 1) > 1:
        err("json_repair", "-", f"repaired={pred_record.get('repaired_json')} attempts={pred_record.get('attempts')}")

    ungrounded = {(u["entity"], u["index"]) for u in pred_record.get("ungrounded", []) if u["field"] in
                  {"name", "substance", "value", "no_known_allergies"}}
    for entity, (attr, key, fields) in ENTITY_SPECS.items():
        pairs, up, ug = align(pred[attr], gold[attr], key)
        for p in up:
            idx = pred[attr].index(p)
            if (entity, idx) in ungrounded:
                err("hallucination", entity, f"ungrounded {p.get(key)}")
            elif entity == "condition" and _negated_in_note(p["name"], text):
                err("negation", entity, f"negated condition extracted: {p['name']}")
            elif entity == "vital":
                err("vitals_units", entity, f"spurious vital {p['type']}={p['value']}")
            else:
                err("spurious", entity, f"{p.get(key)}")
        for g in ug:
            if entity == "vital":
                err("vitals_units", entity, f"missed vital {g['type']}={g['value']} {g['unit']}")
            elif _ABBREV_RE.search(str(g.get(key, ""))) or (entity == "condition" and any(
                    f.isupper() or len(f) <= 4 for f in CONDITIONS.get(g["name"], []) if re.search(
                        r"(?<![A-Za-z])" + re.escape(f.upper()) + r"(?![A-Za-z])", text))):
                err("abbreviation", entity, f"missed abbreviated {g.get(key)}")
            else:
                err("missed", entity, f"{g.get(key)}")
        for p, g in pairs:
            for f in fields:
                if _field_equal(f, p.get(f), g.get(f)):
                    continue
                detail = f"{g.get(key)}.{f}: pred={p.get(f)!r} gold={g.get(f)!r}"
                if entity == "medication" and f == "status":
                    err("med_status", entity, detail)
                elif entity == "vital":
                    err("vitals_units", entity, detail)
                elif f in ABBREV_FIELDS:
                    err("abbreviation", entity, detail)
                else:
                    err("field_mismatch", entity, detail)
    if pred.get("no_known_allergies") != gold.get("no_known_allergies"):
        err("negation" if gold.get("no_known_allergies") is False else "missed", "allergy",
            f"no_known_allergies pred={pred.get('no_known_allergies')} gold={gold.get('no_known_allergies')}")
    return errors


def analyse(run: dict[str, Any]) -> dict[str, Any]:
    all_errors = [e for rec in run["predictions"] for e in categorise(rec)]
    by_cat = Counter(e["category"] for e in all_errors)
    examples: dict[str, list[dict]] = defaultdict(list)
    for e in all_errors:
        if len(examples[e["category"]]) < 5:
            examples[e["category"]].append(e)
    return {"extractor": run["extractor"], "n_notes": run["n_notes"], "total_errors": len(all_errors),
            "by_category": dict(by_cat.most_common()), "examples": examples}


def to_markdown(a: dict[str, Any]) -> str:
    lines = [f"# Error analysis — `{a['extractor']}` (n={a['n_notes']} notes)", "",
             f"Total categorised errors: **{a['total_errors']}**", "", "| Category | Count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in a["by_category"].items()]
    for cat, exs in a["examples"].items():
        lines += ["", f"## {cat}", ""]
        lines += [f"- `{e['id']}` ({e['entity']}): {e['detail']}" for e in exs]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="JSON written by src.eval.run_eval")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    analysis = analyse(json.loads(Path(args.run).read_text()))
    md = to_markdown(analysis)
    out = Path(args.out or Path(args.run).with_name(f"error_analysis_{analysis['extractor']}.md"))
    out.write_text(md)
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
