"""Compare Pipeline A (Gemini) vs Pipeline B (fine-tuned small model) — or any set of extractors.

Either evaluate live:
    python -m src.eval.compare --extractors gemini local --gold data/processed/test_gold.jsonl
or compare saved runs:
    python -m src.eval.compare --runs reports/benchmark_gemini.json reports/benchmark_local.json

Writes reports/comparison.md (metrics side-by-side + error categories per system).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.eval.error_analysis import analyse
from src.eval.run_eval import evaluate, load_jsonl


def comparison_markdown(runs: list[dict[str, Any]]) -> str:
    names = [r["extractor"] for r in runs]
    head = "| Metric | " + " | ".join(names) + " |"
    sep = "|---|" + "---|" * len(names)
    rows = []

    def row(label: str, getter) -> None:
        rows.append(f"| {label} | " + " | ".join(str(getter(r)) for r in runs) + " |")

    row("notes", lambda r: r["n_notes"])
    row("micro F1 (entities)", lambda r: r["metrics"]["micro_entity"]["f1"])
    for ent in ["medication", "condition", "allergy", "vital"]:
        row(f"{ent} F1", lambda r, e=ent: r["metrics"]["entity"].get(e, {}).get("f1", "-"))
    for fld in ["medication.dose", "medication.route", "medication.frequency", "medication.status",
                "condition.active_or_history", "allergy.reaction", "vital.value", "vital.unit"]:
        row(f"{fld} F1", lambda r, f=fld: r["metrics"]["fields"].get(f, {}).get("f1", "-"))
    row("NKDA F1", lambda r: r["metrics"]["no_known_allergies"]["f1"])
    row("ungrounded items / note", lambda r: r["hallucinations"]["per_note"])
    row("extraction failures", lambda r: r["reliability"]["extraction_failures"])
    row("JSON repaired", lambda r: r["reliability"]["json_repaired"])
    row("retried", lambda r: r["reliability"]["retried"])
    row("invalid FHIR bundles", lambda r: r["reliability"]["fhir_invalid_bundles"])
    row("latency p50 (ms)", lambda r: r["latency_ms"]["p50"])
    row("latency p95 (ms)", lambda r: r["latency_ms"]["p95"])
    row("cost / 1k notes (USD)", lambda r: r["cost"]["usd_per_1k_notes"])

    parts = ["# Pipeline comparison", "", head, sep, *rows, "", "## Error categories", ""]
    analyses = [analyse(r) for r in runs]
    cats = sorted({c for a in analyses for c in a["by_category"]})
    parts += ["| Category | " + " | ".join(names) + " |", sep]
    parts += [f"| {c} | " + " | ".join(str(a["by_category"].get(c, 0)) for a in analyses) + " |" for c in cats]
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractors", nargs="*", default=None)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--gold", default="data/fixtures/synthetic_gold.jsonl")
    ap.add_argument("--out", default="reports/comparison.md")
    args = ap.parse_args()
    runs: list[dict[str, Any]] = []
    if args.runs:
        runs += [json.loads(Path(p).read_text()) for p in args.runs]
    if args.extractors:
        records = load_jsonl(args.gold)
        for name in args.extractors:
            run = evaluate(name, records)
            Path(f"reports/benchmark_{name}.json").write_text(json.dumps(run, indent=2))
            runs.append(run)
    if not runs:
        ap.error("give --extractors and/or --runs")
    md = comparison_markdown(runs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
