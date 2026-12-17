"""Evaluation harness.

Runs an extractor over a gold-labelled JSONL file and reports:
  * precision / recall / F1 per entity and per field,
  * hallucination (ungrounded item) counts,
  * FHIR validity rate, JSON repair / retry rates,
  * p50 / p95 latency and estimated cost per 1,000 notes.

Usage:
    python -m src.eval.run_eval --extractor rules --gold data/fixtures/synthetic_gold.jsonl \
        --out reports/benchmark_rules.json
    python -m src.eval.run_eval --extractor gemini --gold data/processed/test_gold.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.eval.metrics import aggregate, score_note
from src.extraction import ExtractionError, get_extractor
from src.fhir_builder import build_bundle, validate_bundle
from src.grounding import ground
from src.schemas import ExtractionResult


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def evaluate(extractor_name: str, records: list[dict], limit: int | None = None) -> dict[str, Any]:
    extractor = get_extractor(extractor_name)
    scores, latencies, costs, predictions = [], [], [], []
    failures = hallucinations = repaired = retried = fhir_invalid = 0
    for rec in records[:limit] if limit else records:
        gold = ExtractionResult.model_validate(rec["gold"])
        t0 = time.perf_counter()
        raw_outputs: list[str] = []
        try:
            out = extractor.extract(rec["text"])
            pred, usage, raw_outputs = out.result, out.usage, out.raw_outputs
        except ExtractionError as exc:
            failures += 1
            pred, usage, raw_outputs = ExtractionResult(), None, exc.raw_outputs
        latencies.append((time.perf_counter() - t0) * 1000)
        report = ground(pred, rec["text"])
        hallucinations += report.hallucination_count
        if usage:
            costs.append(usage.cost_usd)
            repaired += int(usage.repaired_json)
            retried += int(usage.attempts > 1)
        if validate_bundle(build_bundle(pred)):
            fhir_invalid += 1
        scores.append(score_note(pred, gold))
        predictions.append({
            "id": rec.get("id"), "text": rec["text"], "gold": gold.model_dump(), "pred": pred.model_dump(),
            "ungrounded": [f.model_dump() for f in report.ungrounded()],
            "repaired_json": bool(usage and usage.repaired_json), "attempts": usage.attempts if usage else 2,
            "failed": usage is None, "raw_outputs": raw_outputs[-2:],
        })
    n = len(scores)
    metrics = aggregate(scores)
    mean_cost = statistics.fmean(costs) if costs else 0.0
    return {
        "extractor": extractor_name,
        "n_notes": n,
        "metrics": metrics,
        "hallucinations": {"total_ungrounded_items": hallucinations, "per_note": round(hallucinations / max(n, 1), 3)},
        "reliability": {"extraction_failures": failures, "json_repaired": repaired, "retried": retried,
                        "fhir_invalid_bundles": fhir_invalid},
        "latency_ms": {"p50": round(percentile(latencies, 0.50), 2), "p95": round(percentile(latencies, 0.95), 2),
                       "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0},
        "cost": {"usd_per_note": round(mean_cost, 6), "usd_per_1k_notes": round(mean_cost * 1000, 4)},
        "predictions": predictions,
    }


def summary_table(result: dict[str, Any]) -> str:
    lines = [f"Extractor: {result['extractor']}  (n={result['n_notes']})", "",
             f"{'entity/field':32s} {'P':>6s} {'R':>6s} {'F1':>6s}"]
    for k, v in result["metrics"]["entity"].items():
        lines.append(f"{k:32s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f}")
    for k, v in result["metrics"]["fields"].items():
        lines.append(f"  {k:30s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f}")
    m = result["metrics"]["micro_entity"]
    lines += ["", f"{'micro (entities)':32s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f}",
              f"ungrounded items: {result['hallucinations']['total_ungrounded_items']}",
              f"latency p50/p95 ms: {result['latency_ms']['p50']} / {result['latency_ms']['p95']}",
              f"cost per 1k notes (USD): {result['cost']['usd_per_1k_notes']}",
              f"reliability: {result['reliability']}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractor", default="rules", choices=["rules", "gemini", "local"])
    ap.add_argument("--gold", default="data/fixtures/synthetic_gold.jsonl")
    ap.add_argument("--out", default=None, help="write full JSON result here")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    result = evaluate(args.extractor, load_jsonl(args.gold), args.limit)
    print(summary_table(result))
    out = Path(args.out or f"reports/benchmark_{args.extractor}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
