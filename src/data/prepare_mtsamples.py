"""Filter MTSamples to notes that mention medications or vitals and make a leakage-free train/test split.

MTSamples is a public collection of transcribed sample medical reports (mtsamples.com), commonly
distributed as ``mtsamples.csv`` (columns: description, medical_specialty, sample_name, transcription,
keywords) — e.g. the Kaggle dataset "Medical Transcriptions". Download it yourself and pass ``--input``;
the file is not redistributed in this repo.

Steps
  1. drop empty / very short transcriptions;
  2. de-duplicate on normalised text (MTSamples repeats many reports under several specialties —
     de-duplicating *before* splitting is what keeps the held-out set strictly separate);
  3. keep notes that mention medications (dose patterns, medication sections, known drug names) or vitals;
  4. deterministically cap at ``--target`` notes (default 2,150);
  5. hold out ``--test-size`` notes (default 120, allowed 100-150) for evaluation; everything else is train.

Outputs (data/processed/):
  train.jsonl, test.jsonl            {id, specialty, sample_name, text, text_sha256}
  test_to_label.jsonl                test notes with an empty (or rule-prelabelled) "gold" for annotators
  split_manifest.json                counts, seed, and the sha256 of every note in each split

Usage:
    python -m src.data.prepare_mtsamples --input data/raw/mtsamples.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from src.extraction.rules import _DRUG_RE

MED_CUES = re.compile(
    r"(?i)\b(medications?|meds|current\s+medications|discharge\s+medications)\s*:|"
    r"\b\d+(?:\.\d+)?\s*(mg|mcg|units)\b|\b(p\.?o\.?|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?d\.?|prn)\b"
)
VITAL_CUES = re.compile(
    r"(?i)\bvital\s+signs?\b|\bvitals\b|\b(bp|blood\s+pressure)\s*:?\s*\d{2,3}\s*/\s*\d{2,3}|"
    r"\b(heart\s+rate|pulse|respiratory\s+rate|temperature|o2\s+sat|spo2|oxygen\s+saturation)\b\s*(of|is|was|:)?\s*\d"
)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def sha(text: str) -> str:
    return hashlib.sha256(normalise_text(text).encode()).hexdigest()


def mentions_meds_or_vitals(text: str) -> bool:
    return bool(MED_CUES.search(text) or VITAL_CUES.search(text) or _DRUG_RE.search(text))


def load_mtsamples(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    out = []
    for i, r in enumerate(rows):
        text = (r.get("transcription") or "").strip()
        out.append({"id": f"mts-{i:05d}", "specialty": (r.get("medical_specialty") or "").strip(),
                    "sample_name": (r.get("sample_name") or "").strip(), "text": text})
    return out


def filter_and_split(rows: list[dict], target: int, test_size: int, seed: int, min_chars: int = 200
                     ) -> tuple[list[dict], list[dict], dict]:
    if not 100 <= test_size <= 150:
        raise ValueError("test_size must be between 100 and 150")
    stats = {"raw": len(rows)}
    rows = [r for r in rows if len(r["text"]) >= min_chars]
    stats["after_min_length"] = len(rows)
    seen: set[str] = set()
    unique = []
    for r in rows:
        h = sha(r["text"])
        if h not in seen:
            seen.add(h)
            unique.append({**r, "text_sha256": h})
    stats["after_dedup"] = len(unique)
    kept = [r for r in unique if mentions_meds_or_vitals(r["text"])]
    stats["mention_meds_or_vitals"] = len(kept)
    # deterministic order independent of CSV order: sort by hash, then seeded shuffle
    kept.sort(key=lambda r: r["text_sha256"])
    rng = random.Random(seed)
    rng.shuffle(kept)
    kept = kept[:target]
    stats["subset"] = len(kept)
    test, train = kept[:test_size], kept[test_size:]
    train_h, test_h = {r["text_sha256"] for r in train}, {r["text_sha256"] for r in test}
    assert not train_h & test_h, "leakage: a note appears in both train and test"
    stats.update(train=len(train), test=len(test))
    manifest = {"seed": seed, "target": target, "test_size": test_size, "stats": stats,
                "train_sha256": sorted(train_h), "test_sha256": sorted(test_h)}
    return train, test, manifest


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="path to mtsamples.csv")
    ap.add_argument("--outdir", type=Path, default=Path("data/processed"))
    ap.add_argument("--target", type=int, default=2150)
    ap.add_argument("--test-size", type=int, default=120)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--prelabel", choices=["none", "rules"], default="rules",
                    help="pre-fill test gold with the rule extractor to speed up manual annotation")
    args = ap.parse_args()

    train, test, manifest = filter_and_split(load_mtsamples(args.input), args.target, args.test_size, args.seed)
    write_jsonl(args.outdir / "train.jsonl", train)
    write_jsonl(args.outdir / "test.jsonl", test)
    if args.prelabel == "rules":
        from src.extraction.rules import RuleBasedExtractor

        ex = RuleBasedExtractor()
        to_label = [{**r, "gold": ex.extract(r["text"]).result.model_dump(), "label_status": "prelabelled"} for r in test]
    else:
        to_label = [{**r, "gold": {"medications": [], "conditions": [], "allergies": [], "vitals": [],
                                   "no_known_allergies": False}, "label_status": "empty"} for r in test]
    write_jsonl(args.outdir / "test_to_label.jsonl", to_label)
    (args.outdir / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["stats"], indent=2))
    print(f"Annotate {args.outdir / 'test_to_label.jsonl'} following docs/labeling_rules.md, "
          f"then save it as {args.outdir / 'test_gold.jsonl'}")


if __name__ == "__main__":
    main()
