"""Create silver labels for the TRAIN split (never the test split) to fine-tune Pipeline B.

Labelers
  open    (default) an open-weights instruct model run locally with transformers
          (default Qwen/Qwen2.5-7B-Instruct, Apache-2.0); its outputs carry no API terms restriction
          on training — still check the licence of whichever model you pick.
  rules   the deterministic rule extractor (no GPU needed; lower quality, useful as a smoke test).
  gemini  the Gemini API. Its terms of service restrict using the service to develop competing models;
          read docs/gemini_terms_and_silver_labels.md and the *current* terms yourself. This labeler only
          runs with --i-reviewed-gemini-terms and records that acknowledgement in the output metadata.

Usage:
    python -m src.training.silver_label --labeler open --train data/processed/train.jsonl \
        --out data/silver/train_silver.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.extraction.base import ExtractionError, Extractor, Generation, generate_and_validate

GEMINI_TERMS_NOTICE = """\
Refusing to label with Gemini: training a model on Gemini API outputs may be restricted by the Gemini API
terms (they restrict using the Services to develop models that compete with Google's). Review the current
terms (https://ai.google.dev/gemini-api/terms) and docs/gemini_terms_and_silver_labels.md. If your use is
permitted, re-run with --i-reviewed-gemini-terms; otherwise use --labeler open (default) or --labeler rules."""


class OpenModelLabeler(Extractor):
    """Silver labeling with an open-weights instruct model via transformers (fallback to Gemini)."""

    name = "open"

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", max_new_tokens: int = 1024):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None).eval()
        self.max_new_tokens = max_new_tokens

    def _generate(self, prompt: str) -> Generation:
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        new = out[0, inputs["input_ids"].shape[1]:]
        return Generation(text=self.tok.decode(new, skip_special_tokens=True))

    def extract(self, note: str):
        return generate_and_validate(note, self._generate, model=self.model_name)


def _test_hashes(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    return set(json.loads(manifest.read_text()).get("test_sha256", []))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeler", choices=["open", "rules", "gemini"], default="open")
    ap.add_argument("--open-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.json"))
    ap.add_argument("--out", type=Path, default=Path("data/silver/train_silver.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--i-reviewed-gemini-terms", action="store_true",
                    help="confirm you reviewed the current Gemini API terms and your use is permitted")
    args = ap.parse_args()

    if args.labeler == "gemini" and not args.i_reviewed_gemini_terms:
        print(GEMINI_TERMS_NOTICE, file=sys.stderr)
        sys.exit(2)

    if args.labeler == "open":
        labeler: Extractor = OpenModelLabeler(args.open_model)
    elif args.labeler == "rules":
        from src.extraction.rules import RuleBasedExtractor

        labeler = RuleBasedExtractor()
    else:
        from src.extraction.gemini import GeminiExtractor

        labeler = GeminiExtractor()

    test_h = _test_hashes(args.manifest)
    rows = [json.loads(line) for line in args.train.open() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    leaked = [r["id"] for r in rows if r.get("text_sha256") in test_h]
    if leaked:
        raise SystemExit(f"refusing: {len(leaked)} train rows are in the held-out test split: {leaked[:5]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"labeler": args.labeler, "model": getattr(labeler, "model_name", None) or getattr(labeler, "model", None),
            "created": datetime.now(UTC).isoformat(),
            "gemini_terms_acknowledged": bool(args.i_reviewed_gemini_terms) if args.labeler == "gemini" else None}
    ok = failed = 0
    with args.out.open("w") as f:
        for r in rows:
            try:
                silver = labeler.extract(r["text"]).result.model_dump()
                ok += 1
            except ExtractionError:
                failed += 1
                continue
            f.write(json.dumps({"id": r["id"], "text": r["text"], "silver": silver, "meta": meta}) + "\n")
    print(f"silver labels: ok={ok} failed={failed} -> {args.out}")


if __name__ == "__main__":
    main()
