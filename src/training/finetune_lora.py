"""Fine-tune a 1-3B causal LM with LoRA on silver labels (Pipeline B).

    pip install -r requirements-train.txt
    python -m src.training.finetune_lora --silver data/silver/train_silver.jsonl \
        --base-model Qwen/Qwen2.5-1.5B-Instruct --out checkpoints/clinextract-lora

Each example is (extraction prompt -> compact JSON). Loss is computed on the JSON answer only (prompt
tokens are masked with -100). Hold-out notes never reach this script: silver_label.py refuses any note
whose hash is in the test split. A small validation slice of the *train* split is used for eval loss.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.extraction.prompt import build_prompt
from src.schemas import ExtractionResult


def load_examples(path: Path) -> list[dict]:
    out = []
    for line in path.open():
        if not line.strip():
            continue
        r = json.loads(line)
        target = ExtractionResult.model_validate(r["silver"]).model_dump_json(exclude_none=False)
        out.append({"prompt": build_prompt(r["text"]), "target": target})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--silver", type=Path, default=Path("data/silver/train_silver.jsonl"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/clinextract-lora"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode(ex: dict) -> dict:
        prompt = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False,
                                         add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(ex["target"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + t_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + t_ids)[: args.max_len]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    examples = load_examples(args.silver)
    random.shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_frac))
    train_ds = Dataset.from_list(examples[n_val:]).map(encode, remove_columns=["prompt", "target"])
    val_ds = Dataset.from_list(examples[:n_val]).map(encode, remove_columns=["prompt", "target"])

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(args.base_model,
                                                 torch_dtype=torch.bfloat16 if bf16 else torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out), num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, lr_scheduler_type="cosine", warmup_ratio=0.03,
            logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            bf16=bf16, report_to="none", seed=args.seed),
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved LoRA adapter -> {args.out}; evaluate with: python -m src.eval.run_eval --extractor local "
          f"--gold data/processed/test_gold.jsonl")


if __name__ == "__main__":
    main()
