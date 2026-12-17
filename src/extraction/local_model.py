"""Pipeline B: a small fine-tuned causal LM (base model + LoRA adapter) served locally.

Requires the optional training dependencies (``pip install -r requirements-train.txt``) and an adapter
produced by ``python -m src.training.finetune_lora``.
"""

from __future__ import annotations

import time
from pathlib import Path

from src.config import get_settings
from src.extraction.base import ExtractionOutput, Extractor, Generation, generate_and_validate


class LocalLoRAExtractor(Extractor):
    name = "local"

    def __init__(self, base_model: str | None = None, adapter_path: str | None = None, max_new_tokens: int = 768):
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Pipeline B needs: pip install -r requirements-train.txt") from exc
        settings = get_settings()
        self.base_model = base_model or settings.local_base_model
        self.adapter_path = adapter_path or settings.local_adapter_path
        self.gpu_cost_per_hour = settings.local_gpu_cost_per_hour
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(self.base_model, torch_dtype=dtype,
                                                     device_map="auto" if torch.cuda.is_available() else None)
        if Path(self.adapter_path).exists():
            model = PeftModel.from_pretrained(model, self.adapter_path)
        self.model = model.eval()

    def _generate(self, prompt: str) -> Generation:
        tok = self.tokenizer
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=tok.eos_token_id)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return Generation(text=tok.decode(new_tokens, skip_special_tokens=True),
                          input_tokens=int(inputs["input_ids"].shape[1]), output_tokens=int(new_tokens.shape[0]))

    def extract(self, note: str) -> ExtractionOutput:
        t0 = time.perf_counter()
        out = generate_and_validate(note, self._generate, model=f"{self.base_model}+lora")
        # amortised GPU-time cost
        out.usage.cost_usd = (time.perf_counter() - t0) / 3600 * self.gpu_cost_per_hour
        return out
