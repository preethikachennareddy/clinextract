# Silver labels, Gemini terms, and the open-model fallback

Pipeline B is fine-tuned on **silver labels**: machine-generated labels for the MTSamples *train* split.
Where those labels come from matters legally, not just technically.

## The Gemini API restriction

The Gemini API Additional Terms of Service restrict using the Services to develop models that compete
with Google's models. Fine-tuning a general extraction model on Gemini outputs may fall under that
restriction. **This repository does not decide that question for you.** Before using Gemini outputs as
training data:

1. Read the current terms at <https://ai.google.dev/gemini-api/terms> (they change; the summary
   above may be out of date).
2. Check whether your account type (paid vs free tier, enterprise / Vertex AI agreements) changes the terms.
3. If in doubt, use the open-model fallback.

`src/training/silver_label.py` enforces this: `--labeler gemini` exits with an explanation unless you pass
`--i-reviewed-gemini-terms`, and the acknowledgement is written into every silver record's `meta`.

## Fallbacks (default)

| Labeler | Command | Notes |
|---|---|---|
| `open` (default) | `python -m src.training.silver_label --labeler open --open-model Qwen/Qwen2.5-7B-Instruct` | Open-weights instruct model run locally with `transformers`. Check the licence of the model you choose (Qwen2.5-7B-Instruct is Apache-2.0). |
| `rules` | `python -m src.training.silver_label --labeler rules` | No GPU; lower recall. Good for smoke-testing the training loop. |
| `gemini` | `... --labeler gemini --i-reviewed-gemini-terms` | Only after the review above. |

All labelers use the same prompt and the same Pydantic validation and single retry as Pipeline A, so
silver labels always satisfy the schema. Notes whose hash is in the held-out test split are refused.

## Data

Only public MTSamples notes and the synthetic fixtures in `data/fixtures/` are used. No proprietary or
employer data, prompts or code are part of this project.
