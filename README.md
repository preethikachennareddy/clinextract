# ClinExtract

Turn free-text clinical notes into **validated FHIR R4 resources**. ClinExtract pulls out four domains:

| Domain | Fields | FHIR R4 resource |
|---|---|---|
| Medications | `name`, `dose`, `unit`, `route`, `frequency`, `status` (current/past) | `MedicationStatement` |
| Conditions | `name`, `active_or_history` | `Condition` |
| Allergies | `substance`, `reaction` (+ `no_known_allergies` flag) | `AllergyIntolerance` |
| Vitals | `type`, `value`, `unit` | `Observation` (vital-signs, LOINC) |

Every extraction is validated with **Pydantic v2**, checked against the source note for **grounding**
(fuzzy matching, so hallucinations get flagged and counted), mapped to FHIR, and validated again with
**`fhir.resources`**. The service is an async job API (FastAPI + Celery + Redis + PostgreSQL), and there is a
**Streamlit** demo.

> **Data policy:** only public data is used: MTSamples (which you download yourself) and the hand-written
> synthetic notes in `data/fixtures/`. No proprietary or employer data, prompts or code. Don't paste real
> patient information into the demo.

```
              ┌──────────── Pipeline A: Gemini (google-genai) ─────────────┐
 note ──────► │ prompt → JSON → repair → Pydantic validate (≤1 auto-retry) │──┐
              └────────────────────────────────────────────────────────────┘  │
              ┌──────────── Pipeline B: fine-tuned 1–3B LLM + LoRA ────────┐  ├─► grounding check ─► FHIR R4 builder ─► fhir.resources validation
 note ──────► │ same prompt / repair / validation / retry                  │──┤   (hallucination        (MedicationStatement, Condition,
              └────────────────────────────────────────────────────────────┘  │    flags + count)        AllergyIntolerance, Observation)
 note ──────► rule-based extractor (offline baseline, no key needed) ──────────┘

 POST /jobs ─► PostgreSQL (job row) ─► Redis/Celery ─► worker runs pipeline ─► result stored ─► GET /jobs/{id}
```

## Quick start (local, no API key)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-dev.txt
```

```bash
pytest
```

```bash
streamlit run app.py
```

The demo opens at http://localhost:8501. Pick a sample note, click **Run extraction**, and browse the
entities, grounding flags and FHIR bundle. With the **Rule-based (offline)** extractor everything runs
without an API key. For Pipeline A, choose **Gemini** and enter a key in the sidebar (or set
`GEMINI_API_KEY`).

## Full stack with Docker

```bash
cp .env.example .env
```

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| API (OpenAPI docs) | http://localhost:8000/docs |
| Streamlit demo | http://localhost:8501 |
| PostgreSQL / Redis | localhost:5432 / localhost:6379 |

The `api` container runs `alembic upgrade head` before it starts uvicorn. The `worker` container runs Celery.

### Using the API

```bash
curl -s -X POST http://localhost:8000/jobs \
  -H "X-API-Key: dev-key-change-me" \
  -H "Idempotency-Key: note-42" \
  -H "Content-Type: application/json" \
  -d '{"note": "Was on lisinopril 10 mg PO daily, switched to losartan 50 mg PO QD. NKDA. Denies chest pain. BP 148/92, HR 88.", "extractor": "rules"}'
```

That returns `202 {"job_id": "...", "status": "queued"}`. Then:

```bash
curl -s http://localhost:8000/jobs/<job_id> -H "X-API-Key: dev-key-change-me"
```

| Endpoint | Behaviour |
|---|---|
| `POST /jobs` | Validates the body, creates a job row, enqueues it on Celery, and returns `202` + `job_id` + a `Location` header. `extractor` is `rules`, `gemini` or `local` (default: `DEFAULT_EXTRACTOR`). |
| `GET /jobs/{id}` | `queued` / `running` / `succeeded` / `failed`, plus the FHIR R4 `Bundle`, the extraction, grounding flags and usage. Jobs are visible only to the API key that created them. |
| `GET /health` | Checks the DB and Redis. Returns `200` when both are up, otherwise `503` (no auth). |

* **Auth:** the `X-API-Key` header must be one of `API_KEYS` (comma-separated). Keys are compared in
  constant time, and only a SHA-256 key id is stored.
* **Rate limiting:** a fixed window per key per minute in Redis (`RATE_LIMIT_PER_MINUTE`). Responses carry
  `X-RateLimit-*` headers, and an exceeded limit returns `429` + `Retry-After`. If Redis is down the limiter
  fails open by default (`RATE_LIMIT_FAIL_OPEN=false` makes it fail closed).
* **Idempotency:** resending the same `Idempotency-Key` with the same body returns the **same job**
  (`200`, `Idempotent-Replayed: true`) and enqueues nothing new. Reusing the key with a different body
  returns `409`. Keys are scoped per API key and enforced by a unique DB constraint, so concurrent
  duplicates are safe too.

## Pipeline A: Gemini + grounding + FHIR

* `src/extraction/gemini.py` uses the `google-genai` SDK (`client.models.generate_content`) with
  `response_mime_type="application/json"` and temperature 0.
* `src/extraction/base.py` has the shared loop: parse, then **repair** (`src/extraction/json_repair.py`
  handles code fences, trailing commas, Python literals, single quotes, unquoted keys and truncated output),
  then Pydantic-validate. On a JSON or validation failure it makes **one** automatic retry, with the
  validator error fed back to the model. It never makes a third call.
* `src/grounding.py`: each item's primary value (drug name, condition, allergen, vital value) must appear
  in the note. Text uses RapidFuzz partial-ratio ≥ 85 (synonyms for conditions such as HTN ↔ hypertension).
  Numbers must match as exact tokens. Items that fail are flagged as potential hallucinations and counted.
  Secondary fields (dose, route, frequency, reaction) get field-level flags.
* `src/fhir_builder.py` builds and validates the resources (details below).

Hard cases covered by the schema and the tests:

| Case | Handling |
|---|---|
| `BP 148/92` | Pydantic splits it into `systolic_bp` + `diastolic_bp`, which become 2 Observations (LOINC 8480-6 / 8462-4, UCUM `mm[Hg]`) |
| `NKDA` | `no_known_allergies=true` with no allergens. Pydantic rejects "NKDA" as a substance. FHIR gets one AllergyIntolerance coded SNOMED 716186003 *No known allergy* |
| "denies chest pain", "denies diabetes" | Not extracted (labeling rule). The error analysis counts negation false positives |
| "was on lisinopril, switched to losartan" | lisinopril `past` (MedicationStatement `stopped`), losartan `current` (`active`) |
| `PO`, `BID`, `QD`, `QHS`, `PRN` … | Normalised to canonical codes. FHIR gets a SNOMED route and a `Timing.repeat` |

### Why `fhir.resources.R4B`

`fhir.resources` ≥ 7 uses **R5** as its default package (where `MedicationStatement.medicationCodeableConcept`
became `medication`). The R4-compatible models ship as `fhir.resources.R4B` (FHIR 4.3.0), and for these four
resources they are structurally identical to R4 4.0.1. ClinExtract imports from R4B only.

## Data and labeling

```bash
python -m src.data.prepare_mtsamples --input data/raw/mtsamples.csv
```

* Download `mtsamples.csv` yourself (for example the public Kaggle "Medical Transcriptions" dataset scraped
  from mtsamples.com) and put it in `data/raw/`, which is git-ignored.
* The script drops short notes, **de-duplicates on normalised text before splitting** (MTSamples repeats
  reports across specialties), and keeps notes that mention medications or vitals. It deterministically caps
  the subset at `--target 2150` and holds out `--test-size 120` notes (100–150 allowed). It asserts that no
  note is in both splits and writes `split_manifest.json` with every note's hash.
* `test_to_label.jsonl` comes pre-labelled by the rule extractor. Correct it by hand following
  **[docs/labeling_rules.md](docs/labeling_rules.md)** (negations, active vs past, abbreviations, compound
  vitals) and save it as `data/processed/test_gold.jsonl`.

## Evaluation, Pipeline B and comparison

```bash
python -m src.eval.run_eval --extractor gemini --gold data/processed/test_gold.jsonl
```

This reports P/R/F1 per entity and per field, NKDA F1, ungrounded items, retry/repair/failure counts,
**p50/p95 latency** and **cost per 1,000 notes**. Gemini cost comes from token usage × the
`GEMINI_*_PRICE_PER_MTOK` settings; set those from the current pricing page, because the defaults are
placeholders. The local model's cost is GPU-seconds × `LOCAL_GPU_COST_PER_HOUR`.

**Pipeline B** (fine-tuned 1–3B causal LLM with LoRA, using `transformers` + `peft` + `torch`):

```bash
pip install -r requirements-train.txt
```

```bash
python -m src.training.silver_label --labeler open --train data/processed/train.jsonl
```

```bash
python -m src.training.finetune_lora --silver data/silver/train_silver.jsonl --base-model Qwen/Qwen2.5-1.5B-Instruct
```

```bash
python -m src.eval.run_eval --extractor local --gold data/processed/test_gold.jsonl
```

The Gemini terms restrict using the service to build competing models. So `silver_label.py` defaults to an
**open-weights labeler** and refuses `--labeler gemini` unless you pass `--i-reviewed-gemini-terms`. See
[docs/gemini_terms_and_silver_labels.md](docs/gemini_terms_and_silver_labels.md).

**Compare and analyse errors:**

```bash
python -m src.eval.compare --runs reports/benchmark_gemini.json reports/benchmark_local.json
```

```bash
python -m src.eval.error_analysis reports/benchmark_local.json
```

Failures are grouped into: negation, abbreviation, med_status (past vs current), vitals_units, json_repair,
hallucination, missed, spurious and field_mismatch. See `reports/comparison.md` and
`reports/error_analysis_*.md`.

### Current results

| Extractor | Data | micro F1 | p50 latency | Notes |
|---|---|---|---|---|
| rules | 12 synthetic fixtures | 0.996 | ~1 ms | **Not a fair benchmark.** The rules were written against these fixtures, so this is a regression guard only. |
| gemini | MTSamples test split | — | — | Not run yet: needs `GEMINI_API_KEY` and the hand-labelled test set |
| local (LoRA) | MTSamples test split | — | — | Not run yet: needs a GPU, silver labels and training |

Publish real numbers only from `data/processed/test_gold.jsonl`.

## Load test

```bash
locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 2m --csv reports/load
```

Locust reports RPS and p50/p95 latency per endpoint, and prints a total `RPS / p95` line at the end. Raise
`RATE_LIMIT_PER_MINUTE` for load tests, otherwise you are measuring the 429 path. A 15-second run with 20
users against a single uvicorn worker on a small dev container gave about 61 RPS, p95 about 14 ms, 0 failures
(rules extractor). Expect very different numbers on your own hardware.

## Tests and CI

* **Unit tests:** Pydantic schemas, FHIR R4 mapping, grounding/hallucination checks, JSON repair, the
  rule extractor, metrics, the data split, error categories, and Gemini retry logic with a mocked
  `google-genai` client.
* **Integration tests:** FastAPI endpoints with SQLite, fakeredis and an in-process worker (auth, rate
  limiting, idempotency, tenant isolation, mocked LLM success and failure, queue outage), plus a headless
  Streamlit smoke test.
* **GitHub Actions** (`.github/workflows/ci.yml`) runs on every push, on Python 3.11 and 3.12: ruff, Alembic
  upgrade/downgrade/upgrade against PostgreSQL 16, pytest with coverage, an offline benchmark, and a Docker
  build.

## Configuration

All settings are environment variables (see `.env.example`): `GEMINI_API_KEY`, `GEMINI_MODEL`,
`GEMINI_INPUT_PRICE_PER_MTOK`, `GEMINI_OUTPUT_PRICE_PER_MTOK`, `DATABASE_URL`, `REDIS_URL`,
`CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`, `API_KEYS`, `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_FAIL_OPEN`,
`DEFAULT_EXTRACTOR`, `LOCAL_BASE_MODEL`, `LOCAL_ADAPTER_PATH`, `LOCAL_GPU_COST_PER_HOUR`.

Without Docker, start Postgres and Redis yourself, then run each of these:

```bash
alembic upgrade head
```

```bash
uvicorn src.api.main:app --port 8000
```

```bash
celery -A src.worker.celery_app.celery_app worker --loglevel=INFO
```

## Project layout

```
app.py                      Streamlit demo
locustfile.py               load test
src/schemas.py              Pydantic v2 models (normalisation, BP split, NKDA guard)
src/normalize.py            route/frequency/unit/vital vocabularies, SNOMED/LOINC/UCUM codes
src/extraction/             gemini.py (A), local_model.py (B), rules.py (baseline), json_repair.py, prompt.py
src/grounding.py            hallucination checks
src/fhir_builder.py         FHIR R4 mapping + validation
src/pipeline.py             note → extraction → grounding → FHIR
src/api/                    FastAPI app, auth, rate limiting, request models
src/worker/                 Celery app + tasks
src/db/                     SQLAlchemy models + session
alembic/                    migrations
src/data/                   MTSamples filtering/splitting, synthetic fixtures
src/eval/                   metrics, run_eval, compare, error_analysis
src/training/               silver labeling, LoRA fine-tuning
docs/                       labeling rules, Gemini terms note
tests/                      unit + integration tests
```

## Limitations

* The rule-based extractor is a baseline with a fixed lexicon. Expect much lower recall on real MTSamples
  notes than on the fixtures.
* Codes come from text only (`CodeableConcept.text`). There is no RxNorm, SNOMED or ICD-10 mapping for drug
  or condition names.
* This is not a medical device. Do not use it for clinical decisions.

## License

MIT
