"""ClinExtract — Streamlit demo.

    streamlit run app.py

Paste or pick a clinical note, run an extractor, inspect entities with grounding flags, and browse the
validated FHIR R4 bundle. Works offline with the rule-based extractor; Gemini needs GEMINI_API_KEY (or a
key typed in the sidebar); the fine-tuned model needs requirements-train.txt and a LoRA adapter.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.eval.metrics import aggregate, score_note
from src.extraction import ExtractionError
from src.extraction.rules import RuleBasedExtractor
from src.pipeline import run_pipeline

ROOT = Path(__file__).parent
FIXTURES = ROOT / "data" / "fixtures" / "synthetic_gold.jsonl"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="ClinExtract", layout="wide")


@st.cache_data
def load_samples() -> list[dict]:
    if not FIXTURES.exists():
        return []
    return [json.loads(line) for line in FIXTURES.read_text().splitlines() if line.strip()]


@st.cache_resource
def rules_extractor():
    return RuleBasedExtractor()


@st.cache_resource
def gemini_extractor(api_key: str, model: str):
    from src.extraction.gemini import GeminiExtractor

    return GeminiExtractor(api_key=api_key, model=model)


@st.cache_resource
def local_extractor():
    from src.extraction.local_model import LocalLoRAExtractor

    return LocalLoRAExtractor()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("ClinExtract")
st.sidebar.caption("Clinical note → medications, conditions, allergies, vitals → FHIR R4")
backend = st.sidebar.radio(
    "Extractor",
    ["rules", "gemini", "local"],
    format_func={"rules": "Rule-based (offline)", "gemini": "Pipeline A — Gemini API",
                 "local": "Pipeline B — fine-tuned LoRA"}.get,
)
api_key = model_name = None
if backend == "gemini":
    api_key = st.sidebar.text_input("Gemini API key", value=os.environ.get("GEMINI_API_KEY", ""), type="password")
    model_name = st.sidebar.text_input("Model", value=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
st.sidebar.markdown("---")
st.sidebar.caption("Demo data is synthetic. Do not paste real patient information.")

# ------------------------------------------------------------------ input
samples = load_samples()
st.title("Clinical note extraction")
choice = st.selectbox("Sample note", ["(paste your own)"] + [f"{s['id']} — {s['specialty']}" for s in samples])
sample = None if choice == "(paste your own)" else samples[[f"{s['id']} — {s['specialty']}" for s in samples].index(choice)]
note = st.text_area("Clinical note", value=sample["text"] if sample else "", height=220,
                    placeholder="e.g. Was on lisinopril 10 mg PO daily, switched to losartan 50 mg. NKDA. BP 148/92.")

tab_run, tab_bench = st.tabs(["Extraction", "Benchmarks"])

with tab_run:
    if st.button("Run extraction", type="primary", disabled=not note.strip()):
        try:
            if backend == "rules":
                ex = rules_extractor()
            elif backend == "gemini":
                if not api_key:
                    st.error("Enter a Gemini API key in the sidebar (or set GEMINI_API_KEY).")
                    st.stop()
                ex = gemini_extractor(api_key, model_name)
            else:
                ex = local_extractor()
            with st.spinner("Extracting…"):
                st.session_state["result"] = run_pipeline(note, ex)
                st.session_state["sample"] = sample
        except ExtractionError as exc:
            st.error(f"Extraction failed after the automatic retry: {exc}")
            with st.expander("Raw model outputs"):
                for raw in exc.raw_outputs:
                    st.code(raw)
        except RuntimeError as exc:
            st.error(str(exc))

    res = st.session_state.get("result")
    if res:
        flags = res.grounding.flags
        c1, c2, c3, c4, c5 = st.columns(5)
        counts = res.extraction.counts()
        c1.metric("Medications", counts["medications"])
        c2.metric("Conditions", counts["conditions"])
        c3.metric("Allergies", "NKDA" if res.extraction.no_known_allergies else counts["allergies"])
        c4.metric("Vitals", counts["vitals"])
        c5.metric("Ungrounded items", res.grounding.hallucination_count,
                  help="Primary value not found in the note: potential hallucination")
        st.caption(f"extractor={res.extractor} · latency={res.latency_ms:.0f} ms · attempts={res.usage.attempts} · "
                   f"JSON repaired={res.usage.repaired_json} · est. cost=${res.usage.cost_usd:.5f} · "
                   f"FHIR valid={res.fhir_valid}")

        def table(entity: str, items: list) -> None:
            if not items:
                st.write("—")
                return
            rows = []
            for i, it in enumerate(items):
                row = it.model_dump()
                fl = [f for f in flags if f.entity == entity and f.index == i]
                row["grounded"] = "✅" if all(f.grounded for f in fl) else (
                    "❌" if any(not f.grounded and f.field in {"name", "substance", "value"} for f in fl) else "⚠️")
                row["ungrounded_fields"] = ", ".join(f.field for f in fl if not f.grounded)
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        e1, e2 = st.columns(2)
        with e1:
            st.subheader("Medications")
            table("medication", res.extraction.medications)
            st.subheader("Conditions")
            table("condition", res.extraction.conditions)
        with e2:
            st.subheader("Allergies")
            if res.extraction.no_known_allergies and not res.extraction.allergies:
                st.info("No known drug allergies (NKDA) — no allergen fabricated.")
            table("allergy", res.extraction.allergies)
            st.subheader("Vitals")
            table("vital", res.extraction.vitals)
        st.caption("✅ grounded · ⚠️ a secondary field (dose/route/frequency/reaction/unit) not found · "
                   "❌ primary value not found in the note")

        with st.expander("Grounding flags (all)"):
            st.dataframe(pd.DataFrame([f.model_dump() for f in flags]), use_container_width=True, hide_index=True)

        st.subheader("FHIR R4 bundle")
        if res.fhir_valid:
            st.success(f"Validated with fhir.resources — {len(res.fhir_bundle.get('entry', []))} resources")
        else:
            st.error("FHIR validation errors: " + "; ".join(res.fhir_errors))
        types = sorted({e["resource"]["resourceType"] for e in res.fhir_bundle.get("entry", [])})
        pick = st.multiselect("Resource types", types, default=types)
        st.json({**res.fhir_bundle, "entry": [e for e in res.fhir_bundle.get("entry", [])
                                              if e["resource"]["resourceType"] in pick]}, expanded=False)
        st.download_button("Download bundle.json", json.dumps(res.fhir_bundle, indent=2), "bundle.json",
                           "application/fhir+json")

        gold_sample = st.session_state.get("sample")
        if gold_sample and gold_sample["text"] == note:
            st.subheader("Against gold labels")
            agg = aggregate([score_note(res.extraction, gold_sample["gold"])])
            st.dataframe(pd.DataFrame(agg["entity"]).T, use_container_width=True)
            with st.expander("Field-level scores"):
                st.dataframe(pd.DataFrame(agg["fields"]).T, use_container_width=True)

with tab_bench:
    runs = sorted(REPORTS.glob("benchmark_*.json"))
    if not runs:
        st.info("No benchmark files yet. Run `python -m src.eval.run_eval --extractor rules`.")
    else:
        data = [json.loads(p.read_text()) for p in runs]
        summary = pd.DataFrame([{
            "extractor": d["extractor"], "notes": d["n_notes"], "micro F1": d["metrics"]["micro_entity"]["f1"],
            **{f"{k} F1": v["f1"] for k, v in d["metrics"]["entity"].items()},
            "ungrounded/note": d["hallucinations"]["per_note"], "p50 ms": d["latency_ms"]["p50"],
            "p95 ms": d["latency_ms"]["p95"], "$ / 1k notes": d["cost"]["usd_per_1k_notes"],
        } for d in data])
        st.dataframe(summary, use_container_width=True, hide_index=True)
        pick = st.selectbox("Details for", [d["extractor"] for d in data])
        d = next(x for x in data if x["extractor"] == pick)
        st.dataframe(pd.DataFrame(d["metrics"]["fields"]).T, use_container_width=True)
        st.caption("Benchmarks on the synthetic fixtures are a smoke test (the rule extractor was developed "
                   "against them). Report real numbers on the held-out MTSamples test split.")
