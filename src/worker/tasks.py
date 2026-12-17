"""Celery tasks: run the extraction pipeline for a job and persist the FHIR result."""

from __future__ import annotations

import logging

from src.db.models import Job, JobStatus
from src.db.session import session_factory
from src.extraction import ExtractionError
from src.pipeline import run_pipeline
from src.worker.celery_app import celery_app

log = logging.getLogger(__name__)


def process_job_sync(job_id: str) -> str:
    """Process one job. Separated from the Celery wrapper so it can be called directly (tests, eager mode)."""
    Session = session_factory()
    with Session() as db:
        job = db.get(Job, job_id)
        if job is None:
            log.error("job %s not found", job_id)
            return "missing"
        if job.status == JobStatus.SUCCEEDED:  # idempotent re-delivery
            return job.status
        job.status = JobStatus.RUNNING
        job.attempts += 1
        db.commit()
        try:
            result = run_pipeline(job.note_text, job.extractor, patient_ref=job.patient_ref)
            job.result = result.model_dump(mode="json")
            job.latency_ms = result.latency_ms
            job.status = JobStatus.SUCCEEDED if result.fhir_valid else JobStatus.FAILED
            job.error = None if result.fhir_valid else "; ".join(result.fhir_errors)[:2000]
        except ExtractionError as exc:
            job.status, job.error = JobStatus.FAILED, str(exc)[:2000]
        except Exception as exc:  # noqa: BLE001 - persist any failure on the job
            log.exception("job %s crashed", job_id)
            job.status, job.error = JobStatus.FAILED, f"{type(exc).__name__}: {exc}"[:2000]
        db.commit()
        return job.status


@celery_app.task(name="clinextract.process_job", bind=True, max_retries=2, default_retry_delay=5)
def process_job(self, job_id: str) -> str:
    return process_job_sync(job_id)
