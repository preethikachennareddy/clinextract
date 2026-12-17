"""FastAPI service: asynchronous extraction jobs.

POST /jobs        enqueue a note -> {job_id}; honours the Idempotency-Key header
GET  /jobs/{id}   job status + validated FHIR R4 bundle when done
GET  /health      liveness / dependency check (no auth)
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable

import redis
from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src import __version__
from src.api.models import Health, JobCreate, JobCreated, JobView
from src.api.rate_limit import get_redis, rate_limited
from src.api.security import require_api_key
from src.config import Settings, get_settings
from src.db.models import Job, JobStatus
from src.db.session import get_db

log = logging.getLogger(__name__)

app = FastAPI(title="ClinExtract", version=__version__,
              description="Clinical note -> medications, conditions, allergies, vitals -> FHIR R4")

Dispatcher = Callable[[str], None]


def get_dispatcher() -> Dispatcher:
    from src.worker.tasks import process_job

    return lambda job_id: process_job.delay(job_id)


def _request_hash(body: JobCreate, extractor: str) -> str:
    payload = json.dumps({"note": body.note, "extractor": extractor, "patient_ref": body.patient_ref}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _find_idempotent(db: Session, key_id: str, idem: str) -> Job | None:
    return db.execute(select(Job).where(Job.api_key_id == key_id, Job.idempotency_key == idem)).scalar_one_or_none()


def _replay(existing: Job, req_hash: str, response: Response) -> JobCreated:
    if existing.request_hash != req_hash:
        raise HTTPException(status.HTTP_409_CONFLICT, "Idempotency-Key was already used with a different request body")
    response.status_code = status.HTTP_200_OK
    response.headers["Idempotent-Replayed"] = "true"
    return JobCreated(job_id=existing.id, status=existing.status, idempotent_replay=True)


@app.post("/jobs", response_model=JobCreated, status_code=status.HTTP_202_ACCEPTED)
def create_job(
    body: JobCreate,
    response: Response,
    key_id: str = Depends(rate_limited),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=255),
    db: Session = Depends(get_db),
    dispatch: Dispatcher = Depends(get_dispatcher),
    settings: Settings = Depends(get_settings),
) -> JobCreated:
    if len(body.note) > settings.max_note_chars:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"note exceeds {settings.max_note_chars} chars")
    extractor = body.extractor or settings.default_extractor
    req_hash = _request_hash(body, extractor)

    if idempotency_key:
        existing = _find_idempotent(db, key_id, idempotency_key)
        if existing:
            return _replay(existing, req_hash, response)

    job = Job(api_key_id=key_id, idempotency_key=idempotency_key, request_hash=req_hash, extractor=extractor,
              patient_ref=body.patient_ref, note_text=body.note, status=JobStatus.QUEUED)
    db.add(job)
    try:
        db.commit()
    except IntegrityError:  # concurrent request with the same Idempotency-Key won the race
        db.rollback()
        existing = _find_idempotent(db, key_id, idempotency_key or "")
        if existing is None:
            raise
        return _replay(existing, req_hash, response)

    try:
        dispatch(job.id)
    except Exception as exc:  # noqa: BLE001 - broker down etc.
        log.exception("failed to enqueue job %s", job.id)
        job.status, job.error = JobStatus.FAILED, f"enqueue failed: {exc}"
        db.commit()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "job queue unavailable") from exc
    db.refresh(job)
    response.headers["Location"] = f"/jobs/{job.id}"
    return JobCreated(job_id=job.id, status=job.status)


@app.get("/jobs/{job_id}", response_model=JobView)
def get_job(job_id: str, key_id: str = Depends(require_api_key), db: Session = Depends(get_db)) -> JobView:
    job = db.get(Job, job_id)
    if job is None or job.api_key_id != key_id:  # never reveal other tenants' jobs
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    res = job.result or {}
    return JobView(job_id=job.id, status=job.status, extractor=job.extractor, created_at=job.created_at,
                   updated_at=job.updated_at, error=job.error, latency_ms=job.latency_ms,
                   fhir=res.get("fhir_bundle"), extraction=res.get("extraction"), grounding=res.get("grounding"),
                   usage=res.get("usage"))


@app.get("/health", response_model=Health)
def health(response: Response, db: Session = Depends(get_db), r: redis.Redis = Depends(get_redis)) -> Health:
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    try:
        redis_ok = bool(r.ping())
    except Exception:  # noqa: BLE001
        redis_ok = False
    if not (db_ok and redis_ok):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Health(status="ok" if db_ok and redis_ok else "degraded", database=db_ok, redis=redis_ok,
                  version=__version__)
