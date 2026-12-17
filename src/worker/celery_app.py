"""Celery application (Redis broker + result backend)."""

from __future__ import annotations

from celery import Celery

from src.config import get_settings

settings = get_settings()

celery_app = Celery("clinextract", broker=settings.celery_broker_url, backend=settings.celery_result_backend,
                    include=["src.worker.tasks"])
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,  # re-deliver if a worker dies mid-task
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_time_limit=300,
    task_soft_time_limit=240,
    task_always_eager=settings.celery_task_always_eager,
    broker_connection_retry_on_startup=True,
)
