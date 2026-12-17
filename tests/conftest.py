from __future__ import annotations

import json
from pathlib import Path

import fakeredis
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "synthetic_gold.jsonl"


@pytest.fixture(scope="session")
def gold_records() -> list[dict]:
    return [json.loads(line) for line in FIXTURES.read_text().splitlines() if line.strip()]


@pytest.fixture()
def fake_redis():
    return fakeredis.FakeRedis()


@pytest.fixture()
def api_client(tmp_path, fake_redis):
    """FastAPI TestClient wired to a temp SQLite DB, fakeredis and an in-process (mocked) worker."""
    from fastapi.testclient import TestClient

    from src.api.main import app, get_dispatcher
    from src.api.rate_limit import get_redis
    from src.config import Settings, get_settings
    from src.db import session as db_session
    from src.db.models import Base
    from src.worker.tasks import process_job_sync

    db_session.configure(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(db_session.get_engine())
    settings = Settings(api_keys="test-key,other-key", rate_limit_per_minute=5, default_extractor="rules",
                        database_url=f"sqlite:///{tmp_path / 'test.db'}")
    dispatched: list[str] = []

    def dispatcher(job_id: str) -> None:
        dispatched.append(job_id)
        process_job_sync(job_id)  # run the "worker" inline

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    client = TestClient(app)
    client.dispatched = dispatched  # type: ignore[attr-defined]
    yield client
    app.dependency_overrides.clear()
    db_session.configure("sqlite://")
