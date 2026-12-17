"""FastAPI endpoints end-to-end with SQLite, fakeredis and an inline (mocked) worker."""

from src.extraction.base import ExtractionOutput
from src.schemas import ExtractionResult, Medication

H = {"X-API-Key": "test-key"}
NOTE = "Was on lisinopril 10 mg PO daily, switched to losartan 50 mg PO QD. Allergies: NKDA. BP 148/92, HR 88."


def test_health(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_auth_required(api_client):
    assert api_client.post("/jobs", json={"note": NOTE}).status_code == 401
    assert api_client.post("/jobs", json={"note": NOTE}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert api_client.get("/jobs/abc").status_code == 401


def test_create_and_fetch_job_returns_valid_fhir(api_client):
    r = api_client.post("/jobs", json={"note": NOTE}, headers=H)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert r.headers["Location"] == f"/jobs/{job_id}"
    body = api_client.get(f"/jobs/{job_id}", headers=H).json()
    assert body["status"] == "succeeded", body
    types = [e["resource"]["resourceType"] for e in body["fhir"]["entry"]]
    assert types.count("Observation") == 3  # systolic, diastolic, heart rate
    assert types.count("MedicationStatement") == 2
    statuses = {e["resource"]["medicationCodeableConcept"]["text"]: e["resource"]["status"]
                for e in body["fhir"]["entry"] if e["resource"]["resourceType"] == "MedicationStatement"}
    assert statuses == {"lisinopril": "stopped", "losartan": "active"}
    assert body["grounding"]["hallucination_count"] == 0


def test_idempotency_key_returns_same_job(api_client):
    h = {**H, "Idempotency-Key": "abc-123"}
    first = api_client.post("/jobs", json={"note": NOTE}, headers=h)
    second = api_client.post("/jobs", json={"note": NOTE}, headers=h)
    assert first.status_code == 202 and second.status_code == 200
    assert first.json()["job_id"] == second.json()["job_id"]
    assert second.json()["idempotent_replay"] is True and second.headers["Idempotent-Replayed"] == "true"
    assert len(api_client.dispatched) == 1  # no second job was enqueued


def test_idempotency_key_with_different_body_conflicts(api_client):
    h = {**H, "Idempotency-Key": "k1"}
    api_client.post("/jobs", json={"note": NOTE}, headers=h)
    assert api_client.post("/jobs", json={"note": "different"}, headers=h).status_code == 409


def test_idempotency_keys_are_scoped_per_api_key(api_client):
    a = api_client.post("/jobs", json={"note": NOTE}, headers={**H, "Idempotency-Key": "same"}).json()["job_id"]
    b = api_client.post("/jobs", json={"note": NOTE},
                        headers={"X-API-Key": "other-key", "Idempotency-Key": "same"}).json()["job_id"]
    assert a != b


def test_jobs_are_not_visible_to_other_keys(api_client):
    job_id = api_client.post("/jobs", json={"note": NOTE}, headers=H).json()["job_id"]
    assert api_client.get(f"/jobs/{job_id}", headers={"X-API-Key": "other-key"}).status_code == 404


def test_rate_limit_per_key(api_client):
    codes = [api_client.post("/jobs", json={"note": NOTE}, headers=H).status_code for _ in range(6)]
    assert codes[:5] == [202] * 5 and codes[5] == 429
    # a different key has its own budget
    assert api_client.post("/jobs", json={"note": NOTE}, headers={"X-API-Key": "other-key"}).status_code == 202


def test_validation_errors(api_client):
    assert api_client.post("/jobs", json={"note": ""}, headers=H).status_code == 422
    assert api_client.post("/jobs", json={"note": NOTE, "extractor": "gpt"}, headers=H).status_code == 422
    assert api_client.get("/jobs/does-not-exist", headers=H).status_code == 404


def test_mocked_llm_extractor(api_client, monkeypatch):
    """Simulate Pipeline A with a mocked LLM so no network call is made."""

    class FakeLLM:
        name = "gemini"

        def extract(self, note):
            return ExtractionOutput(result=ExtractionResult(medications=[Medication(name="aspirin", dose=81, unit="mg")]))

    monkeypatch.setattr("src.pipeline.get_extractor", lambda name: FakeLLM())
    job_id = api_client.post("/jobs", json={"note": "aspirin 81 mg daily", "extractor": "gemini"},
                             headers=H).json()["job_id"]
    body = api_client.get(f"/jobs/{job_id}", headers=H).json()
    assert body["status"] == "succeeded" and body["extractor"] == "gemini"
    assert body["extraction"]["medications"][0]["name"] == "aspirin"


def test_llm_failure_marks_job_failed(api_client, monkeypatch):
    from src.extraction.base import ExtractionError

    class Broken:
        name = "gemini"

        def extract(self, note):
            raise ExtractionError("bad json twice")

    monkeypatch.setattr("src.pipeline.get_extractor", lambda name: Broken())
    job_id = api_client.post("/jobs", json={"note": NOTE, "extractor": "gemini"}, headers=H).json()["job_id"]
    body = api_client.get(f"/jobs/{job_id}", headers=H).json()
    assert body["status"] == "failed" and "bad json" in body["error"]


def test_queue_down_returns_503(api_client):
    from src.api.main import app, get_dispatcher

    def boom(job_id):
        raise ConnectionError("broker down")

    app.dependency_overrides[get_dispatcher] = lambda: boom
    assert api_client.post("/jobs", json={"note": NOTE}, headers=H).status_code == 503
