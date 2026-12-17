"""Load test for the ClinExtract API.

    locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 2m --csv reports/load

Locust reports requests/s (RPS) and latency percentiles (incl. p95) per endpoint; with --csv the stats
are written to reports/load_stats.csv. Set CLINEXTRACT_API_KEY to a key in API_KEYS, and raise
RATE_LIMIT_PER_MINUTE on the server for load tests (otherwise most POSTs correctly return 429).
"""

from __future__ import annotations

import json
import os
import random
import uuid
from pathlib import Path

from locust import HttpUser, between, events, task

API_KEY = os.environ.get("CLINEXTRACT_API_KEY", "dev-key-change-me")
FIXTURES = Path(__file__).parent / "data" / "fixtures" / "synthetic_gold.jsonl"
NOTES = [json.loads(line)["text"] for line in FIXTURES.read_text().splitlines() if line.strip()]


class ClinExtractUser(HttpUser):
    wait_time = between(0.1, 0.5)

    def on_start(self) -> None:
        self.client.headers.update({"X-API-Key": API_KEY})
        self.job_ids: list[str] = []

    @task(3)
    def submit_job(self) -> None:
        with self.client.post("/jobs", json={"note": random.choice(NOTES), "extractor": "rules"},
                              headers={"Idempotency-Key": str(uuid.uuid4())}, name="POST /jobs",
                              catch_response=True) as r:
            if r.status_code in (200, 202):
                self.job_ids.append(r.json()["job_id"])
                r.success()
            elif r.status_code == 429:
                r.failure("rate limited")

    @task(5)
    def poll_job(self) -> None:
        if self.job_ids:
            self.client.get(f"/jobs/{random.choice(self.job_ids[-50:])}", name="GET /jobs/{id}")

    @task(1)
    def replay_idempotent(self) -> None:
        key = "load-test-fixed-key"
        self.client.post("/jobs", json={"note": NOTES[0], "extractor": "rules"}, headers={"Idempotency-Key": key},
                         name="POST /jobs (idempotent replay)")

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="GET /health")


@events.quitting.add_listener
def _print_summary(environment, **_kw) -> None:
    total = environment.stats.total
    print(f"\nRPS={total.total_rps:.1f}  p50={total.get_response_time_percentile(0.5):.0f}ms  "
          f"p95={total.get_response_time_percentile(0.95):.0f}ms  failures={total.num_failures}")
