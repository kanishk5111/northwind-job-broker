import pytest
from fastapi.testclient import TestClient

from broker.api import create_app
from retrieval.index import FailureIndex
from tests.conftest import Env


@pytest.fixture(scope="module")
def index():
    return FailureIndex.from_jsonl()


@pytest.fixture
def client(index, tmp_path):
    e = Env(tmp_path)
    return TestClient(create_app(e.broker, index))


def test_submit_get_cancel_flow(client):
    r = client.post("/jobs", json={"team": "vision", "gpus": 1, "estimated_minutes": 30})
    assert r.status_code == 201
    job = r.json()
    assert job["state"] == "queued" and job["reserved_on_booting_node"]
    assert client.get(f"/jobs/{job['id']}").json()["id"] == job["id"]
    assert [j["id"] for j in client.get("/queue").json()] == [job["id"]]
    assert len(client.get("/nodes").json()) == 1
    client.post("/sim/advance", json={"minutes": 10})
    assert client.get(f"/jobs/{job['id']}").json()["state"] == "running"
    assert client.post(f"/jobs/{job['id']}/cancel").json()["state"] == "cancelled"
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409


def test_idempotency_via_header(client):
    body = {"team": "nlp", "gpus": 2, "estimated_minutes": 60}
    a = client.post("/jobs", json=body, headers={"Idempotency-Key": "x1"})
    b = client.post("/jobs", json=body, headers={"Idempotency-Key": "x1"})
    assert a.status_code == 201 and b.status_code == 200 and a.json()["id"] == b.json()["id"]
    c = client.post("/jobs", json={**body, "gpus": 4}, headers={"Idempotency-Key": "x1"})
    assert c.status_code == 409


@pytest.mark.parametrize("body", [
    {"team": "vision", "gpus": 3, "estimated_minutes": 30},
    {"team": "", "gpus": 1, "estimated_minutes": 30},
    {"team": "vision", "gpus": 1, "estimated_minutes": -5},
    {"team": "vision", "gpus": 1, "estimated_minutes": 30, "priority": "urgent"},
])
def test_validation(client, body):
    assert client.post("/jobs", json=body).status_code == 422


def test_unknown_job_is_404(client):
    assert client.get("/jobs/j-999999").status_code == 404


def test_complete_failed_job_returns_similar_failures(client):
    j = client.post("/jobs", json={"team": "vision", "gpus": 1, "estimated_minutes": 30}).json()
    client.post("/sim/advance", json={"minutes": 10})
    r = client.post(f"/jobs/{j['id']}/complete",
                    json={"outcome": "failed", "log": "write /scratch/out: no space left on device"})
    assert r.status_code == 200 and r.json()["job"]["state"] == "failed"
    top = r.json()["similar_failures"]["results"][0]
    assert top["resolution"].startswith("Scratch disk full")


def test_cost_report_window(client):
    client.post("/jobs", json={"team": "vision", "gpus": 1, "estimated_minutes": 30,
                               "sim_runtime_minutes": 30})
    client.post("/sim/advance", json={"minutes": 120})
    rep = client.get("/reports/cost").json()
    vision = [t for t in rep["teams"] if t["team"] == "vision"][0]
    assert vision["gpu_hours"] == pytest.approx(0.5) and rep["total_cost"] > 0
    assert client.get("/reports/cost", params={"start": "2025-03-04T00:00:00Z",
                                                "end": "2025-03-03T00:00:00Z"}).status_code == 422


def test_failure_search_endpoint(client):
    r = client.post("/failures/search", json={"text": "how do I reset my password"})
    assert r.json()["abstained"] is True
    r = client.post("/failures/search", json={"text": "container killed with exit code 137", "k": 3})
    assert len(r.json()["results"]) == 3
