"""HTTP API for the Job Broker.

Run:  python -m broker.api        (http://127.0.0.1:8000, interactive docs at /docs)
Env:  BROKER_DB=broker.db  PROVIDER_DB=provider.db  SIM_START=2025-03-03T00:00:00Z

The clock is simulated and only moves on POST /sim/advance. Times are ISO-8601 UTC.
One process and one lock: every call touching the broker is serialised.
"""

from __future__ import annotations

import os
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from retrieval.index import FailureIndex

from .clock import SimClock
from .costs import report_for
from .engine import Broker, Conflict, NotFound, ValidationError
from .models import BrokerConfig, Job
from .provider import FakeProvider
from .store import Store


def iso(t: Optional[float]) -> Optional[str]:
    return None if t is None else datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def parse_iso(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"not an ISO-8601 time: {s!r}") from None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


class SubmitJob(BaseModel):
    team: str = Field(min_length=1, max_length=64, examples=["vision"])
    gpus: Literal[1, 2, 4, 8]
    estimated_minutes: float = Field(gt=0, examples=[30])
    priority: Literal["low", "normal", "high"] = "normal"
    sim_runtime_minutes: Optional[float] = Field(
        None, gt=0, description="Simulation only: the job ends by itself after this long. "
                                "Otherwise report its end with POST /jobs/{id}/complete.")


class CompleteJob(BaseModel):
    outcome: Literal["succeeded", "failed"]


class Advance(BaseModel):
    minutes: float = Field(gt=0)


class SearchFailures(BaseModel):
    text: str = Field(min_length=1, description="A failed job's log or a free-text question.")
    k: int = Field(5, ge=1, le=20)


def job_view(j: Job) -> dict:
    d = asdict(j)
    for f in ("submitted_at", "started_at", "last_started_at", "ended_at"):
        d[f] = iso(d[f])
    d["wait_minutes"] = None if j.wait_s is None else round(j.wait_s / 60, 2)
    del d["sim_outcome"]
    return d


def create_app(broker: Broker, index: FailureIndex) -> FastAPI:
    app = FastAPI(title="Northwind Job Broker")
    lock = threading.Lock()

    def call(fn, *args):
        with lock:
            try:
                return fn(*args)
            except NotFound as e:
                raise HTTPException(404, str(e)) from None
            except Conflict as e:
                raise HTTPException(409, str(e)) from None
            except ValidationError as e:
                raise HTTPException(422, str(e)) from None

    @app.post("/jobs", status_code=201, summary="Submit a job (200 if the Idempotency-Key was seen before)")
    def submit(body: SubmitJob, response: Response, idempotency_key: Optional[str] = Header(None)):
        runtime = body.sim_runtime_minutes * 60 if body.sim_runtime_minutes else None
        job, created = call(broker.submit, body.team, body.gpus, body.estimated_minutes, body.priority,
                            idempotency_key, runtime)
        if not created:
            response.status_code = 200
        return job_view(job)

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return job_view(call(broker.get_job, job_id))

    @app.post("/jobs/{job_id}/cancel", summary="Cancel a queued or running job")
    def cancel(job_id: str):
        return job_view(call(broker.cancel, job_id))

    @app.post("/jobs/{job_id}/complete", summary="Report that a running job finished")
    def complete(job_id: str, body: CompleteJob):
        return job_view(call(broker.complete, job_id, body.outcome))

    @app.get("/queue", summary="Queued jobs in the order the scheduler considers them")
    def queue():
        return [job_view(j) for j in call(broker.queue)]

    @app.get("/nodes", summary="Live nodes with free GPUs and their jobs")
    def nodes():
        with lock:
            views = [broker.node_view(n) for n in broker.active_nodes()]
        for v in views:
            for f in ("launched_at", "ready_at", "ended_at", "idle_since", "accounted_until"):
                v[f] = iso(v[f])
        return views

    @app.get("/reports/cost", summary="GPU-hours and cost per team for a time window")
    def cost(start: Optional[str] = None, end: Optional[str] = None):
        s, e = parse_iso(start), parse_iso(end)
        if s is not None and e is not None and e < s:
            raise HTTPException(422, "end is before start")
        rep = call(report_for, broker, s, e)
        rep["window"] = {k: iso(v) for k, v in rep["window"].items()}
        return rep

    @app.post("/failures/search", summary="Similar past failures and their resolutions")
    def search(body: SearchFailures):
        return index.search(body.text, k=body.k)

    @app.post("/sim/advance", summary="Move simulated time forward; the scheduler runs on the way")
    def advance(body: Advance):
        call(broker.advance, body.minutes * 60)
        return {"now": iso(broker.clock.now())}

    @app.get("/sim/clock")
    def clock():
        return {"now": iso(broker.clock.now())}

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app


def build_from_env() -> FastAPI:
    clock = SimClock(parse_iso(os.environ.get("SIM_START", "2025-03-03T00:00:00Z")))
    provider = FakeProvider(clock, os.environ.get("PROVIDER_DB", "provider.db"))
    broker = Broker(BrokerConfig(), Store(os.environ.get("BROKER_DB", "broker.db")), provider, clock)
    return create_app(broker, FailureIndex.from_jsonl())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build_from_env(), host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
