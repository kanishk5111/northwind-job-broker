"""HTTP API for the Job Broker.

Run:   python -m broker.api                      (http://127.0.0.1:8000, docs at /docs)
Env:   BROKER_DB=broker.db  PROVIDER_DB=provider.db  PROVIDER_SEED=1
       SIM_START=2025-03-03T00:00:00Z  IDLE_REAP_MINUTES=10  POLICY=fair

The clock is simulated and only moves when you call POST /sim/advance. All times
in requests and responses are ISO-8601 UTC.

One process, one lock: every call that touches the broker is serialised. That
is plenty for one team's job submissions, keeps the state machine simple, and
the SQLite store makes it restart-safe. Running several replicas would need a
real database and leader election for the scheduler loop (see DESIGN.md).
"""

from __future__ import annotations

import os
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Response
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
    idempotency_key: Optional[str] = Field(None, max_length=128,
                                           description="Same key (per team) twice returns the first job.")
    sim_runtime_minutes: Optional[float] = Field(
        None, gt=0, description="Simulation only: the job ends by itself after this long. "
                                "Omit it and report the end with POST /jobs/{id}/complete.")


class CompleteJob(BaseModel):
    outcome: Literal["succeeded", "failed"]
    log: Optional[str] = Field(None, description="If the job failed, its log; the response then "
                                                 "includes similar past failures.")


class Advance(BaseModel):
    minutes: float = Field(gt=0, le=60 * 24 * 30)


class SearchFailures(BaseModel):
    text: str = Field(min_length=1, max_length=200_000, description="A failed job's log or a question.")
    k: int = Field(5, ge=1, le=20)


def job_view(j: Job) -> dict:
    d = asdict(j)
    for f in ("submitted_at", "started_at", "last_started_at", "ended_at"):
        d[f] = iso(d[f])
    d["wait_minutes"] = None if j.wait_s is None else round(j.wait_s / 60, 2)
    d["reserved_on_booting_node"] = j.state == "queued" and j.node_id is not None
    d.pop("sim_outcome")
    return d


def create_app(broker: Broker, index: FailureIndex) -> FastAPI:
    app = FastAPI(title="Northwind Job Broker", version="1.0",
                  description="Places GPU jobs on cloud nodes, controls cost, reports cost per team, "
                              "and searches past failures. Simulated clock: see /sim.")
    lock = threading.Lock()

    def guarded(fn, *a, **kw):
        with lock:
            try:
                return fn(*a, **kw)
            except NotFound as e:
                raise HTTPException(404, str(e)) from None
            except Conflict as e:
                raise HTTPException(409, str(e)) from None
            except ValidationError as e:
                raise HTTPException(422, str(e)) from None

    @app.post("/jobs", status_code=201, tags=["jobs"],
              summary="Submit a job (201 created, 200 if the idempotency key was seen before)")
    def submit(body: SubmitJob, response: Response,
               idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
        key = idempotency_key or body.idempotency_key
        runtime = None if body.sim_runtime_minutes is None else body.sim_runtime_minutes * 60
        job, created = guarded(broker.submit, body.team, body.gpus, body.estimated_minutes, body.priority,
                               key, runtime)
        if not created:
            response.status_code = 200
        return job_view(job)

    @app.get("/jobs/{job_id}", tags=["jobs"])
    def get_job(job_id: str):
        return job_view(guarded(broker.get_job, job_id))

    @app.post("/jobs/{job_id}/cancel", tags=["jobs"], summary="Cancel a queued or running job")
    def cancel(job_id: str):
        return job_view(guarded(broker.cancel, job_id))

    @app.post("/jobs/{job_id}/complete", tags=["jobs"], summary="Report that a running job finished")
    def complete(job_id: str, body: CompleteJob):
        out = {"job": job_view(guarded(broker.complete, job_id, body.outcome))}
        if body.outcome == "failed" and body.log:
            out["similar_failures"] = index.search(body.log, k=5)
        return out

    @app.get("/jobs", tags=["jobs"], summary="List jobs, optionally by state and team")
    def list_jobs(state: Optional[str] = None, team: Optional[str] = None, limit: int = Query(100, le=1000)):
        with lock:
            js = [j for j in broker.jobs.values()
                  if (state is None or j.state == state) and (team is None or j.team == team)]
        return [job_view(j) for j in sorted(js, key=lambda j: j.submitted_at, reverse=True)[:limit]]

    @app.get("/queue", tags=["jobs"], summary="Queued jobs in the order the scheduler will consider them")
    def queue():
        with lock:
            return [job_view(j) for j in broker.queue()]

    @app.get("/nodes", tags=["nodes"], summary="Live nodes with free GPUs and jobs")
    def nodes():
        with lock:
            out = []
            for n in broker.active_nodes():
                v = broker.node_view(n)
                for f in ("launched_at", "ready_at", "ended_at", "idle_since", "accounted_until"):
                    v[f] = iso(v[f])
                out.append(v)
            return out

    @app.get("/reports/cost", tags=["reports"], summary="GPU-hours and cost per team for a window")
    def cost(start: Optional[str] = Query(None, description="ISO-8601; default: beginning"),
             end: Optional[str] = Query(None, description="ISO-8601; default: now")):
        s, e = parse_iso(start), parse_iso(end)
        if s is not None and e is not None and e < s:
            raise HTTPException(422, "end is before start")
        with lock:
            rep = report_for(broker, s, e)
        rep["window"] = {"start": iso(rep["window"]["start"]), "end": iso(rep["window"]["end"])}
        return rep

    @app.get("/stats", tags=["reports"], summary="Operational counters (launches, capacity errors, ...)")
    def stats():
        with lock:
            return asdict(broker.stats) | {"live_nodes": len(broker.active_nodes()),
                                           "queued": sum(j.state == "queued" for j in broker.jobs.values())}

    @app.post("/failures/search", tags=["failures"],
              summary="Most similar past failures and their resolutions, for a log or a question")
    def search(body: SearchFailures):
        return index.search(body.text, k=body.k)

    @app.get("/sim/clock", tags=["sim"])
    def clock():
        return {"now": iso(broker.clock.now())}

    @app.post("/sim/advance", tags=["sim"], summary="Move simulated time forward and run the scheduler")
    def advance(body: Advance):
        guarded(broker.advance, body.minutes * 60)
        return {"now": iso(broker.clock.now())}

    @app.get("/healthz", tags=["sim"])
    def health():
        return {"ok": True}

    return app


def build_from_env() -> FastAPI:
    start = parse_iso(os.environ.get("SIM_START", "2025-03-03T00:00:00Z"))
    clock = SimClock(start)
    provider = FakeProvider(clock, os.environ.get("PROVIDER_DB", "provider.db"),
                            seed=int(os.environ.get("PROVIDER_SEED", "1")))
    cfg = BrokerConfig(idle_reap_minutes=float(os.environ.get("IDLE_REAP_MINUTES", "10")),
                       policy=os.environ.get("POLICY", "fair"))
    broker = Broker(cfg, Store(os.environ.get("BROKER_DB", "broker.db")), provider, clock)
    return create_app(broker, FailureIndex.from_jsonl())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build_from_env(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
