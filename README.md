# Northwind Job Broker

A small service that accepts GPU jobs from teams, places them on rented cloud nodes, starts and stops nodes to control cost, and reports cost per team. It also includes a search endpoint that, given a failed job's log or a question, returns similar past failures and how they were fixed.

Everything runs on a **simulated clock** against a **fake cloud provider**, so a week of traffic replays in seconds and every run is reproducible. Scenario and data are fictional (take-home exercise).

- **How to run it:** below.
- **Why it behaves the way it does:** [DESIGN.md](DESIGN.md).
- **Results:** [reports/replay_results.md](reports/replay_results.md) and [reports/retrieval_eval.md](reports/retrieval_eval.md) (both generated).

## Quick start

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

pytest                          # 55 tests, ~5 s
python -m broker.replay         # trace replay, 5 policies x 5 seeds + reaper sweep, ~2 min
python -m retrieval.evaluate    # P@3 / P@5, abstention, leave-one-out, probe set, <2 s
python -m broker.api            # HTTP API on http://127.0.0.1:8000 (OpenAPI docs at /docs)
```

The API stores state in `broker.db` and `provider.db` (git-ignored). Stop it and start it again, and it continues where it stopped. Delete both files for a clean start.

### Try the API
```bash
curl -X POST localhost:8000/jobs -H 'content-type: application/json' -H 'Idempotency-Key: exp-42' \
     -d '{"team":"vision","gpus":4,"estimated_minutes":60}'
curl -X POST localhost:8000/sim/advance -H 'content-type: application/json' -d '{"minutes":15}'
curl localhost:8000/nodes
curl -X POST localhost:8000/jobs/j-000001/complete -H 'content-type: application/json' \
     -d '{"outcome":"failed","log":"RuntimeError: CUDA error: out of memory"}'   # includes similar failures
curl 'localhost:8000/reports/cost?start=2025-03-03T00:00:00Z'
curl -X POST localhost:8000/failures/search -H 'content-type: application/json' \
     -d '{"text":"my training job died, GPU memory exhausted"}'
```

## API

| Method & path | Purpose |
|---|---|
| `POST /jobs` | Submit `{team, gpus∈{1,2,4,8}, estimated_minutes, priority∈{low,normal,high}}`. Returns 201 with the job. The same `Idempotency-Key` (header or body field, scoped per team) returns the original job with 200, or 409 if the body differs. `sim_runtime_minutes` (optional) makes the simulator end the job by itself. |
| `GET /jobs/{id}` · `GET /jobs?state=&team=` | Job state, node, wait time, attempts. |
| `POST /jobs/{id}/cancel` | Cancel a queued or running job (409 if already finished). |
| `POST /jobs/{id}/complete` | `{outcome: succeeded｜failed, log?}`. Reports a running job's end. A failed job with a log gets `similar_failures`. |
| `GET /queue` | Waiting jobs in the order the scheduler considers them. |
| `GET /nodes` | Live nodes: type, state, free GPUs, running and reserved jobs. |
| `GET /reports/cost?start=&end=` | Per team: GPU-hours, used cost, waste (idle + boot + minimum billing), total. Platform overhead on its own line. Adds up to the provider bill. |
| `GET /stats` | Launches, capacity errors, failed boots, reclaims, fairness drains, orphans. |
| `POST /failures/search` | `{text, k}`: a log or a question. Returns ranked past failures with resolution, evidence lines and status (`recorded`/`missing`/`conflicting`), or `abstained: true`. |
| `GET /sim/clock` · `POST /sim/advance {minutes}` | Read or move the simulated clock. The scheduler runs at every event in between. |

Errors: 404 unknown job, 409 state conflict or idempotency mismatch, 422 validation.

## Results at a glance

**Trace replay** (479 jobs after cleaning, mean of 5 provider seeds; full tables in `reports/replay_results.md`):

| policy | weekly cost | waste share | p50 wait | p90 wait | notes |
|---|---:|---:|---:|---:|---|
| **fair (default)** | 3162 | 28% | 6.5 min | 103 min | p90 set by one vision burst that is about 2x what the node cap allows |
| fifo (alternative) | 3140 | 28% | 6.5 min | 106 min | same cost; platform team's p90 jumps from 8 to 83 min (seed 1) |
| + interruptible for `low` | 3007 | 31% | 6.7 min | 101 min | −5%; only safe once jobs can resume from checkpoint |
| + 4x runtime guard | 2482 | 31% | 6.5 min | 103 min | **−21%**: five runaway jobs (up to 48h on a 1h estimate) dominate waste |
| no team isolation | 2970 | 24% | 5.9 min | 94 min | not allowed; shows the security rule costs about 6% |

For every team except vision (which owns the burst), 89-98% of jobs start within 10 minutes (seed 1).

**Failure search** (`reports/retrieval_eval.md`):

| set | P@3 | P@5 | abstention |
|---|---:|---:|---:|
| 24 labelled questions | 1.00 | 1.00 | 6/6 correct, 0 false |
| leave-one-out, each log as the query (n=54) | 1.00 | 1.00 | – |
| 18 own paraphrases (written before the last two index changes) | 1.00 | 1.00 | 5/5 |

**Read these numbers with care.** The data is synthetic with clean cause clusters, and I wrote the glossary after seeing the labelled questions. Expect lower scores on truly new wording, especially vocabulary the glossary doesn't cover. The leave-one-out set does not depend on question wording at all, which is the main reason to trust that the ranking itself works. The probe set first scored 1.0/1.0 *before* I removed the generic timeout concept and added credential redaction; those two changes were driven by leave-one-out misses, not by the probes.

## Data problems found and how they are handled

| File | Problem | Handling |
|---|---|---|
| trace | 15 timestamps with `+01:00` / `-07:00` offsets; file not in time order once normalised | Converted to UTC, sorted |
| trace | 13 exact duplicate rows (same second, team, shape, outcome) | Treated as double-submits and dropped (what idempotency keys prevent) |
| trace | `gpus=3` and `gpus=16` | Rejected, as the API would (422). Not silently rounded |
| trace | 5 runaway jobs (10-48x estimate) | Replayed as given (the brief defines actual runtime). Flagged; guard evaluated as a variant |
| logs | 6 noise line templates repeated in every log (heartbeats, epochs, deprecation warnings) | Learned from corpus frequency and stripped before matching |
| logs | **Credentials in 4 logs** (`Authorization: Bearer …`, `SERVICE_PASSWORD=…`) | Redacted on ingest, never matched on, never returned (tested) |
| logs | F910-F912: no resolution recorded | Returned with "no fix recorded" plus a clearly labelled suggestion from the nearest same-cause log |
| logs | F900/F901: identical logs, contradictory fixes | Both returned, flagged `conflicting` |

## Repository layout
```
broker/      clock, fake provider, SQLite store, engine (scheduler, reaper, ledger), costs, replay, api
retrieval/   glossary (everyday words → failure concepts), index (BM25 + cause grouping + abstention), evaluate
tests/       engine, API, replay and retrieval tests
data/        the exercise's input files (unmodified) + my probe questions
reports/     generated replay and retrieval results
```

## What I cut, and what I would do next
1. **Launch intent log.** Write the intent with a client token before `launch_node()` and re-adopt the node on restart, instead of terminating orphans.
2. **Runtime guard with owner notification** (alert at 2x the estimate, kill at 4x unless extended). The largest cost lever found.
3. **History-aware fair share and per-team budgets**, once Finance defines budgets.
4. **Checkpoint-resume contract.** That unlocks interruptible nodes for more jobs and makes preemption for high priority reasonable.
5. **Retrieval:** a hybrid of lexical and embedding search, or LLM query rewriting, for vocabulary outside the glossary; a feedback loop so engineers can mark the fix that worked; ingest new failures automatically from `POST /jobs/{id}/complete`.
6. **Multi-instance:** Postgres plus a single leader for the scheduler loop, if more than one replica is ever needed.
7. Metrics export (Prometheus) for the three alerts in DESIGN.md §8.

## How this was built (AI use and time)

> **Ankur, before submitting:** fill in the start and finish times and your hours, and edit this section so it truthfully describes your own part (what you reviewed, changed or decided). The brief asks for honesty here, and the interviews will ask you to explain and change this code without AI.

- **Tools:** Claude Code (Anthropic, model Claude Opus 5.5) in VS Code. It explored the data, proposed and implemented the design, wrote the tests and documentation, and ran the replays and evaluations. Commits made with it carry a `Co-Authored-By: Claude` trailer.
- **My part:** _[to fill in]_
- **Started:** _[date/time]_ · **Finished:** _[date/time]_ · **Hours worked, including time with AI tools:** _[n]_
