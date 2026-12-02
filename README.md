# Northwind Job Broker

A service that accepts GPU jobs from teams, places them on rented cloud nodes, starts and stops nodes to control cost, and reports cost per team. It also has an endpoint that returns similar past failures and their fixes, given a failed job's log or a question.

Everything runs on a **simulated clock** against a **fake cloud provider**, so a week of traffic replays in seconds and runs are reproducible. Scenario and data are fictional (take-home exercise).

Design decisions: [DESIGN.md](DESIGN.md). Results: [reports/replay_results.md](reports/replay_results.md) and [reports/retrieval_eval.md](reports/retrieval_eval.md).

## Quick start (Python 3.10+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

pytest                          # 50 tests, ~4 s
python -m broker.replay         # trace replay, fair vs FIFO, 5 seeds, ~8 s
python -m retrieval.evaluate    # P@3 / P@5 for the failure search, ~2 s
python -m retrieval.langsmith_eval   # optional: same scores as a LangSmith experiment (needs LANGSMITH_API_KEY)
python -m broker.api            # dashboard on http://127.0.0.1:8000, API docs at /docs
```

The API keeps state in `broker.db` and `provider.db`. Stop and restart it and it continues where it was; delete both files for a clean start.

```bash
curl -X POST localhost:8000/jobs -H 'content-type: application/json' -H 'Idempotency-Key: exp-42' \
     -d '{"team":"vision","gpus":4,"estimated_minutes":60}'
curl -X POST localhost:8000/sim/advance -H 'content-type: application/json' -d '{"minutes":15}'
curl localhost:8000/nodes
curl 'localhost:8000/reports/cost?start=2025-03-03T00:00:00Z'
curl -X POST localhost:8000/failures/search -H 'content-type: application/json' \
     -d '{"text":"my training job died, GPU memory exhausted"}'
```

## API

| Method & path | Purpose |
|---|---|
| `POST /jobs` | Submit `{team, gpus∈{1,2,4,8}, estimated_minutes, priority∈{low,normal,high}}`. Returns 201. The same `Idempotency-Key` header from the same team returns the original job with 200. |
| `GET /jobs/{id}` | Job state, node, wait time |
| `POST /jobs/{id}/cancel` | Cancel a queued or running job (409 if already finished) |
| `POST /jobs/{id}/complete` | `{outcome: succeeded｜failed}`: reports that a running job ended |
| `GET /queue` | Waiting jobs, in scheduling order |
| `GET /nodes` | Live nodes, free GPUs, running and reserved jobs |
| `GET /reports/cost?start=&end=` | Per team: GPU-hours, used cost, idle cost, total; platform overhead on its own line |
| `POST /failures/search` | `{text, k}`: similar past failures with fixes, or `abstained: true` |
| `POST /sim/advance {minutes}` · `GET /sim/clock` | Move or read the simulated clock |

Errors: 404 unknown job, 409 wrong state, 422 invalid input. `sim_runtime_minutes` on submit (optional) makes the simulator end the job by itself.

## Code map
```
broker/models.py     data classes + BrokerConfig (all settings)
broker/provider.py   fake cloud: boot time, failed boots, capacity outages, billing
broker/engine.py     the broker: scheduling, idle reaper, lifecycle, cost ledger, restart
broker/costs.py      cost report for a time window
broker/store.py      SQLite persistence
broker/api.py        HTTP API
broker/replay.py     trace cleaning + replay, fair vs FIFO
retrieval/           glossary, search index, evaluation
tests/               one test section per requirement
```

## Results

**Trace replay** (479 jobs after cleaning, mean of 5 seeds):

| policy | weekly cost | idle share | p50 wait | p90 wait | platform team p90 |
|---|---:|---:|---:|---:|---:|
| **fair (default)** | 3402 | 34% | 6.3 min | 97 min | **6 min** |
| fifo (alternative) | 3311 | 32% | 6.3 min | 97 min | 57 min |

- The overall p90 comes from one vision burst of about 168 jobs, about 2x what the 10-node cap can run at once. For every other team, 90-100% of jobs start within 10 minutes.
- Fair and FIFO cost about the same, but under FIFO the burst makes small teams wait an hour.

**Failure search:**

| set | P@3 | P@5 | no-answer questions |
|---|---:|---:|---:|
| 24 labelled questions (held-out test set) | 0.94 | 0.94 | 6/6 correctly empty |
| each log used as the query (n=54) | 1.00 | 1.00 | – |

**How it was evaluated.** The labelled questions are a test set: nothing is tuned against them. Only the leave-one-out check over the logs is used for tuning. My first version broke this rule: 8 glossary entries (e.g. "blew up", "infinite", "hangs") were copied from the labelled questions and appear in no log, which inflated the score to 1.00. I removed them.

The one miss is Q21, "training blew up, gradients infinite": no word in it appears in the logs, so the system returns nothing rather than guessing. I tried hybrid search (keywords + embeddings, merged with Reciprocal Rank Fusion) to catch wording like this. It made results worse (01c P@5 0.889) and still missed Q21, so it was not adopted; see DESIGN.md §8. Even 0.94 is likely optimistic for truly new wording, because the data is synthetic with clean clusters.

## Data problems found and how they are handled

| File | Problem | Handling |
|---|---|---|
| trace | 15 timestamps with `+01:00` / `-07:00` offsets | Converted to UTC, then sorted |
| trace | 13 exact duplicate rows | Dropped as double-submits |
| trace | `gpus=3` and `gpus=16` | Rejected, as the API would |
| trace | 5 runaway jobs (10-48x their estimate) | Replayed as given, listed in the report |
| logs | Noise lines repeated in every log | Detected by frequency and ignored |
| logs | Credentials in 4 logs | Redacted, never returned |
| logs | F910-F912 have no fix | Returned as "no fix recorded" with a suggested fix |
| logs | F900/F901: same log, different fixes | Both returned, flagged as conflicting |

## Not done, and next steps
1. **Runtime guard:** warn at 2x the estimate and stop at 4x. Five runaway jobs cause much of the idle cost.
2. **Don't put a small long job alone on a big empty node:** launch a right-sized node instead.
3. **Interruptible nodes** for low priority, once jobs can resume from a checkpoint.
4. History-based fair share and per-team budgets, once Finance defines budgets.
5. Retrieval: try a larger embedding model, judged first on the each-log-as-query check (a small one made results worse), and collect real user questions to test on.

## How this was built (AI use and time)

- **Tool:** Claude Code (Anthropic, model Claude Opus 5.5) in VS Code. It explored the data files, proposed and implemented the design, wrote the tests and documentation, and ran the replays and evaluations. Every commit carries a `Co-Authored-By: Claude` line.
- **My part:** _[to fill in]_
- **Timeline (IST, from the git history):**
  - Session 1: 2026-11-24, about 20:50–21:25. Data exploration, then the full first version (broker, API, replay, retrieval, docs).
  - Session 2: 2026-11-25, about 12:50–13:05. Cut the scope to what the brief requires so every part can be explained.
- **Hours:** about 1 hour of building with the AI tool across the two sessions, plus _[n]_ hours of my own reading and review of the code. Commits came quickly because the AI generated code fast; the timestamps are real and the history is not squashed.
