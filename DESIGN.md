# Design notes

Why the broker behaves the way it does. See the README for how to run it.

## 1. How much weight each stakeholder got

| Who | What they said | Weight | What the design does |
|---|---|---|---|
| Security | No two teams' jobs on one machine at the same time | **Hard rule** | A node only takes jobs from the team already on it. An empty node can serve another team afterwards (assumption: nodes are cleaned between tenants). |
| Finance | Bill doubled, about a third was idle; who is accountable? | High | Every billed second goes to a team or to a platform-overhead line, and the report adds up to the provider bill (tested). Idle cost is shown per team, next to used cost. |
| ML engineers | Start within 10 minutes | Medium | Jobs reserve on booting nodes, high priority goes first, and fair share stops one team's burst starving the others. 90-100% of jobs start within 10 minutes for every team except vision during its own burst (§6). |
| Platform team | Must not be paged weekly | High | Provider failures are absorbed (capacity retry and node-type fallback, failed boots requeued, orphaned nodes cleaned at start-up). One process and SQLite, nothing else to run. |

## 2. Scheduling (`engine.py: _schedule`)
At every event (job submitted or finished, node ready or failed, capacity retry due):
1. **Order** waiting jobs: effective priority first, then the team holding the fewest GPUs right now, then submit time. Each pick counts toward its team, so a team submitting 168 jobs at once is interleaved with the others.
2. **Place** each job on a node with room that holds no other team's jobs. Ready nodes come before booting ones, then best fit. A booting node takes *reservations*, so a burst fills nodes as they come up instead of launching one node per job.
3. **Launch** if nothing fits: the smallest node type that covers the team's waiting GPUs, up to 8. One 1-GPU job gets `gpu-s`; ten waiting 1-GPU jobs get `gpu-l`. The cap is 10 live nodes.
4. **At the cap**, terminate an empty node if there is one. Otherwise, if a team is locked out, **drain** one node of the team holding the most nodes above its fair share (`10 / active teams`). The drained node takes no new jobs, finishes the running ones, and then its slot goes to the locked-out team. Running jobs are never killed.

**High priority** means ordering only: high before normal before low. It never preempts running jobs, because jobs have no checkpoint-resume and preempting would throw away paid work. **Aging:** a waiting job moves up one level per 60 minutes waited, so low priority cannot starve forever.

**Fairness** here means *no team can lock the others out*. It does not mean equal GPU-hours: if nobody else is waiting, one team may use everything. That needs no quotas, which someone would have to set and maintain.

## 3. Idle reaper
A node with no running or reserved job for 10 minutes (`idle_reap_minutes`) is terminated, but never before it has lived 10 minutes, because the 10-minute minimum is billed anyway. 10 is a trade-off: a shorter N saves idle cost, but more jobs then wait for a new boot (4-8 minutes).

## 4. Cost attribution

| Ledger kind | What | Charged to | Why |
|---|---|---|---|
| `used` | GPUs requested × runtime (the brief's GPU-hours) | the job's team | Direct use |
| `idle` | Free GPUs on the team's node, boot time, empty time before reaping, 10-minute minimum top-up | the team the node serves | With the security rule nobody else *could* use those GPUs; the team's job shapes caused them |
| `overhead` | Launches that never became ready; orphaned nodes after a crash | `(platform overhead)` | No team caused or controls these |

Entries are written whenever a node's jobs change. A report window pro-rates entries that cross its edges, and live nodes add a provisional entry up to "now".

## 5. Failure handling

| Failure | Behaviour |
|---|---|
| `CapacityUnavailable` (bursty) | Try the other node types that fit. Don't retry a failed type for 2 minutes. Jobs stay queued and the user sees no error. |
| Launch never becomes ready (3%) | When the provider reports it (15 minutes), reserved jobs go back to the queue with their original submit time. Cost goes to platform overhead. |
| Broker crash | See §7. |

## 6. Replay findings (5 seeds; tables in `reports/replay_results.md`)
- **One vision burst** (about 168 one-GPU jobs at 2025-03-05 06:10 UTC) is about 2x what 10 nodes × 8 GPUs can run at once. It sets the overall p90 wait (about 97 minutes), and nothing else comes close. The fix is a business decision, not scheduling: raise the cap for known sweeps, submit sweeps as `low`, or publish an expected start time.
- **Fair vs FIFO:** about the same cost (3402 vs 3311, within seed noise). Fair protects small teams during the burst: platform's p90 wait is 6 minutes under fair vs 57 under FIFO.
- **Idle is about a third of the bill**, matching Finance's complaint. Most of it comes from a few long jobs that use only part of their node. Example: a 2-GPU job estimated at 4 hours ran 46 hours on a node with more GPUs than it needed, and nobody else could use the rest. Five jobs ran 10-48x their estimate. See "next steps" in the README.

## 7. Restart safety
- All broker state is in SQLite: jobs, nodes, ledger, idempotency keys, counters, simulated clock. It is written in one transaction per operation and per simulated step.
- The fake provider persists separately, standing in for the cloud: nodes keep billing while the broker is down.
- **At start-up**, provider nodes the broker has no record of are terminated, and their cost goes to overhead. That covers a crash between `launch_node()` and the commit. Such nodes hold no jobs, because the reservation was in the same uncommitted step.

## 8. Retrieval track
See the docstring in `retrieval/index.py`. Key choices:
- **Keyword search (BM25) + a glossary** of everyday words → failure causes. No embeddings: it runs offline, is deterministic, and every match can be explained.
- **Relevance = same cause**, so logs sharing a recorded fix are pulled up together.
- **Abstain** instead of guessing when a question has no failure signal.
- **Untrusted log content:** credentials found in 4 logs are redacted and never returned.
- **Missing fixes** (F910-F912) are labelled "no fix recorded" with a *suggested* fix; **contradictory fixes** for identical logs (F900/F901) are both shown and flagged.
- **Hybrid search was tried and rejected.** I combined BM25 with static word embeddings (potion-base-8M, averaged word-piece vectors) using Reciprocal Rank Fusion (k=60). The acceptance rule was fixed before testing: the each-log-as-query score must not drop, all 6 no-answer questions must still get nothing, and 01c P@5 must rise. Results: each-log-as-query 1.00 → 0.90; 01c P@5 0.944 → 0.889 (Q06, Q09 and Q18 picked up wrong-cause logs); Q21 still unanswered. The embedding cut-off, derived from the logs only (highest similarity between logs of different causes, 0.53), sits above Q21's 0.50 but not far above an off-topic question's 0.45, so no cut-off rescues Q21 without risking off-topic answers. With 59 logs that have distinctive error strings, exact terms are the stronger signal. A larger embedding model should be judged on the each-log-as-query check before 01c is touched.
- **LangSmith:** `python -m retrieval.langsmith_eval` uploads 01c as a dataset and records each run as an experiment with P@3, P@5 and correct no-answer scores. It's optional and needs `LANGSMITH_API_KEY`; `--dry-run` scores locally.
- **Evaluation protocol:** tune only on leave-one-out over the logs. The labelled questions (`01c`) are a held-out test set. Glossary entries may come only from the logs, their resolutions, or general domain knowledge. 8 entries that had been copied from the labelled questions were removed, which gives the honest score: P@5 0.944, with Q21 missed.

## 9. Assumptions
- Times without an offset are UTC; trace offsets are converted.
- Exact duplicate trace rows are double-submits.
- `gpus` must be 1, 2, 4 or 8; anything else is rejected (422).
- Nodes are cleaned between tenants, so sequential reuse across teams is allowed.
- A launch that never becomes ready is billed until the failure is reported (15 minutes).
- Capacity outages: per type, a 4% chance per hour of a 10-60 minute outage.
- Interruptible nodes are not used (optional in the brief; jobs have no checkpoint-resume).
- Wait time = first start − submit.
- One broker process; concurrency via one lock.
