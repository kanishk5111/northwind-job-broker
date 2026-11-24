# Design notes

This explains why the broker behaves the way it does, so whoever takes it over can change it with confidence. The README covers how to run it.

## 1. How much weight each stakeholder got

| Who | What they said | Weight | What the design does |
|---|---|---|---|
| Security | No two teams' jobs on one machine at the same time | **Hard constraint** | `team_isolation=True`. Sequential reuse is allowed: an empty node can serve another team. *Assumption:* nodes are scrubbed between tenants, which is the provider's or the image's job. Replay prices the rule at about 6% of the bill (2970 vs 3162 per week), which is cheap for a security guarantee. |
| Finance | Bill doubled, about a third was idle; who is accountable? | High | Every billed second goes to a team or to an explicit platform-overhead line, and the report adds up to the provider bill (tested). Waste (idle, boot, minimum billing) is shown per team, next to used cost. Idle reaper, right-sizing, and "don't strand a big node" rules. |
| ML engineers | Start within 10 minutes; don't care about cost | Medium | Jobs reserve on booting nodes so nothing waits twice. High priority goes first. Fair share stops one team's burst starving others. 10 minutes is met for about 90-98% of jobs of every team except vision during its burst. That burst asks for about 2x the capacity the 10-node cap allows, and no scheduler fixes that (see §6). |
| Platform team (small) | Must not be paged weekly | High | Provider failures are absorbed, not escalated: capacity back-off and type fallback, doomed launches retried, reclaimed jobs requeued, orphaned nodes cleaned at start-up. One process, SQLite, no extra infrastructure. §8 lists what would page and why rarely. |

## 2. Scheduling

At every event (job submitted or finished, node ready or failed or reclaimed, back-off expiry), the scheduler:

1. **Orders the waiting jobs** by effective priority, then by the team holding the fewest GPUs right now, then by submit time (`policy="fair"`). Each pick counts toward the team's usage, so a team that submits 168 jobs at once is interleaved with everyone else, not served first.
2. **Places** each job on a compatible node: same team or empty, enough free GPUs, not draining, interruptible only if allowed. Ready nodes come before booting ones, then best fit, which keeps big holes for big jobs. A booting node takes *reservations*, so a burst fills nodes as they come up instead of launching one node per job.
3. **Launches** a node for jobs that still don't fit. The size covers the team's waiting backlog, up to 8 GPUs: one 1-GPU job gets `gpu-s`, ten waiting 1-GPU jobs get `gpu-l`. The node cap is 10.
4. **Avoids stranding GPUs.** It does not put a job alone on an *empty* node so much larger than it needs that the idle GPUs over the job's estimate exceed 2 GPU-hours. It launches a right-sized node instead, except at the cap, where waiting is worse. Replay found one 2-GPU job estimated at 4h (it ran 46h) alone on a reused 8-GPU node, which cost about 290 in idle. The rule cut total cost by 8% for about 3 more minutes of p90 wait for small teams.
5. **At the cap**, it frees an empty node if one exists. Otherwise, if a team is locked out, it **drains** one node of the team holding the most nodes above its fair share (`max_nodes / active teams`). The drained node takes no new work, finishes its running jobs, and its slot goes to the locked-out team. Running jobs are never killed for fairness.

### What "high priority" means
- It is ordering only: high goes before normal, normal before low, within the fair-share rule.
- **No preemption of running jobs.** Jobs have no checkpoint-resume contract, so preempting throws away work that someone paid for. If checkpointing is ever guaranteed, preemption of low priority by high priority is a small change in `_schedule`.
- **Aging:** a waiting job moves up one level per 60 minutes waited, so low priority cannot starve forever.
- High and normal jobs never go on interruptible nodes.

### Fairness: why this policy
"Fair" here means *no team can lock others out*. It does not mean equal GPU-hours: one team running more because nobody else wants GPUs is fine. Least-current-usage ordering plus draining at the cap gives that without quotas, which would need someone to set and maintain them. Replay result (seed 1): under FIFO, platform's p90 wait is 83 minutes because of the vision burst; under fair it is 8. Total cost is the same within seed noise (mean of 5 seeds: 3162 vs 3140).

**Not done:** history-aware fair share (decayed usage over days) and per-team quotas or budgets. Both are easy to add to the ordering key once Finance decides budgets.

## 3. Idle reaper
A node with no running or reserved job for `idle_reap_minutes` (default **10**) is terminated, but never before it has lived 10 minutes, because the 10-minute minimum is billed anyway. Replay sweep: N=0 saves about 4% but adds about 6 minutes to p90 wait. N=20-30 costs 3-5% more for no wait benefit. 10 keeps non-burst teams near the 10-minute start goal. This is a dial for Finance and ML to agree on, with the curve in `reports/replay_results.md`.

## 4. Cost attribution

| Ledger kind | What | Charged to | Why |
|---|---|---|---|
| `used` | GPUs requested × time running × node per-GPU price | the job's team | Direct consumption, and the brief's definition of GPU-hours. |
| `idle` | Unused GPUs on a node serving a team, and an empty node waiting to be reaped | the team on (or last on) the node | With isolation, nobody else *could* use those GPUs. The team's job shape caused them (e.g. a 2-GPU job on a 4-GPU node). |
| `boot` | Launch to ready | the team the node was launched for | They asked for it. |
| `min_bill` | Top-up to 10 minutes for short-lived nodes | the node's owner | As above. |
| `overhead` | Launches that never became ready; orphaned nodes found after a crash | `(platform overhead)` | No team caused or controls these. Charging them to a team would be noise in that team's bill. |

The report shows `used` and `waste` per team separately. "Who is accountable" then has an answer: a team with high waste relative to used has job shapes or patterns that strand capacity.

Implementation: entries are written whenever a node's occupancy changes. Windows pro-rate entries that cross their edges. Live nodes add a provisional entry up to "now". `test_ledger_reconciles_with_provider_bill` checks that the ledger equals the provider bill.

## 5. Failure handling

| Failure | Behaviour |
|---|---|
| `CapacityUnavailable` (bursty) | Per-type exponential back-off (1 → 15 min), fall back to another type that fits. Jobs stay queued; nothing errors to the user. |
| Launch never becomes ready (3%) | At the provider's failure report (15 min), reservations go back to the queue at their original position. Cost goes to platform overhead. |
| Interruptible notice (2 min) | Node goes to draining (no new work). |
| Interruptible reclaimed | Running jobs are requeued with their original submit time and rerun from scratch (no checkpoint contract assumed). Lost work stays in `used`, because it was consumed. |
| Broker crash | See §7. |
| Runaway job | Optional `max_runtime_factor` (off by default, see §6). |

## 6. Replay findings (5 seeds; details in `reports/replay_results.md`)

- **The vision burst on 2025-03-05 06:10 UTC** (about 168 one-GPU jobs in 5 minutes) is about 2x what 10 nodes × 8 GPUs can run at once. It sets the overall p90 (about 100+ minutes) and vision's poor start-within-10-min rate. Nothing else is close. Options for the owners: raise the node cap during known sweeps, have vision submit sweeps as `low` so they fill gaps, or accept and publish an expected-start time.
- **Fair vs FIFO**: same cost, and fair protects small teams during the burst (seed 1: platform p90 8 vs 83 min; worst-team p90 averaged over seeds is also lower).
- **Runaway jobs are the largest cost lever.** Five jobs ran 10-48x their estimate; two were 8-GPU jobs at 12h and 48h against a 1h estimate. A 4x runtime guard cuts the bill by about **21%**. It is *off* by default because it fails jobs that may be legitimate. Recommendation: alert the owner at 2x and kill at 4x unless they extend it.
- **Interruptible nodes for `low`** save about 5% with the reclaim model used. Worth it once jobs can resume from checkpoints.
- **Team isolation** costs about 6%, which is cheap for the guarantee Security asked for.

## 7. Restart safety
- All broker state (jobs, nodes, ledger, idempotency keys, back-off, counters, simulated clock) is in SQLite. It is written in one transaction per public operation and per simulated step, so a crash loses at most the step in flight.
- The fake provider persists separately, standing in for the cloud: nodes keep billing while the broker is down.
- **Start-up reconciliation:** provider nodes the broker has no record of are terminated, and their cost booked as overhead. That happens when the process dies between `launch_node()` and the commit. They hold no jobs, because the reservation was in the same uncommitted step, so killing them is safe. *Better, not done:* write a launch intent with a client token first, then re-adopt the node on restart (the provider already supports `client_token`).
- Tested with file-backed DBs (`test_restart_*`) and by hard-killing the real HTTP server.

## 8. Operations: what would page, and why rarely
Alert only on things a human must fix:
- the queue's oldest job has waited longer than X while live nodes are below the cap (the scheduler is stuck);
- capacity errors for all types longer than Y minutes (provider-wide outage, the only action is to tell users);
- orphan terminations above 0 (crashes are happening).

Everything else is self-healing and visible in `/stats`.

## 9. Retrieval track (design summary)
See `retrieval/index.py` docstring for the pipeline. Key decisions:
- **Lexical + glossary, not embeddings.** It runs offline, deterministic, and in milliseconds with nothing to download, and every match can be explained by pointing at a word. The weakness is vocabulary the glossary lacks. Next step: a hybrid with a small local embedding model, or LLM query rewriting, kept behind the same `search()` interface and evaluated on the same sets.
- **Relevance = same cause**, so siblings of a strong hit are pulled up together.
- **Abstain** instead of returning the least-bad match. Six of the 24 labelled questions have no answer, and a confident wrong fix is worse than "nothing similar".
- **Untrusted log content:** four logs contain credential dumps. They are redacted on ingest, never used for matching, and never returned.
- **Data honesty:** missing fixes are labelled "missing" with a *suggested* fix from the nearest neighbour; contradictory fixes for identical logs are returned with both answers flagged.

## 10. Assumptions (all in one place)
- Times without an offset are UTC. The trace's offsets are converted.
- Exact duplicate trace rows are client double-submits.
- `gpus` must be 1, 2, 4 or 8; anything else is rejected (422), not rounded.
- A node is scrubbed between tenants (sequential reuse across teams is allowed).
- Billing for a doomed launch stops when the provider reports the failure (15 min).
- Reclaim hazard: 0.05 per node-hour (exponential), after boot.
- Capacity outages: per type, about 4% chance per hour of a 10-60 minute outage.
- No checkpoint-resume: a requeued job restarts from zero.
- Wait time = first start − submit (a requeued job keeps its first wait).
- One broker process; concurrency via one lock.
