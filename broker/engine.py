"""The Job Broker: scheduling, idle reaping, job lifecycle and cost accounting.

How time moves
--------------
The broker is a discrete-event simulation over a SimClock. `advance_to(t)`
jumps from one interesting moment to the next: a node becomes ready or fails, a
job's simulated runtime ends, an idle node reaches its reap deadline, a capacity
back-off expires, an interruptible node gets its notice. At each moment it runs
`_step()`, which
  1. syncs node state from the provider,
  2. ends jobs whose simulated runtime is over,
  3. schedules queued jobs (place, reserve, or launch),
  4. reaps idle nodes.
So a simulated week of trace runs in seconds and the results are exact.

Cost accounting
---------------
Every node's billed time ends up in an append-only ledger, split by who caused
it:
  used      GPUs a job requested x time it ran, at the node's per-GPU price.
  idle      unused GPUs on a node serving a team, plus an empty node waiting to
            be reaped. Charged to the team that last used the node.
  boot      launch to ready. Charged to the team the node was launched for.
  min_bill  top-up to the 10-minute minimum. Charged to the node's owner.
  overhead  launches that never became ready, and orphaned nodes. Charged to
            the platform, because no team caused or controls them.
Entries are written whenever a node's occupancy changes, so the ledger adds up
to exactly the provider's bill (a test checks this).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Optional

from . import provider as prov
from .clock import SimClock
from .models import (ALIVE, CANCELLED, DRAINING, FAILED, LAUNCHING, N_FAILED, N_RECLAIMED,
                     N_TERMINATED, PRIORITIES, QUEUED, READY, RUNNING, SUCCEEDED, TERMINAL,
                     VALID_GPUS, BrokerConfig, Job, LedgerEntry, Node, Stats)
from .store import Store


class BrokerError(Exception):
    """Base for errors the API turns into 4xx responses."""


class ValidationError(BrokerError):
    pass


class NotFound(BrokerError):
    pass


class Conflict(BrokerError):
    pass


MAX_ESTIMATE_MINUTES = 7 * 24 * 60


class Broker:
    def __init__(self, config: BrokerConfig, store: Store, provider: prov.FakeProvider,
                 clock: SimClock) -> None:
        self.cfg = config
        self.store = store
        self.provider = provider
        self.clock = clock

        self.jobs: dict[str, Job] = {j.id: j for j in store.load_jobs()}
        # Indexes over non-terminal jobs, so a step never scans finished history.
        self._active: set[str] = {j.id for j in self.jobs.values() if j.state not in TERMINAL}
        self._by_node: dict[str, set[str]] = {}
        for jid in self._active:
            if self.jobs[jid].node_id:
                self._by_node.setdefault(self.jobs[jid].node_id, set()).add(jid)
        self.nodes: dict[str, Node] = {n.id: n for n in store.load_nodes()}
        self._live: set[str] = {n.id for n in self.nodes.values() if n.state in ALIVE}
        self.ledger: list[LedgerEntry] = store.load_ledger()
        self.idem: dict[str, tuple[str, str]] = store.load_idempotency()
        kv = store.load_kv()
        self._job_seq: int = int(kv.get("job_seq", 0))
        self.backoff: dict[str, list[float]] = kv.get("backoff", {})  # type -> [until, failures]
        self.stats = Stats(**kv.get("stats", {}))
        saved_now = float(kv.get("now", clock.now()))
        if saved_now > clock.now():
            clock.set(saved_now)  # simulated time resumes where it stopped

        self._dirty_jobs: set[str] = set()
        self._dirty_nodes: set[str] = set()
        self._new_ledger: list[LedgerEntry] = []
        self._new_idem: dict[str, tuple[str, str]] = {}

        self._reconcile_with_provider()
        self._commit()

    # =================================================================== public API
    def submit(self, team: str, gpus: int, estimated_minutes: float, priority: str = "normal",
               idempotency_key: Optional[str] = None, sim_runtime_s: Optional[float] = None,
               sim_outcome: Optional[str] = None) -> tuple[Job, bool]:
        """Returns (job, created). Re-submitting the same idempotency key returns the original job."""
        team = (team or "").strip()
        if not team:
            raise ValidationError("team is required")
        if gpus not in VALID_GPUS:
            raise ValidationError(f"gpus must be one of {VALID_GPUS}, got {gpus}")
        if not (0 < float(estimated_minutes) <= MAX_ESTIMATE_MINUTES):
            raise ValidationError(f"estimated_minutes must be in (0, {MAX_ESTIMATE_MINUTES}]")
        if priority not in PRIORITIES:
            raise ValidationError(f"priority must be one of {list(PRIORITIES)}")
        if sim_outcome is not None and sim_outcome not in TERMINAL:
            raise ValidationError(f"sim_outcome must be one of {sorted(TERMINAL)}")

        if idempotency_key:
            req_hash = hashlib.sha256(json.dumps(
                [team, gpus, float(estimated_minutes), priority], sort_keys=True).encode()).hexdigest()
            scoped_key = f"{team}:{idempotency_key}"  # keys are per team, so teams cannot collide
            if scoped_key in self.idem:
                job_id, prev_hash = self.idem[scoped_key]
                if prev_hash != req_hash:
                    raise Conflict("idempotency key reused with a different request")
                self.stats.idempotent_replays += 1
                self._commit()
                return self.jobs[job_id], False

        self._job_seq += 1
        job = Job(id=f"j-{self._job_seq:06d}", team=team, gpus=int(gpus),
                  estimated_minutes=float(estimated_minutes), priority=priority, state=QUEUED,
                  submitted_at=self.clock.now(), idempotency_key=idempotency_key,
                  sim_runtime_s=sim_runtime_s, sim_outcome=sim_outcome)
        self.jobs[job.id] = job
        self._active.add(job.id)
        self._dirty_jobs.add(job.id)
        if idempotency_key:
            self.idem[scoped_key] = self._new_idem[scoped_key] = (job.id, req_hash)
        self._step()
        self._commit()
        return job, True

    def get_job(self, job_id: str) -> Job:
        try:
            return self.jobs[job_id]
        except KeyError:
            raise NotFound(f"no job {job_id}") from None

    def cancel(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        if job.state in TERMINAL:
            raise Conflict(f"job {job_id} is already {job.state}")
        self._end_job(job, CANCELLED, "cancelled_by_user")
        self._step()
        self._commit()
        return job

    def complete(self, job_id: str, outcome: str) -> Job:
        """Called by whatever runs the job to report that it finished."""
        if outcome not in (SUCCEEDED, FAILED):
            raise ValidationError("outcome must be 'succeeded' or 'failed'")
        job = self.get_job(job_id)
        if job.state != RUNNING:
            raise Conflict(f"job {job_id} is {job.state}, only running jobs can complete")
        self._end_job(job, outcome, "reported")
        self._step()
        self._commit()
        return job

    def advance_to(self, t: float) -> None:
        if t < self.clock.now():
            raise ValidationError("cannot move simulated time backwards")
        while True:
            nxt = self._next_event_time()
            if nxt is None or nxt > t:
                break
            self.clock.set(nxt)
            self._step()
            self._commit()  # keep the crash window to one simulated step
        self.clock.set(t)
        self._step()
        self._commit()

    def advance(self, seconds: float) -> None:
        self.advance_to(self.clock.now() + seconds)

    def run_until_quiet(self, limit_s: float = 60 * 24 * 3600) -> None:
        """Advance until no job is active and every node is gone (used by trace replay)."""
        horizon = self.clock.now() + limit_s
        while self.clock.now() < horizon:
            nxt = self._next_event_time()
            if nxt is None:
                break
            self.advance_to(min(nxt, horizon))

    def queue(self) -> list[Job]:
        """Reserved jobs (waiting for a booting node) first, then waiting jobs in policy order."""
        reserved = sorted((self.jobs[i] for i in self._active
                           if self.jobs[i].state == QUEUED and self.jobs[i].node_id),
                          key=lambda j: (j.submitted_at, j.id))
        return reserved + self._ordered_queue()

    def active_nodes(self) -> list[Node]:
        return self._alive()

    def node_view(self, n: Node) -> dict:
        running = [j.id for j in self._jobs_on(n.id, RUNNING)]
        reserved = [j.id for j in self._jobs_on(n.id, QUEUED)]
        return {**asdict(n), "free_gpus": self._free_gpus(n), "running_jobs": running,
                "reserved_jobs": reserved}

    # ============================================================== event handling
    def _step(self) -> None:
        self._sync_provider()
        self._finish_due_jobs()
        self._schedule()
        if self._reap_idle():
            self._schedule()  # a reaped node may have freed a slot under the cap

    def _next_event_time(self) -> Optional[float]:
        now = self.clock.now()
        times: list[float] = []
        p = self.provider.next_event_time(now)
        if p is not None:
            times.append(p)
        for j in self._active_jobs():
            if j.state == RUNNING:
                for t in (self._sim_end(j), self._runtime_limit(j)):
                    if t is not None:
                        times.append(t)
        for n in self._alive():
            d = self._reap_deadline(n)
            if d is not None:
                times.append(d)
        if any(j.state == QUEUED and j.node_id is None for j in self._active_jobs()):
            times += [until for until, _ in self.backoff.values()]
        future = [t for t in times if t > now]
        return min(future) if future else None

    def _sim_end(self, j: Job) -> Optional[float]:
        return None if j.sim_runtime_s is None else j.last_started_at + j.sim_runtime_s

    def _runtime_limit(self, j: Job) -> Optional[float]:
        if self.cfg.max_runtime_factor is None:
            return None
        return j.last_started_at + j.estimated_minutes * 60 * self.cfg.max_runtime_factor

    def _finish_due_jobs(self) -> None:
        now = self.clock.now()
        for j in [j for j in self._active_jobs() if j.state == RUNNING]:
            end, limit = self._sim_end(j), self._runtime_limit(j)
            if limit is not None and limit <= now and (end is None or limit < end):
                self.stats.runtime_kills += 1
                self._end_job(j, FAILED, "exceeded_max_runtime")
            elif end is not None and end <= now:
                self._end_job(j, j.sim_outcome or SUCCEEDED, "simulated")

    # ======================================================================= jobs
    def _active_jobs(self) -> list[Job]:
        return [self.jobs[i] for i in self._active]

    def _jobs_on(self, node_id: str, state: Optional[str] = None) -> list[Job]:
        """Running jobs and reservations on a node (or only one of the two)."""
        js = [self.jobs[i] for i in sorted(self._by_node.get(node_id, ()))]
        return [j for j in js if state is None or j.state == state]

    def _set_node(self, job: Job, node_id: Optional[str]) -> None:
        if job.node_id:
            self._by_node.get(job.node_id, set()).discard(job.id)
        job.node_id = node_id
        if node_id:
            self._by_node.setdefault(node_id, set()).add(job.id)

    def _start(self, job: Job, node: Node) -> None:
        now = self.clock.now()
        self._accrue(node, now)
        job.state = RUNNING
        self._set_node(job, node.id)
        job.started_at = job.started_at if job.started_at is not None else now
        job.last_started_at = now
        job.attempts += 1
        node.owner_team, node.idle_since = job.team, None
        self._dirty_jobs.add(job.id)
        self._dirty_nodes.add(node.id)

    def _end_job(self, job: Job, state: str, reason: str) -> None:
        now = self.clock.now()
        node = self.nodes.get(job.node_id) if job.node_id else None
        if node is not None and job.state == RUNNING:
            self._accrue(node, now)
        job.state, job.ended_at, job.end_reason = state, now, reason
        self._set_node(job, None)
        self._active.discard(job.id)
        self._dirty_jobs.add(job.id)
        if node is not None and node.state in (READY, DRAINING) and not self._jobs_on(node.id):
            node.idle_since = now
            self._dirty_nodes.add(node.id)

    def _requeue(self, job: Job, reason: str) -> None:
        """Put a job back in the queue keeping its original submit time (and so its place)."""
        job.state, job.end_reason = QUEUED, reason
        self._set_node(job, None)
        self.stats.jobs_requeued += 1
        self._dirty_jobs.add(job.id)

    # ================================================================= scheduling
    def _effective_priority(self, j: Job) -> int:
        p = PRIORITIES[j.priority]
        if self.cfg.aging_minutes:
            waited = self.clock.now() - j.submitted_at
            p += int(waited // (self.cfg.aging_minutes * 60))
        return min(p, PRIORITIES["high"])

    def _order_key_static(self, j: Job):
        return (-self._effective_priority(j), j.submitted_at, j.id)

    def _team_gpus_in_use(self) -> dict[str, int]:
        use: dict[str, int] = {}
        for j in self._active_jobs():
            if j.state == RUNNING or (j.state == QUEUED and j.node_id):
                use[j.team] = use.get(j.team, 0) + j.gpus
        return use

    def _ordered_queue(self) -> list[Job]:
        waiting = [j for j in self._active_jobs() if j.state == QUEUED and j.node_id is None]
        if self.cfg.policy == "fifo" or not waiting:
            return sorted(waiting, key=self._order_key_static)
        # Fair: within a priority level, repeatedly take the oldest job of the team
        # currently holding the fewest GPUs. Each pick counts toward that team's usage,
        # so a team that floods the queue gets interleaved with the others.
        use = self._team_gpus_in_use()
        heads: dict[tuple[int, str], list[Job]] = {}
        for j in sorted(waiting, key=lambda j: (j.submitted_at, j.id)):
            heads.setdefault((-self._effective_priority(j), j.team), []).append(j)
        order: list[Job] = []
        while heads:
            key = min(heads, key=lambda k: (k[0], use.get(k[1], 0), heads[k][0].submitted_at))
            j = heads[key].pop(0)
            if not heads[key]:
                del heads[key]
            order.append(j)
            use[j.team] = use.get(j.team, 0) + j.gpus
        return order

    def _free_gpus(self, n: Node) -> int:
        return n.gpus - sum(j.gpus for j in self._jobs_on(n.id))

    def _eligible_interruptible(self, j: Job) -> bool:
        return j.priority in self.cfg.interruptible_for

    def _compatible(self, j: Job, n: Node) -> bool:
        if n.state not in (READY, LAUNCHING):  # draining nodes take no new work
            return False
        if n.interruptible and not self._eligible_interruptible(j):
            return False
        if self._free_gpus(n) < j.gpus:
            return False
        if self.cfg.team_isolation and any(o.team != j.team for o in self._jobs_on(n.id)):
            return False
        return True

    def _wasteful_reuse(self, j: Job, n: Node) -> bool:
        """Would `j` sit alone on an empty, much larger node for a long time?"""
        if self._jobs_on(n.id):
            return False  # filling a hole next to the same team's jobs is free
        idle_gpu_hours = (n.gpus - j.gpus) * j.estimated_minutes / 60
        return idle_gpu_hours > self.cfg.max_reuse_waste_gpu_hours

    def _find_node(self, j: Job, allow_oversized: bool = False) -> Optional[Node]:
        cands = [n for n in self._alive() if self._compatible(j, n)
                 and (allow_oversized or not self._wasteful_reuse(j, n))]
        if not cands:
            return None
        pref_spot = self._eligible_interruptible(j)
        # Ready before booting; preferred market; then best fit, which keeps large holes free.
        return min(cands, key=lambda n: (n.state != READY, n.interruptible != pref_spot,
                                         self._free_gpus(n) - j.gpus, n.id))

    def _place(self, j: Job, n: Node) -> None:
        if n.state == READY:
            self._start(j, n)
        else:
            self._set_node(j, n.id)  # reservation on a booting node; starts when it becomes ready
            self._dirty_jobs.add(j.id)

    def _schedule(self) -> None:
        ordered = self._ordered_queue()
        if not ordered:
            return
        unplaced: list[Job] = []
        for j in ordered:
            n = self._find_node(j)
            if n is not None:
                self._place(j, n)
            else:
                unplaced.append(j)

        backlog: dict[tuple[str, bool], int] = {}
        for j in unplaced:
            k = (j.team, self._eligible_interruptible(j))
            backlog[k] = backlog.get(k, 0) + j.gpus

        blocked: list[Job] = []
        for j in unplaced:
            k = (j.team, self._eligible_interruptible(j))
            n = self._find_node(j)  # a node launched earlier in this loop may fit
            if n is None and not self._slot_available():
                # At the cap: an oversized empty node beats waiting, then try freeing a slot.
                n = self._find_node(j, allow_oversized=True)
                if n is None and not self._free_a_slot():
                    blocked.append(j)
                    continue
            if n is None:
                n = self._launch_for(j, backlog[k])
            if n is not None:
                self._place(j, n)
                backlog[k] -= j.gpus

        if blocked and self.cfg.policy == "fair":
            self._drain_for_fairness(blocked)

    def _alive(self) -> list[Node]:
        return [self.nodes[i] for i in sorted(self._live)]

    def _slot_available(self) -> bool:
        return len(self._alive()) < self.cfg.max_nodes

    def _free_a_slot(self) -> bool:
        """At the node cap, give up an empty node so a job that needs another shape can launch."""
        idle = [n for n in self._alive() if n.state in (READY, DRAINING) and not self._jobs_on(n.id)]
        if not idle:
            return False
        victim = min(idle, key=lambda n: (n.idle_since or n.launched_at, n.id))
        self._terminate(victim, "freed_slot")
        return True

    def _launch_for(self, j: Job, team_backlog_gpus: int) -> Optional[Node]:
        """Launch a node for `j`. The size covers the team's waiting backlog, up to 8 GPUs."""
        want = max(j.gpus, min(team_backlog_gpus, 8))
        types = sorted(prov.NODE_TYPES, key=lambda t: prov.NODE_TYPES[t]["gpus"])
        fits = [t for t in types if prov.NODE_TYPES[t]["gpus"] >= j.gpus]
        preferred = [t for t in fits if prov.NODE_TYPES[t]["gpus"] >= want]
        # Fall back to smaller types that still fit if the preferred ones are out of capacity.
        order = preferred + [t for t in reversed(fits) if t not in preferred]
        now = self.clock.now()
        spot = self._eligible_interruptible(j)
        for t in order:
            until, _ = self.backoff.get(t, [0.0, 0])
            if until > now:
                continue
            self.stats.launch_attempts += 1
            try:
                node_id = self.provider.launch_node(t, interruptible=spot)
            except prov.CapacityUnavailable:
                self.stats.capacity_errors += 1
                failures = int(self.backoff.get(t, [0.0, 0])[1]) + 1
                delay = min(self.cfg.backoff_base_s * 2 ** (failures - 1), self.cfg.backoff_max_s)
                self.backoff[t] = [now + delay, failures]
                continue
            self.backoff.pop(t, None)
            node = Node(id=node_id, node_type=t, gpus=prov.NODE_TYPES[t]["gpus"], interruptible=spot,
                        price_per_hour=prov.hourly_price(t, spot), state=LAUNCHING, launched_at=now,
                        launched_for_team=j.team, accounted_until=now)
            self.nodes[node_id] = node
            self._live.add(node_id)
            self._dirty_nodes.add(node_id)
            return node
        return None  # no capacity right now; the job stays queued and we retry after back-off

    def _drain_for_fairness(self, blocked: list[Job]) -> None:
        """At the node cap, stop feeding one node of the team holding the most nodes.

        That node finishes its running jobs, then terminates and frees its slot for a
        locked-out team. Running jobs are never preempted. At most one fairness drain
        runs per blocked team at a time.
        """
        alive = self._alive()
        draining = sum(1 for n in alive if n.state == DRAINING and n.drain_reason == "fairness")
        blocked_teams = list(dict.fromkeys(j.team for j in blocked))
        if draining >= len(blocked_teams):
            return
        nodes_per_team: dict[str, list[Node]] = {}
        for n in alive:
            teams = {j.team for j in self._jobs_on(n.id)}
            if n.state == READY and len(teams) == 1:
                nodes_per_team.setdefault(teams.pop(), []).append(n)
        active_teams = {j.team for j in self._active_jobs()}
        fair_share = self.cfg.max_nodes / max(1, len(active_teams))
        for team in blocked_teams[draining:]:
            mine = len(nodes_per_team.get(team, []))
            donors = [(len(ns), t) for t, ns in nodes_per_team.items()
                      if t != team and len(ns) > fair_share and len(ns) > mine + 1]
            if not donors:
                continue
            _, donor = max(donors)
            node = min(nodes_per_team[donor], key=lambda n: (n.gpus - self._free_gpus(n), n.id))
            node.state, node.drain_reason = DRAINING, "fairness"
            nodes_per_team[donor].remove(node)
            self.stats.fairness_drains += 1
            self._dirty_nodes.add(node.id)

    # ===================================================================== nodes
    def _reap_deadline(self, n: Node) -> Optional[float]:
        if n.state not in (READY, DRAINING) or self._jobs_on(n.id):
            return None
        if n.state == DRAINING:
            return self.clock.now()
        idle_since = n.idle_since if n.idle_since is not None else n.ready_at
        # Terminating before the 10-minute minimum saves nothing, so keep the node until then.
        return max(idle_since + self.cfg.idle_reap_minutes * 60, n.launched_at + prov.MIN_BILLED_SECONDS)

    def _reap_idle(self) -> bool:
        now = self.clock.now()
        reaped = False
        for n in list(self._alive()):
            d = self._reap_deadline(n)
            if d is not None and d <= now:
                self._terminate(n, "idle" if n.state == READY else n.drain_reason or "drained")
                reaped = True
        return reaped

    def _terminate(self, n: Node, reason: str) -> None:
        now = self.clock.now()
        self._accrue(n, now)
        self.provider.terminate_node(n.id)
        self._close_node(n, N_TERMINATED, now)

    def _close_node(self, n: Node, state: str, at: float) -> None:
        lived = at - n.launched_at
        if lived < prov.MIN_BILLED_SECONDS and state != N_FAILED:
            short = prov.MIN_BILLED_SECONDS - lived
            self._ledger(n.id, n.owner_team or n.launched_for_team, "min_bill", at, at, 0.0,
                         short * n.price_per_hour / 3600)
        n.state, n.ended_at, n.idle_since = state, at, None
        self._live.discard(n.id)
        self._dirty_nodes.add(n.id)

    def _sync_provider(self) -> None:
        now = self.clock.now()
        for n in list(self._alive()):
            try:
                d = self.provider.describe_node(n.id)
            except prov.UnknownNode:
                d = {"state": "terminated", "terminated_at": now}
            pstate = d["state"]
            if n.state == LAUNCHING and pstate == "ready":
                self._ledger(n.id, n.launched_for_team, "boot", n.launched_at, d["ready_at"], 0.0,
                             (d["ready_at"] - n.launched_at) * n.price_per_hour / 3600)
                n.state, n.ready_at, n.accounted_until = READY, d["ready_at"], d["ready_at"]
                n.idle_since = d["ready_at"]
                self._dirty_nodes.add(n.id)
                for j in self._jobs_on(n.id, QUEUED):
                    self._start(j, n)
            elif pstate == "failed":
                self.stats.launch_failures += 1
                end = d["terminated_at"]
                cost = max(end - n.launched_at, prov.MIN_BILLED_SECONDS) * n.price_per_hour / 3600
                self._ledger(n.id, None, "overhead", n.launched_at, end, 0.0, cost)
                for j in self._jobs_on(n.id, QUEUED):
                    self._requeue(j, "launch_failed")
                self._close_node(n, N_FAILED, end)
            elif pstate in ("reclaimed", "terminated"):
                # Reclaimed with notice, or vanished without our asking.
                end = d.get("terminated_at") or now
                if n.state != LAUNCHING:
                    self._accrue(n, end)
                else:
                    self._ledger(n.id, n.launched_for_team, "boot", n.launched_at, end, 0.0,
                                 (end - n.launched_at) * n.price_per_hour / 3600)
                self.stats.reclaims += 1
                for j in self._jobs_on(n.id):
                    self._requeue(j, "node_reclaimed")
                self._close_node(n, N_RECLAIMED, end)
            elif (n.state == READY and d.get("reclaim_notice_at") is not None
                  and d["reclaim_notice_at"] <= now):
                n.state, n.drain_reason = DRAINING, "reclaim_notice"
                self._dirty_nodes.add(n.id)

    def _reconcile_with_provider(self) -> None:
        """After a restart: terminate provider nodes the broker has no record of.

        This covers a crash between launch_node() and the commit that records the
        node. Such a node holds no jobs, because the reservation was never committed,
        so killing it is safe. Its cost goes to platform overhead.
        """
        known = set(self.nodes)
        for d in self.provider.describe_nodes():
            if d["node_id"] in known or d["state"] not in ("pending", "ready"):
                continue
            self.provider.terminate_node(d["node_id"])
            cost = self.provider.describe_node(d["node_id"])["cost_so_far"]
            self._ledger(d["node_id"], None, "overhead", d["launched_at"], self.clock.now(), 0.0, cost)
            self.stats.orphans_terminated += 1
        self._sync_provider()

    # ================================================================= accounting
    def _ledger(self, node_id, team, kind, start, end, gpu_s, cost) -> None:
        e = LedgerEntry(node_id, team, kind, start, end, gpu_s, cost)
        self.ledger.append(e)
        self._new_ledger.append(e)

    def _split(self, n: Node, t0: float, t1: float) -> list[LedgerEntry]:
        """Cost of a ready node over [t0, t1), assuming occupancy did not change in between."""
        dt = t1 - t0
        if dt <= 0:
            return []
        per_gpu_s = n.price_per_hour / 3600 / n.gpus
        used: dict[str, int] = {}
        for j in self._jobs_on(n.id, RUNNING):
            used[j.team] = used.get(j.team, 0) + j.gpus
        out = [LedgerEntry(n.id, team, "used", t0, t1, g * dt, g * dt * per_gpu_s) for team, g in used.items()]
        free = n.gpus - sum(used.values())
        if free > 0:
            if used:  # partially filled: idle GPUs charged in proportion to who is on the node
                total = sum(used.values())
                for team, g in used.items():
                    out.append(LedgerEntry(n.id, team, "idle", t0, t1, 0.0, free * dt * per_gpu_s * g / total))
            else:
                out.append(LedgerEntry(n.id, n.owner_team or n.launched_for_team, "idle", t0, t1, 0.0,
                                       free * dt * per_gpu_s))
        return out

    def _accrue(self, n: Node, until: float) -> None:
        if n.state not in (READY, DRAINING) or n.accounted_until is None:
            return
        for e in self._split(n, n.accounted_until, until):
            self.ledger.append(e)
            self._new_ledger.append(e)
        n.accounted_until = max(n.accounted_until, until)
        self._dirty_nodes.add(n.id)

    def provisional_entries(self) -> list[LedgerEntry]:
        """Cost accrued by live nodes since their last ledger write (not persisted)."""
        now = self.clock.now()
        out: list[LedgerEntry] = []
        for n in self._alive():
            if n.state == LAUNCHING:
                out.append(LedgerEntry(n.id, n.launched_for_team, "boot", n.launched_at, now, 0.0,
                                       (now - n.launched_at) * n.price_per_hour / 3600))
            else:
                out += self._split(n, n.accounted_until, now)
        return out

    # ================================================================ persistence
    def _commit(self) -> None:
        kv = {"now": self.clock.now(), "job_seq": self._job_seq, "backoff": self.backoff,
              "stats": asdict(self.stats)}
        self.store.commit([self.jobs[i] for i in self._dirty_jobs],
                          [self.nodes[i] for i in self._dirty_nodes],
                          self._new_ledger, self._new_idem, kv)
        self._dirty_jobs.clear()
        self._dirty_nodes.clear()
        self._new_ledger = []
        self._new_idem = {}
