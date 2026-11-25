"""The Job Broker: scheduling, idle reaping, job lifecycle and cost accounting.

How time moves
--------------
The broker is a discrete-event simulation over a SimClock. `advance_to(t)`
jumps from one interesting moment to the next (a node becomes ready or fails, a
job's simulated runtime ends, an idle node reaches its reap deadline, a capacity
retry is due) and at each moment runs `_step()`:
  1. sync node state from the provider,
  2. end jobs whose simulated runtime is over,
  3. schedule queued jobs (place, reserve on a booting node, or launch),
  4. reap idle nodes.

Cost accounting
---------------
Every billed second lands in an append-only ledger:
  used      GPUs a job requested x time it ran -> the job's team
  idle      free GPUs, boot time, 10-min minimum top-up -> the team the node serves
  overhead  launches that never became ready, orphaned nodes -> the platform
Entries are written whenever a node's jobs change, so the ledger adds up to the
provider's bill (a test checks this).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from . import provider as prov
from .clock import SimClock
from .models import (ALIVE, CANCELLED, DRAINING, FAILED, LAUNCHING, N_FAILED, N_TERMINATED,
                     PRIORITIES, QUEUED, READY, RUNNING, SUCCEEDED, TERMINAL, VALID_GPUS,
                     BrokerConfig, Job, LedgerEntry, Node, Stats)
from .store import Store


class BrokerError(Exception):
    """Base for errors the API turns into 4xx responses."""


class ValidationError(BrokerError):
    pass


class NotFound(BrokerError):
    pass


class Conflict(BrokerError):
    pass


class Broker:
    def __init__(self, config: BrokerConfig, store: Store, provider: prov.FakeProvider,
                 clock: SimClock) -> None:
        self.cfg = config
        self.store = store
        self.provider = provider
        self.clock = clock

        self.jobs: dict[str, Job] = {j.id: j for j in store.load_jobs()}
        self.nodes: dict[str, Node] = {n.id: n for n in store.load_nodes()}
        self.ledger: list[LedgerEntry] = store.load_ledger()
        self.idem: dict[str, str] = store.load_idempotency()  # "team:key" -> job id
        kv = store.load_kv()
        self._job_seq: int = int(kv.get("job_seq", 0))
        self.retry_at: dict[str, float] = kv.get("retry_at", {})  # node type -> next launch attempt
        self.stats = Stats(**kv.get("stats", {}))
        saved_now = float(kv.get("now", clock.now()))
        if saved_now > clock.now():
            clock.set(saved_now)  # simulated time resumes where it stopped

        # Indexes so a step never scans finished history.
        self._active: set[str] = {j.id for j in self.jobs.values() if j.state not in TERMINAL}
        self._live: set[str] = {n.id for n in self.nodes.values() if n.state in ALIVE}
        self._by_node: dict[str, set[str]] = {}
        for jid in self._active:
            if self.jobs[jid].node_id:
                self._by_node.setdefault(self.jobs[jid].node_id, set()).add(jid)

        # Changes not yet written to the store.
        self._dirty_jobs: set[str] = set()
        self._dirty_nodes: set[str] = set()
        self._new_ledger: list[LedgerEntry] = []
        self._new_idem: dict[str, str] = {}

        self._reconcile_with_provider()
        self._commit()

    # =================================================================== public API
    def submit(self, team: str, gpus: int, estimated_minutes: float, priority: str = "normal",
               idempotency_key: Optional[str] = None, sim_runtime_s: Optional[float] = None,
               sim_outcome: Optional[str] = None) -> tuple[Job, bool]:
        """Returns (job, created). The same team + idempotency key returns the original job."""
        team = (team or "").strip()
        if not team:
            raise ValidationError("team is required")
        if gpus not in VALID_GPUS:
            raise ValidationError(f"gpus must be one of {VALID_GPUS}, got {gpus}")
        if not float(estimated_minutes) > 0:
            raise ValidationError("estimated_minutes must be positive")
        if priority not in PRIORITIES:
            raise ValidationError(f"priority must be one of {list(PRIORITIES)}")

        key = f"{team}:{idempotency_key}" if idempotency_key else None
        if key in self.idem:
            return self.jobs[self.idem[key]], False

        self._job_seq += 1
        job = Job(id=f"j-{self._job_seq:06d}", team=team, gpus=int(gpus),
                  estimated_minutes=float(estimated_minutes), priority=priority, state=QUEUED,
                  submitted_at=self.clock.now(), idempotency_key=idempotency_key,
                  sim_runtime_s=sim_runtime_s, sim_outcome=sim_outcome)
        self.jobs[job.id] = job
        self._active.add(job.id)
        self._dirty_jobs.add(job.id)
        if key:
            self.idem[key] = self._new_idem[key] = job.id
        self._step()
        self._commit()
        return job, True

    def get_job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise NotFound(f"no job {job_id}")
        return self.jobs[job_id]

    def cancel(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        if job.state in TERMINAL:
            raise Conflict(f"job {job_id} is already {job.state}")
        self._end_job(job, CANCELLED)
        self._step()
        self._commit()
        return job

    def complete(self, job_id: str, outcome: str) -> Job:
        """Called by whatever runs the job to report that it finished."""
        if outcome not in (SUCCEEDED, FAILED):
            raise ValidationError("outcome must be 'succeeded' or 'failed'")
        job = self.get_job(job_id)
        if job.state != RUNNING:
            raise Conflict(f"job {job_id} is {job.state}; only running jobs can complete")
        self._end_job(job, outcome)
        self._step()
        self._commit()
        return job

    def advance_to(self, t: float) -> None:
        if t < self.clock.now():
            raise ValidationError("cannot move simulated time backwards")
        while (nxt := self._next_event_time()) is not None and nxt <= t:
            self.clock.set(nxt)
            self._step()
            self._commit()  # keep the crash window to one simulated step
        self.clock.set(t)
        self._step()
        self._commit()

    def advance(self, seconds: float) -> None:
        self.advance_to(self.clock.now() + seconds)

    def run_until_quiet(self) -> None:
        """Advance until nothing is left to happen (used by trace replay)."""
        while (nxt := self._next_event_time()) is not None:
            self.advance_to(nxt)

    def queue(self) -> list[Job]:
        """Jobs waiting for a booting node first, then waiting jobs in scheduling order."""
        reserved = [j for j in self._active_jobs() if j.state == QUEUED and j.node_id]
        return sorted(reserved, key=lambda j: (j.submitted_at, j.id)) + self._ordered_queue()

    def active_nodes(self) -> list[Node]:
        return [self.nodes[i] for i in sorted(self._live)]

    def node_view(self, n: Node) -> dict:
        return {**asdict(n), "free_gpus": self._free_gpus(n),
                "running_jobs": [j.id for j in self._jobs_on(n.id, RUNNING)],
                "reserved_jobs": [j.id for j in self._jobs_on(n.id, QUEUED)]}

    # ============================================================== event loop
    def _step(self) -> None:
        self._sync_provider()
        self._finish_due_jobs()
        self._schedule()
        if self._reap_idle():
            self._schedule()  # a reaped node may have freed a slot under the cap

    def _next_event_time(self) -> Optional[float]:
        now = self.clock.now()
        times = [self.provider.next_event_time(now)]
        times += [j.last_started_at + j.sim_runtime_s for j in self._active_jobs()
                  if j.state == RUNNING and j.sim_runtime_s is not None]
        times += [self._reap_deadline(n) for n in self.active_nodes()]
        if any(j.state == QUEUED and j.node_id is None for j in self._active_jobs()):
            times += list(self.retry_at.values())
        future = [t for t in times if t is not None and t > now]
        return min(future, default=None)

    def _finish_due_jobs(self) -> None:
        now = self.clock.now()
        for j in self._active_jobs():
            if j.state == RUNNING and j.sim_runtime_s is not None and j.last_started_at + j.sim_runtime_s <= now:
                self._end_job(j, j.sim_outcome or SUCCEEDED)

    # ===================================================================== jobs
    def _active_jobs(self) -> list[Job]:
        return [self.jobs[i] for i in sorted(self._active)]

    def _jobs_on(self, node_id: str, state: Optional[str] = None) -> list[Job]:
        """Running jobs and reservations on a node (or only one of the two)."""
        js = [self.jobs[i] for i in sorted(self._by_node.get(node_id, ()))]
        return [j for j in js if state is None or j.state == state]

    def _set_node(self, job: Job, node_id: Optional[str]) -> None:
        if job.node_id:
            self._by_node[job.node_id].discard(job.id)
        job.node_id = node_id
        if node_id:
            self._by_node.setdefault(node_id, set()).add(job.id)
        self._dirty_jobs.add(job.id)

    def _start(self, job: Job, node: Node) -> None:
        now = self.clock.now()
        self._accrue(node, now)
        job.state = RUNNING
        self._set_node(job, node.id)
        job.started_at = now if job.started_at is None else job.started_at
        job.last_started_at = now
        node.owner_team, node.idle_since = job.team, None
        self._dirty_nodes.add(node.id)

    def _end_job(self, job: Job, state: str) -> None:
        now = self.clock.now()
        node = self.nodes.get(job.node_id) if job.node_id else None
        if node is not None and job.state == RUNNING:
            self._accrue(node, now)
        job.state, job.ended_at = state, now
        self._set_node(job, None)
        self._active.discard(job.id)
        if node is not None and node.state in (READY, DRAINING) and not self._jobs_on(node.id):
            node.idle_since = now
            self._dirty_nodes.add(node.id)

    # =============================================================== scheduling
    def _effective_priority(self, j: Job) -> int:
        """Base priority, plus one level per `aging_minutes` waited, capped at high."""
        waited = self.clock.now() - j.submitted_at
        return min(PRIORITIES[j.priority] + int(waited // (self.cfg.aging_minutes * 60)), PRIORITIES["high"])

    def _ordered_queue(self) -> list[Job]:
        waiting = [j for j in self._active_jobs() if j.state == QUEUED and j.node_id is None]
        if self.cfg.policy == "fifo":
            return sorted(waiting, key=lambda j: (-self._effective_priority(j), j.submitted_at, j.id))
        # Fair: within a priority level, repeatedly take the oldest job of the team
        # holding the fewest GPUs. Each pick counts toward that team, so a team that
        # floods the queue is interleaved with the others instead of served first.
        use: dict[str, int] = {}
        for j in self._active_jobs():
            if j.node_id:
                use[j.team] = use.get(j.team, 0) + j.gpus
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

    def _find_node(self, j: Job) -> Optional[Node]:
        """A live, non-draining node with room, holding no other team's jobs (security rule)."""
        cands = [n for n in self.active_nodes()
                 if n.state in (READY, LAUNCHING) and self._free_gpus(n) >= j.gpus
                 and all(o.team == j.team for o in self._jobs_on(n.id))]
        # Ready before booting, then best fit (keeps big holes for big jobs).
        return min(cands, key=lambda n: (n.state != READY, self._free_gpus(n) - j.gpus, n.id), default=None)

    def _place(self, j: Job, n: Node) -> None:
        if n.state == READY:
            self._start(j, n)
        else:
            self._set_node(j, n.id)  # reservation; starts when the node is ready

    def _schedule(self) -> None:
        ordered = self._ordered_queue()
        backlog: dict[str, int] = {}  # GPUs each team is still waiting for
        for j in ordered:
            backlog[j.team] = backlog.get(j.team, 0) + j.gpus

        blocked: list[Job] = []
        for j in ordered:
            n = self._find_node(j)
            if n is None:
                if len(self._live) >= self.cfg.max_nodes and not self._free_a_slot():
                    blocked.append(j)
                    continue
                n = self._launch_for(j, backlog[j.team])
            if n is not None:
                self._place(j, n)
                backlog[j.team] -= j.gpus

        if blocked and self.cfg.policy == "fair":
            self._drain_for_fairness(blocked)

    def _free_a_slot(self) -> bool:
        """At the node cap, give up an empty node so a job that needs another size can launch."""
        idle = [n for n in self.active_nodes() if n.state != LAUNCHING and not self._jobs_on(n.id)]
        if not idle:
            return False
        self._terminate(min(idle, key=lambda n: (n.idle_since or n.launched_at, n.id)))
        return True

    def _launch_for(self, j: Job, team_backlog_gpus: int) -> Optional[Node]:
        """Launch the smallest node that covers the team's waiting backlog (max 8 GPUs).

        If that type is out of capacity, try the other types that still fit the job.
        A type that failed is not retried for `capacity_retry_s`.
        """
        want = max(j.gpus, min(team_backlog_gpus, 8))
        fits = sorted((t for t, spec in prov.NODE_TYPES.items() if spec["gpus"] >= j.gpus),
                      key=lambda t: prov.NODE_TYPES[t]["gpus"])
        preferred = [t for t in fits if prov.NODE_TYPES[t]["gpus"] >= want]
        now = self.clock.now()
        for t in preferred + [t for t in reversed(fits) if t not in preferred]:
            if self.retry_at.get(t, 0) > now:
                continue
            self.stats.launch_attempts += 1
            try:
                node_id = self.provider.launch_node(t)
            except prov.CapacityUnavailable:
                self.stats.capacity_errors += 1
                self.retry_at[t] = now + self.cfg.capacity_retry_s
                continue
            self.retry_at.pop(t, None)
            node = Node(id=node_id, node_type=t, gpus=prov.NODE_TYPES[t]["gpus"],
                        price_per_hour=prov.NODE_TYPES[t]["price_per_hour"], state=LAUNCHING,
                        launched_at=now, launched_for_team=j.team)
            self.nodes[node_id] = node
            self._live.add(node_id)
            self._dirty_nodes.add(node_id)
            return node
        return None  # no capacity now; the job stays queued and we retry later

    def _drain_for_fairness(self, blocked: list[Job]) -> None:
        """At the node cap, stop feeding one node of the team holding the most nodes.

        The node finishes its running jobs, then is terminated, and its slot goes to
        the locked-out team. Running jobs are never killed. At most one drain per
        blocked team at a time.
        """
        draining = sum(n.state == DRAINING for n in self.active_nodes())
        blocked_teams = list(dict.fromkeys(j.team for j in blocked))
        if draining >= len(blocked_teams):
            return
        nodes_of: dict[str, list[Node]] = {}
        for n in self.active_nodes():
            jobs = self._jobs_on(n.id)
            if n.state == READY and jobs:
                nodes_of.setdefault(jobs[0].team, []).append(n)
        fair_share = self.cfg.max_nodes / len({j.team for j in self._active_jobs()})
        for team in blocked_teams[draining:]:
            mine = len(nodes_of.get(team, []))
            donors = [(len(ns), t) for t, ns in nodes_of.items()
                      if t != team and len(ns) > fair_share and len(ns) > mine + 1]
            if not donors:
                continue
            donor = max(donors)[1]
            node = min(nodes_of[donor], key=lambda n: (n.gpus - self._free_gpus(n), n.id))  # least busy
            node.state = DRAINING
            nodes_of[donor].remove(node)
            self.stats.fairness_drains += 1
            self._dirty_nodes.add(node.id)

    # ==================================================================== nodes
    def _reap_deadline(self, n: Node) -> Optional[float]:
        if n.state == LAUNCHING or self._jobs_on(n.id):
            return None
        if n.state == DRAINING:
            return self.clock.now()  # drained and empty: release the slot now
        # Terminating before the 10-minute minimum saves nothing, so keep it until then.
        return max(n.idle_since + self.cfg.idle_reap_minutes * 60, n.launched_at + prov.MIN_BILLED_SECONDS)

    def _reap_idle(self) -> bool:
        due = [n for n in self.active_nodes()
               if (d := self._reap_deadline(n)) is not None and d <= self.clock.now()]
        for n in due:
            self._terminate(n)
        return bool(due)

    def _terminate(self, n: Node) -> None:
        now = self.clock.now()
        self._accrue(n, now)
        self.provider.terminate_node(n.id)
        lived = now - n.launched_at
        if lived < prov.MIN_BILLED_SECONDS:  # the provider bills 10 minutes anyway
            self._ledger(n.id, n.owner_team or n.launched_for_team, "idle", now, now, 0.0,
                         (prov.MIN_BILLED_SECONDS - lived) * n.price_per_hour / 3600)
        self._close_node(n, N_TERMINATED, now)

    def _close_node(self, n: Node, state: str, at: float) -> None:
        n.state, n.ended_at, n.idle_since = state, at, None
        self._live.discard(n.id)
        self._dirty_nodes.add(n.id)

    def _sync_provider(self) -> None:
        for n in self.active_nodes():
            if n.state != LAUNCHING:
                continue
            d = self.provider.describe_node(n.id)
            if d["state"] == "ready":
                # Boot time is billed: charge it to the team the node was launched for.
                self._ledger(n.id, n.launched_for_team, "idle", n.launched_at, d["ready_at"], 0.0,
                             (d["ready_at"] - n.launched_at) * n.price_per_hour / 3600)
                n.state, n.ready_at = READY, d["ready_at"]
                n.accounted_until = n.idle_since = d["ready_at"]
                self._dirty_nodes.add(n.id)
                for j in self._jobs_on(n.id, QUEUED):
                    self._start(j, n)
            elif d["state"] == "failed":
                # Never became ready: the provider's fault, so platform overhead.
                self.stats.launch_failures += 1
                end = d["terminated_at"]
                self._ledger(n.id, None, "overhead", n.launched_at, end, 0.0,
                             max(end - n.launched_at, prov.MIN_BILLED_SECONDS) * n.price_per_hour / 3600)
                for j in self._jobs_on(n.id, QUEUED):
                    self._set_node(j, None)  # back to the queue, original submit time kept
                self._close_node(n, N_FAILED, end)

    def _reconcile_with_provider(self) -> None:
        """After a restart: terminate provider nodes the broker has no record of.

        That happens if the process died between launch_node() and the commit that
        records the node. Such a node holds no jobs (the reservation was never
        committed), so terminating it is safe. Its cost is platform overhead.
        """
        for d in self.provider.describe_nodes():
            if d["node_id"] in self.nodes or d["state"] not in ("pending", "ready"):
                continue
            self.provider.terminate_node(d["node_id"])
            cost = self.provider.describe_node(d["node_id"])["cost_so_far"]
            self._ledger(d["node_id"], None, "overhead", d["launched_at"], self.clock.now(), 0.0, cost)
            self.stats.orphans_terminated += 1
        self._sync_provider()

    # =============================================================== accounting
    def _ledger(self, node_id, team, kind, start, end, gpu_seconds, cost) -> None:
        e = LedgerEntry(node_id, team, kind, start, end, gpu_seconds, cost)
        self.ledger.append(e)
        self._new_ledger.append(e)

    def _split(self, n: Node, t0: float, t1: float) -> list[LedgerEntry]:
        """Cost of a ready node over [t0, t1), during which its jobs did not change.

        Only one team is ever on a node (security rule), so: GPUs in use are that
        team's "used" cost, free GPUs are that team's "idle" cost.
        """
        dt = t1 - t0
        if dt <= 0:
            return []
        per_gpu_s = n.price_per_hour / 3600 / n.gpus
        running = self._jobs_on(n.id, RUNNING)
        team = running[0].team if running else (n.owner_team or n.launched_for_team)
        used = sum(j.gpus for j in running)
        out = []
        if used:
            out.append(LedgerEntry(n.id, team, "used", t0, t1, used * dt, used * dt * per_gpu_s))
        if n.gpus > used:
            out.append(LedgerEntry(n.id, team, "idle", t0, t1, 0.0, (n.gpus - used) * dt * per_gpu_s))
        return out

    def _accrue(self, n: Node, until: float) -> None:
        if n.state == LAUNCHING:
            return  # boot time is booked when the node becomes ready
        for e in self._split(n, n.accounted_until, until):
            self.ledger.append(e)
            self._new_ledger.append(e)
        n.accounted_until = max(n.accounted_until, until)
        self._dirty_nodes.add(n.id)

    def provisional_entries(self) -> list[LedgerEntry]:
        """Cost of live nodes since their last ledger write, for reports (not stored)."""
        now = self.clock.now()
        out: list[LedgerEntry] = []
        for n in self.active_nodes():
            if n.state == LAUNCHING:
                out.append(LedgerEntry(n.id, n.launched_for_team, "idle", n.launched_at, now, 0.0,
                                       (now - n.launched_at) * n.price_per_hour / 3600))
            else:
                out += self._split(n, n.accounted_until, now)
        return out

    # ============================================================== persistence
    def _commit(self) -> None:
        kv = {"now": self.clock.now(), "job_seq": self._job_seq, "retry_at": self.retry_at,
              "stats": asdict(self.stats)}
        self.store.commit([self.jobs[i] for i in self._dirty_jobs], [self.nodes[i] for i in self._dirty_nodes],
                          self._new_ledger, self._new_idem, kv)
        self._dirty_jobs.clear()
        self._dirty_nodes.clear()
        self._new_ledger = []
        self._new_idem = {}
