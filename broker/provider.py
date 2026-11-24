"""Fake cloud provider.

Models the facts given in the brief:

* node types gpu-s / gpu-m / gpu-l with 1 / 4 / 8 GPUs at 1.00 / 4.50 / 8.50 per hour;
* interruptible variants at 35% of the price, reclaimed with 2 minutes' notice;
* boot takes 4-8 minutes; ~3% of launches never become ready and are reported
  failed 15 minutes after launch;
* billing per second from launch, 10-minute minimum per node;
* launches can fail with CapacityUnavailable, and those failures come in bursts.

Modelling choices (assumptions, documented in DESIGN.md):

* Capacity outages are windows per node type. Each hour, each type has a
  probability of an outage starting; an outage lasts 10-60 minutes. Every
  launch inside a window fails. That gives bursts, not independent failures.
* "About 5% of node-hours lost" is modelled as an exponential time-to-reclaim
  with a mean of 20 hours of node life, i.e. a reclaim hazard of 0.05 per
  node-hour.
* The provider stops billing a failed launch at the moment it reports the
  failure (15 minutes after launch).

Randomness is derived from (seed, launch number) or (seed, type, hour), never
from a shared mutable RNG. So the provider needs no RNG state to survive a
restart, and runs are reproducible.

State is kept in its own SQLite file. That stands in for "the cloud": after the
broker restarts, nodes it launched are still alive and billing here.
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import asdict, dataclass
from typing import Optional

from .clock import SimClock

NODE_TYPES: dict[str, dict] = {
    "gpu-s": {"gpus": 1, "price_per_hour": 1.00},
    "gpu-m": {"gpus": 4, "price_per_hour": 4.50},
    "gpu-l": {"gpus": 8, "price_per_hour": 8.50},
}
INTERRUPTIBLE_PRICE_FACTOR = 0.35
MIN_BILLED_SECONDS = 600
BOOT_MIN_S, BOOT_MAX_S = 4 * 60, 8 * 60
LAUNCH_FAILURE_RATE = 0.03
LAUNCH_FAILURE_REPORT_S = 15 * 60
RECLAIM_NOTICE_S = 120
RECLAIM_HAZARD_PER_HOUR = 0.05
OUTAGE_START_PROB_PER_HOUR = 0.04
OUTAGE_MIN_S, OUTAGE_MAX_S = 10 * 60, 60 * 60


class CapacityUnavailable(Exception):
    pass


class UnknownNode(Exception):
    pass


def hourly_price(node_type: str, interruptible: bool) -> float:
    p = NODE_TYPES[node_type]["price_per_hour"]
    return p * INTERRUPTIBLE_PRICE_FACTOR if interruptible else p


@dataclass
class ProviderNode:
    node_id: str
    node_type: str
    interruptible: bool
    client_token: Optional[str]
    launched_at: float
    ready_at: Optional[float]  # None => this launch will never become ready
    failed_at: Optional[float]  # set when the launch is doomed
    reclaim_at: Optional[float]  # interruptible only
    terminated_at: Optional[float] = None
    end_reason: Optional[str] = None  # terminated | launch_failed | reclaimed

    def state(self, now: float) -> str:
        if self.terminated_at is not None and now >= self.terminated_at:
            return {"launch_failed": "failed", "reclaimed": "reclaimed"}.get(
                self.end_reason or "", "terminated"
            )
        if self.ready_at is not None and now >= self.ready_at:
            return "ready"
        return "pending"

    def reclaim_notice_at(self) -> Optional[float]:
        return None if self.reclaim_at is None else self.reclaim_at - RECLAIM_NOTICE_S

    def billed_seconds(self, now: float) -> float:
        """Seconds billed so far. The 10-minute minimum applies once the node has ended."""
        end = self.terminated_at if self.terminated_at is not None else now
        end = min(end, now)
        lived = max(0.0, end - self.launched_at)
        if self.terminated_at is not None and now >= self.terminated_at:
            return max(lived, MIN_BILLED_SECONDS)
        return lived

    def cost(self, now: float) -> float:
        return self.billed_seconds(now) * hourly_price(self.node_type, self.interruptible) / 3600.0


class FakeProvider:
    def __init__(self, clock: SimClock, db_path: str = ":memory:", seed: int = 1,
                 capacity_outages: bool = True) -> None:
        self.clock = clock
        self.seed = seed
        self.capacity_outages = capacity_outages
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS nodes (node_id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self.db.commit()
        self._nodes: dict[str, ProviderNode] = {}
        for node_id, data in self.db.execute("SELECT node_id, data FROM nodes"):
            self._nodes[node_id] = ProviderNode(**json.loads(data))
        row = self.db.execute("SELECT v FROM meta WHERE k='launch_seq'").fetchone()
        self._launch_seq = int(row[0]) if row else 0
        # Test hook: force outages regardless of the random model.
        self.forced_outage_until: dict[str, float] = {}

    # ----------------------------------------------------------------- public API
    def launch_node(self, node_type: str, interruptible: bool = False,
                    client_token: Optional[str] = None) -> str:
        """Start a node. Idempotent on client_token. Raises CapacityUnavailable."""
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type!r}")
        if client_token is not None:
            for n in self._nodes.values():
                if n.client_token == client_token:
                    return n.node_id
        now = self.clock.now()
        if self._in_outage(node_type, now):
            raise CapacityUnavailable(f"no {node_type} capacity at t={now:.0f}")

        self._launch_seq += 1
        rng = random.Random(f"{self.seed}:launch:{self._launch_seq}")
        node_id = f"n-{self._launch_seq:05d}"
        doomed = rng.random() < LAUNCH_FAILURE_RATE
        boot = rng.uniform(BOOT_MIN_S, BOOT_MAX_S)
        reclaim_at = None
        if interruptible:
            reclaim_at = now + boot + rng.expovariate(RECLAIM_HAZARD_PER_HOUR) * 3600.0
        node = ProviderNode(
            node_id=node_id, node_type=node_type, interruptible=interruptible,
            client_token=client_token, launched_at=now,
            ready_at=None if doomed else now + boot,
            failed_at=now + LAUNCH_FAILURE_REPORT_S if doomed else None,
            reclaim_at=None if doomed else reclaim_at,
        )
        if doomed:
            node.terminated_at, node.end_reason = node.failed_at, "launch_failed"
        self._nodes[node_id] = node
        self._save(node)
        return node_id

    def terminate_node(self, node_id: str) -> None:
        node = self._get(node_id)
        now = self.clock.now()
        if node.terminated_at is not None and node.terminated_at <= now:
            return  # already gone; terminate is idempotent
        node.terminated_at, node.end_reason, node.reclaim_at = now, "terminated", None
        self._save(node)

    def describe_node(self, node_id: str) -> dict:
        n = self._get(node_id)
        now = self.clock.now()
        return {
            **asdict(n),
            "state": n.state(now),
            "gpus": NODE_TYPES[n.node_type]["gpus"],
            "reclaim_notice_at": n.reclaim_notice_at(),
            "cost_so_far": n.cost(now),
        }

    def describe_nodes(self) -> list[dict]:
        return [self.describe_node(i) for i in sorted(self._nodes)]

    def next_event_time(self, after: float) -> Optional[float]:
        """Earliest provider-side state change strictly after `after` (for the event loop)."""
        times = []
        for n in self._nodes.values():
            for t in (n.ready_at, n.failed_at, n.reclaim_notice_at(), n.reclaim_at):
                if t is not None and t > after and (n.terminated_at is None or t <= n.terminated_at):
                    times.append(t)
        return min(times) if times else None

    def total_cost(self) -> float:
        now = self.clock.now()
        return sum(n.cost(now) for n in self._nodes.values())

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ internals
    def _get(self, node_id: str) -> ProviderNode:
        self._materialise_reclaims()
        try:
            return self._nodes[node_id]
        except KeyError:
            raise UnknownNode(node_id) from None

    def _materialise_reclaims(self) -> None:
        now = self.clock.now()
        for n in self._nodes.values():
            if n.reclaim_at is not None and n.terminated_at is None and n.reclaim_at <= now:
                n.terminated_at, n.end_reason = n.reclaim_at, "reclaimed"
                self._save(n)

    def _in_outage(self, node_type: str, now: float) -> bool:
        if self.forced_outage_until.get(node_type, -1) > now:
            return True
        if not self.capacity_outages:
            return False
        hour = int(now // 3600)
        for h in (hour, hour - 1):  # an outage can start in the previous hour and spill over
            rng = random.Random(f"{self.seed}:outage:{node_type}:{h}")
            if rng.random() < OUTAGE_START_PROB_PER_HOUR:
                start = h * 3600 + rng.uniform(0, 3600)
                if start <= now < start + rng.uniform(OUTAGE_MIN_S, OUTAGE_MAX_S):
                    return True
        return False

    def _save(self, node: ProviderNode) -> None:
        self.db.execute("INSERT OR REPLACE INTO nodes VALUES (?, ?)", (node.node_id, json.dumps(asdict(node))))
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('launch_seq', ?)", (str(self._launch_seq),))
        self.db.commit()
