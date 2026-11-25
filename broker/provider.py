"""Fake cloud provider, modelling the facts in the brief:

* node types gpu-s / gpu-m / gpu-l with 1 / 4 / 8 GPUs at 1.00 / 4.50 / 8.50 per hour;
* boot takes 4-8 minutes; ~3% of launches never become ready and are reported
  failed 15 minutes after launch;
* billing per second from launch, 10-minute minimum per node;
* launches can fail with CapacityUnavailable, in bursts.

Modelling choices (assumptions):
* Capacity outages are windows per node type: each hour, each type has a 4%
  chance of an outage starting, lasting 10-60 minutes. Every launch inside a
  window fails, which gives bursts rather than isolated failures.
* Billing for a launch that never becomes ready stops when the failure is
  reported (15 minutes after launch).
* Interruptible nodes are not modelled (the brief makes them optional).

Randomness comes from (seed, launch number) or (seed, type, hour), never from a
shared RNG. Runs are reproducible, and no RNG state has to survive a restart.

State lives in its own SQLite file, standing in for "the cloud": while the broker
is down, its nodes are still alive here and still billing.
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
MIN_BILLED_SECONDS = 600
BOOT_MIN_S, BOOT_MAX_S = 4 * 60, 8 * 60
LAUNCH_FAILURE_RATE = 0.03
LAUNCH_FAILURE_REPORT_S = 15 * 60
OUTAGE_START_PROB_PER_HOUR = 0.04
OUTAGE_MIN_S, OUTAGE_MAX_S = 10 * 60, 60 * 60


class CapacityUnavailable(Exception):
    pass


@dataclass
class ProviderNode:
    node_id: str
    node_type: str
    launched_at: float
    ready_at: Optional[float]  # None: this launch will never become ready
    terminated_at: Optional[float] = None  # for a doomed launch: when failure is reported
    end_reason: Optional[str] = None  # terminated | launch_failed

    def state(self, now: float) -> str:
        if self.terminated_at is not None and now >= self.terminated_at:
            return "failed" if self.end_reason == "launch_failed" else "terminated"
        if self.ready_at is not None and now >= self.ready_at:
            return "ready"
        return "pending"

    def cost(self, now: float) -> float:
        ended = self.terminated_at is not None and now >= self.terminated_at
        lived = (self.terminated_at if ended else now) - self.launched_at
        if ended:
            lived = max(lived, MIN_BILLED_SECONDS)
        return lived * NODE_TYPES[self.node_type]["price_per_hour"] / 3600


class FakeProvider:
    def __init__(self, clock: SimClock, db_path: str = ":memory:", seed: int = 1,
                 capacity_outages: bool = True) -> None:
        self.clock = clock
        self.seed = seed
        self.capacity_outages = capacity_outages
        self.forced_outage_until: dict[str, float] = {}  # test hook
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS nodes (node_id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self.db.commit()
        self._nodes = {i: ProviderNode(**json.loads(d)) for i, d in self.db.execute("SELECT * FROM nodes")}

    def launch_node(self, node_type: str) -> str:
        now = self.clock.now()
        if self._in_outage(node_type, now):
            raise CapacityUnavailable(f"no {node_type} capacity")
        seq = len(self._nodes) + 1
        rng = random.Random(f"{self.seed}:launch:{seq}")
        doomed = rng.random() < LAUNCH_FAILURE_RATE
        boot = rng.uniform(BOOT_MIN_S, BOOT_MAX_S)
        node = ProviderNode(f"n-{seq:05d}", node_type, now, ready_at=None if doomed else now + boot)
        if doomed:
            node.terminated_at, node.end_reason = now + LAUNCH_FAILURE_REPORT_S, "launch_failed"
        self._save(node)
        return node.node_id

    def terminate_node(self, node_id: str) -> None:
        node, now = self._nodes[node_id], self.clock.now()
        if node.terminated_at is None or node.terminated_at > now:
            node.terminated_at, node.end_reason = now, "terminated"
            self._save(node)

    def describe_node(self, node_id: str) -> dict:
        n, now = self._nodes[node_id], self.clock.now()
        return {**asdict(n), "state": n.state(now), "cost_so_far": n.cost(now)}

    def describe_nodes(self) -> list[dict]:
        return [self.describe_node(i) for i in sorted(self._nodes)]

    def next_event_time(self, after: float) -> Optional[float]:
        """Earliest moment strictly after `after` at which a node becomes ready or fails."""
        times = [t for n in self._nodes.values() for t in (n.ready_at, n.terminated_at)
                 if t is not None and t > after and (n.end_reason != "terminated")]
        return min(times, default=None)

    def total_cost(self) -> float:
        now = self.clock.now()
        return sum(n.cost(now) for n in self._nodes.values())

    def close(self) -> None:
        self.db.close()

    def _in_outage(self, node_type: str, now: float) -> bool:
        if self.forced_outage_until.get(node_type, -1) > now:
            return True
        if not self.capacity_outages:
            return False
        hour = int(now // 3600)
        for h in (hour, hour - 1):  # an outage that started last hour may still be running
            rng = random.Random(f"{self.seed}:outage:{node_type}:{h}")
            if rng.random() < OUTAGE_START_PROB_PER_HOUR:
                start = h * 3600 + rng.uniform(0, 3600)
                if start <= now < start + rng.uniform(OUTAGE_MIN_S, OUTAGE_MAX_S):
                    return True
        return False

    def _save(self, node: ProviderNode) -> None:
        self._nodes[node.node_id] = node
        self.db.execute("INSERT OR REPLACE INTO nodes VALUES (?, ?)", (node.node_id, json.dumps(asdict(node))))
        self.db.commit()
