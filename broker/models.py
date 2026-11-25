"""Plain data types shared by the broker, store and API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

PRIORITIES = {"low": 0, "normal": 1, "high": 2}
VALID_GPUS = (1, 2, 4, 8)

# Job states. "queued" includes jobs reserved on a node that is still booting.
QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED = "queued", "running", "succeeded", "failed", "cancelled"
TERMINAL = {SUCCEEDED, FAILED, CANCELLED}

# Node states (broker side). DRAINING = takes no new jobs, terminated once empty.
LAUNCHING, READY, DRAINING = "launching", "ready", "draining"
N_TERMINATED, N_FAILED = "terminated", "launch_failed"
ALIVE = {LAUNCHING, READY, DRAINING}


@dataclass
class BrokerConfig:
    max_nodes: int = 10
    # Terminate a node after it has had no running or reserved job for this long.
    # Never before it has lived 10 minutes: that minimum is billed anyway.
    idle_reap_minutes: float = 10.0
    # "fair": priority, then the team using the fewest GPUs now, then submit time;
    #         at the node cap, drain a node of the team holding the most nodes.
    # "fifo": priority, then submit time. The alternative used for comparison.
    policy: str = "fair"
    # A waiting job moves up one priority level per this many minutes, up to high.
    aging_minutes: float = 60.0
    # After CapacityUnavailable, do not try that node type again for this long.
    capacity_retry_s: float = 120.0


@dataclass
class Job:
    id: str
    team: str
    gpus: int
    estimated_minutes: float
    priority: str
    state: str
    submitted_at: float
    idempotency_key: Optional[str] = None
    node_id: Optional[str] = None  # node it runs on, or the booting node it is reserved on
    started_at: Optional[float] = None  # first start; wait time is measured to this
    last_started_at: Optional[float] = None  # latest start (differs if a failed boot requeued it)
    ended_at: Optional[float] = None
    # Simulation only: how long the job "really" runs and how it ends.
    sim_runtime_s: Optional[float] = None
    sim_outcome: Optional[str] = None

    @property
    def wait_s(self) -> Optional[float]:
        return None if self.started_at is None else self.started_at - self.submitted_at


@dataclass
class Node:
    id: str  # the provider's node id
    node_type: str
    gpus: int
    price_per_hour: float
    state: str
    launched_at: float
    launched_for_team: str
    ready_at: Optional[float] = None
    ended_at: Optional[float] = None
    owner_team: Optional[str] = None  # team of the latest job; idle time is charged to it
    idle_since: Optional[float] = None
    accounted_until: Optional[float] = None  # ledger is written up to this time


@dataclass
class LedgerEntry:
    """Cost spread evenly over [start, end), or charged at one instant when start == end."""
    node_id: Optional[str]
    team: Optional[str]  # None = platform overhead
    kind: str  # used | idle | overhead
    start: float
    end: float
    gpu_seconds: float
    cost: float


@dataclass
class Stats:
    launch_attempts: int = 0
    capacity_errors: int = 0
    launch_failures: int = 0
    fairness_drains: int = 0
    orphans_terminated: int = 0
