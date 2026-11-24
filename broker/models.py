"""Plain data types shared by the broker, store and API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

PRIORITIES = {"low": 0, "normal": 1, "high": 2}
VALID_GPUS = (1, 2, 4, 8)

# Job states. "queued" includes jobs reserved on a node that is still booting.
QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED = "queued", "running", "succeeded", "failed", "cancelled"
TERMINAL = {SUCCEEDED, FAILED, CANCELLED}

# Node states, broker side.
LAUNCHING, READY, DRAINING = "launching", "ready", "draining"
N_TERMINATED, N_FAILED, N_RECLAIMED = "terminated", "launch_failed", "reclaimed"
ALIVE = {LAUNCHING, READY, DRAINING}


@dataclass
class BrokerConfig:
    max_nodes: int = 10
    # A node with no running or reserved job for this long is terminated. It is
    # never terminated before it has lived 10 minutes, because the 10-minute
    # minimum is billed anyway.
    idle_reap_minutes: float = 10.0
    # "fair": priority first, then the team using the fewest GPUs right now, then
    #         submit time. Draining frees node slots for teams locked out by the cap.
    # "fifo": priority first, then submit time. This is the alternative for comparison.
    policy: str = "fair"
    # Security: never run two teams' jobs on one node at the same time.
    team_isolation: bool = True
    # A queued job moves up one priority level per this many minutes waited, up to high.
    aging_minutes: Optional[float] = 60.0
    # Priorities that may run on interruptible (35% price) nodes. Empty means never.
    interruptible_for: tuple = ()
    # Back off a node type after CapacityUnavailable: doubles from base to max.
    backoff_base_s: float = 60.0
    backoff_max_s: float = 15 * 60.0
    # Do not put a job alone on an empty node so large that the GPUs it leaves idle,
    # over the job's estimate, exceed this many GPU-hours. Launch a right-sized node
    # instead. Ignored at the node cap, where waiting would be worse.
    max_reuse_waste_gpu_hours: float = 2.0
    # Optional guard: fail a job that has run longer than factor x its estimate.
    max_runtime_factor: Optional[float] = None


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
    node_id: Optional[str] = None  # running on, or reserved on a booting node
    started_at: Optional[float] = None  # first start; wait time is measured to this
    last_started_at: Optional[float] = None  # latest start (differs after a reclaim requeue)
    ended_at: Optional[float] = None
    attempts: int = 0
    end_reason: Optional[str] = None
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
    interruptible: bool
    price_per_hour: float
    state: str
    launched_at: float
    launched_for_team: str
    ready_at: Optional[float] = None
    ended_at: Optional[float] = None
    owner_team: Optional[str] = None  # team of the most recent job; idle time is charged here
    idle_since: Optional[float] = None
    accounted_until: Optional[float] = None
    drain_reason: Optional[str] = None  # fairness | reclaim_notice


@dataclass
class LedgerEntry:
    """Cost spread evenly over [start, end), or charged at one instant when start == end."""
    node_id: Optional[str]
    team: Optional[str]  # None = platform overhead (failed launches, orphans)
    kind: str  # used | idle | boot | min_bill | overhead
    start: float
    end: float
    gpu_seconds: float
    cost: float


@dataclass
class Stats:
    launch_attempts: int = 0
    capacity_errors: int = 0
    launch_failures: int = 0
    reclaims: int = 0
    fairness_drains: int = 0
    idempotent_replays: int = 0
    orphans_terminated: int = 0
    jobs_requeued: int = 0
    runtime_kills: int = 0
