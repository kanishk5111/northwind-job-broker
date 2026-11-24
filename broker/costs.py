"""Cost report per team for a time window.

Ledger entries spread cost evenly over [start, end), so an entry that crosses a
window edge is pro-rated. Instant charges (the 10-minute minimum top-up) count
in the window that contains their timestamp. Live nodes add a provisional entry
up to "now", so a report on a running system includes cost not yet booked.
"""

from __future__ import annotations

from typing import Iterable, Optional

from .models import LedgerEntry

PLATFORM = "(platform overhead)"
WASTE_KINDS = ("idle", "boot", "min_bill")


def _clip(e: LedgerEntry, start: float, end: float) -> float:
    """Fraction of an entry that falls in [start, end)."""
    if e.end <= e.start:  # instant charge
        return 1.0 if start <= e.start < end else 0.0
    overlap = min(e.end, end) - max(e.start, start)
    return max(0.0, overlap) / (e.end - e.start)


def cost_report(entries: Iterable[LedgerEntry], start: float, end: float) -> dict:
    teams: dict[str, dict] = {}
    for e in entries:
        f = _clip(e, start, end)
        if f <= 0:
            continue
        name = e.team or PLATFORM
        row = teams.setdefault(name, {"team": name, "gpu_hours": 0.0, "used_cost": 0.0,
                                      "idle_cost": 0.0, "boot_cost": 0.0, "min_bill_cost": 0.0,
                                      "overhead_cost": 0.0})
        row["gpu_hours"] += e.gpu_seconds * f / 3600
        key = {"used": "used_cost", "idle": "idle_cost", "boot": "boot_cost",
               "min_bill": "min_bill_cost", "overhead": "overhead_cost"}[e.kind]
        row[key] += e.cost * f
    rows = []
    for row in teams.values():
        row["waste_cost"] = sum(row[f"{k}_cost"] for k in WASTE_KINDS)
        row["total_cost"] = row["used_cost"] + row["waste_cost"] + row["overhead_cost"]
        rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    rows.sort(key=lambda r: (r["team"] == PLATFORM, -r["total_cost"]))
    total = sum(r["total_cost"] for r in rows)
    waste = sum(r["waste_cost"] + r["overhead_cost"] for r in rows)
    return {
        "window": {"start": start, "end": end},
        "teams": rows,
        "total_cost": round(total, 4),
        "total_gpu_hours": round(sum(r["gpu_hours"] for r in rows), 4),
        "idle_share": round(waste / total, 4) if total else 0.0,
        "attribution": ("used = requested GPUs x runtime at node per-GPU price; waste = idle GPUs on the "
                        "team's node + boot time + 10-min minimum top-up, charged to the team that "
                        "caused it; overhead = failed launches and orphans, charged to the platform."),
    }


def report_for(broker, start: Optional[float] = None, end: Optional[float] = None) -> dict:
    now = broker.clock.now()
    entries = list(broker.ledger) + broker.provisional_entries()
    if start is None:
        start = min((e.start for e in entries), default=now)
    end = now if end is None else min(end, now)
    # A window that reaches "now" must include charges booked at exactly now
    # (e.g. a node terminated this instant), so its edge is open-ended.
    clip_end = float("inf") if end >= now else end
    report = cost_report(entries, start, clip_end)
    report["window"] = {"start": start, "end": end}
    return report
