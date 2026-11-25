"""Cost report per team for a time window.

Ledger entries spread their cost evenly over [start, end), so an entry crossing a
window edge is pro-rated. Instant charges (the 10-minute minimum top-up) count in
the window containing them. Live nodes add a provisional entry up to "now".
"""

from __future__ import annotations

from typing import Iterable, Optional

from .models import LedgerEntry

PLATFORM = "(platform overhead)"


def _fraction_in(e: LedgerEntry, start: float, end: float) -> float:
    if e.end <= e.start:  # instant charge
        return 1.0 if start <= e.start < end else 0.0
    return max(0.0, min(e.end, end) - max(e.start, start)) / (e.end - e.start)


def cost_report(entries: Iterable[LedgerEntry], start: float, end: float) -> dict:
    teams: dict[str, dict] = {}
    for e in entries:
        f = _fraction_in(e, start, end)
        if f <= 0:
            continue
        row = teams.setdefault(e.team or PLATFORM, {"team": e.team or PLATFORM, "gpu_hours": 0.0,
                                                    "used_cost": 0.0, "idle_cost": 0.0, "overhead_cost": 0.0})
        row["gpu_hours"] += e.gpu_seconds * f / 3600
        row[f"{e.kind}_cost"] += e.cost * f
    rows = []
    for row in teams.values():
        row["total_cost"] = row["used_cost"] + row["idle_cost"] + row["overhead_cost"]
        rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    rows.sort(key=lambda r: (r["team"] == PLATFORM, -r["total_cost"]))
    total = sum(r["total_cost"] for r in rows)
    return {
        "window": {"start": start, "end": end},
        "teams": rows,
        "total_cost": round(total, 4),
        "total_gpu_hours": round(sum(r["gpu_hours"] for r in rows), 4),
        "idle_share": round(sum(r["idle_cost"] + r["overhead_cost"] for r in rows) / total, 4) if total else 0.0,
        "attribution": "used = GPUs requested x runtime; idle = free GPUs, boot time and the 10-min minimum "
                       "on a team's node, charged to that team; overhead = failed launches and orphaned "
                       "nodes, charged to the platform.",
    }


def report_for(broker, start: Optional[float] = None, end: Optional[float] = None) -> dict:
    now = broker.clock.now()
    entries = list(broker.ledger) + broker.provisional_entries()
    if start is None:
        start = min((e.start for e in entries), default=now)
    end = now if end is None else min(end, now)
    # A window reaching "now" must include charges booked at exactly now.
    report = cost_report(entries, start, float("inf") if end >= now else end)
    report["window"] = {"start": start, "end": end}
    return report
