"""Replay data/01a_trace.csv through the broker and compare policies.

    python -m broker.replay                 # writes reports/replay_results.md
    python -m broker.replay --seeds 1 2 3   # choose provider seeds

Data cleaning (the trace is deliberately imperfect):
* Timestamps carry mixed UTC offsets (Z, +01:00, -07:00). All are converted to
  UTC, then rows are sorted, because the file is not in time order once
  normalised.
* Exact duplicate rows (same second, team, shape and outcome) are treated as
  client double-submits and dropped. That is what an idempotency key would have
  prevented. The count is reported.
* GPU counts outside {1, 2, 4, 8} (one 3, one 16) are rejected, as the API would
  reject them (HTTP 422). They are listed, not silently rounded.
* Runaway jobs (actual >= 10x estimate, e.g. an 8-GPU job estimated at 1h that
  ran 48h) are kept as given, because the brief says actual_minutes is when the
  job ends. They are flagged, and one variant shows the effect of a runtime
  guard.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .clock import SimClock
from .costs import report_for
from .engine import Broker
from .models import TERMINAL, VALID_GPUS, BrokerConfig
from .provider import FakeProvider
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data" / "01a_trace.csv"


@dataclass
class TraceRow:
    line: int
    submitted_at: float
    team: str
    gpus: int
    estimated_minutes: float
    actual_minutes: float
    priority: str
    outcome: str


def parse_ts(s: str) -> float:
    dt = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:  # not seen in the data; the brief says UTC unless stated
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_trace(path: Path = TRACE) -> tuple[list[TraceRow], dict]:
    issues = {"rows_in_file": 0, "non_utc_offsets": 0, "duplicates_dropped": 0,
              "invalid_gpus_rejected": [], "unparseable": [], "runaway_jobs": []}
    rows: list[TraceRow] = []
    seen: set[tuple] = set()
    with open(path, newline="", encoding="utf-8") as f:
        for line, r in enumerate(csv.DictReader(f), start=2):
            issues["rows_in_file"] += 1
            raw = tuple((k, (v or "").strip()) for k, v in r.items())
            if raw in seen:
                issues["duplicates_dropped"] += 1
                continue
            seen.add(raw)
            try:
                ts = r["submitted_at"].strip()
                if not ts.endswith("Z"):
                    issues["non_utc_offsets"] += 1
                row = TraceRow(line, parse_ts(ts), r["team"].strip(), int(r["gpus"]),
                               float(r["estimated_minutes"]), float(r["actual_minutes"]),
                               r["priority"].strip(), r["outcome"].strip())
            except (ValueError, KeyError, AttributeError) as e:
                issues["unparseable"].append((line, str(e)))
                continue
            if row.gpus not in VALID_GPUS:
                issues["invalid_gpus_rejected"].append((line, row.team, row.gpus))
                continue
            if row.actual_minutes >= 10 * row.estimated_minutes and row.actual_minutes > 120:
                issues["runaway_jobs"].append((line, row.team, row.gpus, row.estimated_minutes,
                                               row.actual_minutes))
            rows.append(row)
    rows.sort(key=lambda x: (x.submitted_at, x.line))
    issues["rows_replayed"] = len(rows)
    return rows, issues


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def run(rows: list[TraceRow], cfg: BrokerConfig, seed: int = 1, outages: bool = True) -> dict:
    clock = SimClock(rows[0].submitted_at)
    provider = FakeProvider(clock, ":memory:", seed=seed, capacity_outages=outages)
    broker = Broker(cfg, Store(":memory:"), provider, clock)
    max_alive = 0
    for r in rows:
        broker.advance_to(r.submitted_at)
        broker.submit(r.team, r.gpus, r.estimated_minutes, r.priority,
                      sim_runtime_s=r.actual_minutes * 60, sim_outcome=r.outcome)
        max_alive = max(max_alive, len(broker.active_nodes()))
    broker.run_until_quiet()
    assert all(j.state in TERMINAL for j in broker.jobs.values()), "replay left jobs unfinished"

    by_team: dict[str, list[float]] = {}
    for j in broker.jobs.values():
        if j.wait_s is not None:
            by_team.setdefault(j.team, []).append(j.wait_s / 60)
    all_waits = [w for ws in by_team.values() for w in ws]
    waits = {}
    for team, ws in sorted(by_team.items()) + [("ALL", all_waits)]:
        waits[team] = {"n": len(ws), "p50": percentile(ws, 50), "p90": percentile(ws, 90),
                       "p99": percentile(ws, 99), "max": max(ws),
                       "within_10min": sum(w <= 10 for w in ws) / len(ws)}
    report = report_for(broker)
    return {"waits": waits, "cost": report, "provider_bill": provider.total_cost(),
            "stats": broker.stats, "max_alive_nodes": max_alive,
            "nodes_launched": len(broker.nodes)}


VARIANTS = {
    "fair (default)": BrokerConfig(),
    "fifo (alternative)": BrokerConfig(policy="fifo"),
    "fair + interruptible for low": BrokerConfig(interruptible_for=("low",)),
    "fair + runtime guard 4x": BrokerConfig(max_runtime_factor=4.0),
    "fair, no isolation (NOT allowed; prices the security rule)": BrokerConfig(team_isolation=False),
}
REAPER_SWEEP = [0, 5, 10, 20, 30]


def _fmt_waits(res: dict) -> list[str]:
    out = ["| team | jobs | p50 wait (min) | p90 | p99 | max | started <= 10 min |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for team, w in res["waits"].items():
        out.append(f"| {team} | {w['n']} | {w['p50']:.1f} | {w['p90']:.1f} | {w['p99']:.1f} | "
                   f"{w['max']:.1f} | {w['within_10min']:.0%} |")
    return out


def _fmt_cost(res: dict) -> list[str]:
    out = ["| team | GPU-hours | used | idle+boot+min | overhead | total |", "|---|---:|---:|---:|---:|---:|"]
    for r in res["cost"]["teams"]:
        out.append(f"| {r['team']} | {r['gpu_hours']:.1f} | {r['used_cost']:.2f} | {r['waste_cost']:.2f} | "
                   f"{r['overhead_cost']:.2f} | {r['total_cost']:.2f} |")
    out.append(f"| **total** | {res['cost']['total_gpu_hours']:.1f} | | | | **{res['cost']['total_cost']:.2f}** |")
    return out


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=Path, default=TRACE)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "replay_results.md")
    args = ap.parse_args(argv)

    rows, issues = load_trace(args.trace)
    md = ["# Trace replay results", "",
          f"Generated by `python -m broker.replay` with provider seeds {args.seeds}. "
          "Detailed tables use the first seed; the summary averages all seeds.", "",
          "## Data cleaning", "",
          f"- rows in file: {issues['rows_in_file']}; replayed: {issues['rows_replayed']}",
          f"- timestamps with non-UTC offsets converted: {issues['non_utc_offsets']}",
          f"- exact duplicate rows dropped (treated as double-submits): {issues['duplicates_dropped']}",
          f"- rejected for invalid GPU count (line, team, gpus): {issues['invalid_gpus_rejected']}",
          f"- unparseable rows: {issues['unparseable'] or 'none'}",
          f"- runaway jobs kept as given (line, team, gpus, est, actual min): {issues['runaway_jobs']}", ""]

    summary = ["## Policy comparison (mean over seeds; range in brackets)", "",
               "| variant | total cost | idle+overhead share | p50 wait | p90 wait | p99 wait | "
               "worst team p90 | started <= 10 min | capacity errors | fairness drains |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    detail: list[str] = []
    for name, cfg in VARIANTS.items():
        results = [run(rows, cfg, seed) for seed in args.seeds]

        def agg(f):
            vals = [f(r) for r in results]
            return statistics.mean(vals), min(vals), max(vals)

        cost = agg(lambda r: r["cost"]["total_cost"])
        idle = agg(lambda r: r["cost"]["idle_share"])
        p50 = agg(lambda r: r["waits"]["ALL"]["p50"])
        p90 = agg(lambda r: r["waits"]["ALL"]["p90"])
        p99 = agg(lambda r: r["waits"]["ALL"]["p99"])
        worst = agg(lambda r: max(w["p90"] for t, w in r["waits"].items() if t != "ALL"))
        w10 = agg(lambda r: r["waits"]["ALL"]["within_10min"])
        cap = agg(lambda r: r["stats"].capacity_errors)
        drains = agg(lambda r: r["stats"].fairness_drains)
        summary.append(
            f"| {name} | {cost[0]:.0f} [{cost[1]:.0f}-{cost[2]:.0f}] | {idle[0]:.0%} | {p50[0]:.1f} | "
            f"{p90[0]:.1f} | {p99[0]:.1f} [{p99[1]:.0f}-{p99[2]:.0f}] | {worst[0]:.1f} | {w10[0]:.0%} | "
            f"{cap[0]:.0f} | {drains[0]:.0f} |")
        first = results[0]
        for r in results:  # sanity check on every run: the report adds up to the bill
            assert abs(r["cost"]["total_cost"] - r["provider_bill"]) < 0.01, (name, r["provider_bill"])
            assert r["max_alive_nodes"] <= cfg.max_nodes
        detail += [f"### {name} (seed {args.seeds[0]})", "", *_fmt_waits(first), "", *_fmt_cost(first), "",
                   f"Nodes launched: {first['nodes_launched']}; launch attempts {first['stats'].launch_attempts}, "
                   f"capacity errors {first['stats'].capacity_errors}, failed boots "
                   f"{first['stats'].launch_failures}, reclaims {first['stats'].reclaims}, "
                   f"requeued jobs {first['stats'].jobs_requeued}, runtime kills {first['stats'].runtime_kills}.", ""]
        print(summary[-1])

    sweep = ["## Idle-reaper sensitivity (fair policy, mean over seeds)", "",
             "| reap after N min | total cost | idle+overhead share | p90 wait | started <= 10 min |",
             "|---:|---:|---:|---:|---:|"]
    for n in REAPER_SWEEP:
        results = [run(rows, replace(VARIANTS["fair (default)"], idle_reap_minutes=n), s) for s in args.seeds]
        sweep.append(f"| {n} | {statistics.mean(r['cost']['total_cost'] for r in results):.0f} | "
                     f"{statistics.mean(r['cost']['idle_share'] for r in results):.0%} | "
                     f"{statistics.mean(r['waits']['ALL']['p90'] for r in results):.1f} | "
                     f"{statistics.mean(r['waits']['ALL']['within_10min'] for r in results):.0%} |")
        print(sweep[-1])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md + summary + [""] + sweep + ["", "## Details", ""] + detail) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
