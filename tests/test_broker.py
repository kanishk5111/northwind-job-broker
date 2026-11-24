import pytest

from broker import provider as prov
from broker.costs import report_for
from broker.engine import Conflict, ValidationError
from broker.models import CANCELLED, DRAINING, FAILED, QUEUED, RUNNING, SUCCEEDED

MIN = 60


def ledger_total(b):
    return sum(e.cost for e in b.ledger)


# ---------------------------------------------------------------- 1. submit
def test_submit_returns_id_and_is_idempotent(env):
    b = env.broker
    j1, created1 = b.submit("vision", 1, 30, "normal", idempotency_key="abc")
    j2, created2 = b.submit("vision", 1, 30, "normal", idempotency_key="abc")
    assert created1 and not created2 and j1.id == j2.id
    assert len(b.jobs) == 1


def test_idempotency_key_reused_with_different_body_is_rejected(env):
    env.broker.submit("vision", 1, 30, "normal", idempotency_key="abc")
    with pytest.raises(Conflict):
        env.broker.submit("vision", 2, 30, "normal", idempotency_key="abc")


def test_idempotency_keys_are_scoped_per_team(env):
    a, _ = env.broker.submit("vision", 1, 30, idempotency_key="k")
    b, created = env.broker.submit("nlp", 1, 30, idempotency_key="k")
    assert created and a.id != b.id


@pytest.mark.parametrize("gpus", [0, 3, 16])
def test_invalid_gpu_counts_rejected(env, gpus):
    with pytest.raises(ValidationError):
        env.broker.submit("vision", gpus, 30)


# ------------------------------------------------------------ 2. scheduling
def test_job_waits_for_boot_then_runs(env):
    b = env.broker
    j, _ = b.submit("vision", 1, 30, sim_runtime_s=30 * MIN)
    assert j.state == QUEUED and j.node_id is not None  # reserved on a booting node
    b.advance(9 * MIN)
    assert j.state == RUNNING and 4 * MIN <= j.wait_s <= 8 * MIN


def test_same_team_shares_node_other_team_does_not(env):
    b = env.broker
    a1, _ = b.submit("vision", 2, 30)
    a2, _ = b.submit("vision", 2, 30)
    c, _ = b.submit("nlp", 1, 30)
    b.advance(10 * MIN)
    assert a1.node_id == a2.node_id  # backlog of 4 GPUs -> one gpu-m
    assert c.node_id != a1.node_id  # isolation
    assert b.nodes[a1.node_id].node_type == "gpu-m"


def test_isolation_can_be_disabled_for_comparison(make_env):
    b = make_env(team_isolation=False).broker
    a, _ = b.submit("vision", 2, 30)
    b.advance(10 * MIN)
    c, _ = b.submit("nlp", 1, 30)
    b.advance(1)
    # The 2-GPU job got a gpu-m (smallest type with >= 2 GPUs); without isolation nlp fills the hole.
    assert b.nodes[a.node_id].node_type == "gpu-m" and c.node_id == a.node_id


def test_capacity_outage_keeps_jobs_queued_and_recovers(env):
    b, p = env.broker, env.provider
    for t in prov.NODE_TYPES:
        p.forced_outage_until[t] = 30 * MIN
    j, _ = b.submit("vision", 1, 30, sim_runtime_s=10 * MIN)
    assert j.state == QUEUED and j.node_id is None and b.stats.capacity_errors == 3
    b.advance(29 * MIN)
    assert j.state == QUEUED  # still waiting, with back-off, nothing crashed
    b.run_until_quiet()
    assert j.state == SUCCEEDED and j.started_at > 30 * MIN
    assert b.stats.capacity_errors < 3 * 6  # back-off, not a retry storm


def test_falls_back_to_another_node_type_during_outage(env):
    b, p = env.broker, env.provider
    p.forced_outage_until["gpu-s"] = 60 * MIN
    j, _ = b.submit("vision", 1, 30)
    assert b.nodes[j.node_id].node_type == "gpu-m"


def test_launch_that_never_becomes_ready_is_retried(env, monkeypatch):
    b = env.broker
    monkeypatch.setattr(prov, "LAUNCH_FAILURE_RATE", 1.0)
    j, _ = b.submit("vision", 1, 30, sim_runtime_s=5 * MIN)
    first = j.node_id
    monkeypatch.setattr(prov, "LAUNCH_FAILURE_RATE", 0.0)
    b.advance(15 * MIN)  # provider reports the failure; the job is re-placed
    assert b.nodes[first].state == "launch_failed"
    assert j.node_id != first and b.stats.launch_failures == 1
    b.run_until_quiet()
    assert j.state == SUCCEEDED
    rep = report_for(b)
    platform = [r for r in rep["teams"] if r["team"] == "(platform overhead)"][0]
    assert platform["overhead_cost"] == pytest.approx(15 / 60 * 1.0, rel=1e-6)


def test_never_more_than_max_nodes(make_env):
    b = make_env(max_nodes=3).broker
    for team in ["a", "b", "c", "d", "e"]:
        b.submit(team, 8, 60, sim_runtime_s=60 * MIN)
    assert len(b.active_nodes()) == 3
    b.run_until_quiet()
    assert all(j.state == SUCCEEDED for j in b.jobs.values())


# ------------------------------------------------------------- 3. idle reaper
def test_idle_node_reaped_after_n_minutes(make_env):
    b = make_env(idle_reap_minutes=15).broker
    j, _ = b.submit("vision", 1, 30, sim_runtime_s=30 * MIN)
    node = j.node_id
    b.advance(10 * MIN)
    end = j.last_started_at + 30 * MIN
    b.advance_to(end + 14 * MIN)
    assert b.nodes[node].state == "ready"
    b.advance(2 * MIN)
    assert b.nodes[node].state == "terminated"
    assert b.nodes[node].ended_at == pytest.approx(end + 15 * MIN)


def test_reaper_never_kills_before_minimum_billing(make_env):
    b = make_env(idle_reap_minutes=0).broker
    j, _ = b.submit("vision", 1, 1, sim_runtime_s=1 * MIN)
    node = b.nodes[j.node_id]
    b.run_until_quiet()
    assert node.ended_at - node.launched_at == pytest.approx(prov.MIN_BILLED_SECONDS)


def test_idle_node_is_reused_by_another_team(env):
    b = env.broker
    a, _ = b.submit("vision", 1, 30, sim_runtime_s=5 * MIN)
    node = a.node_id
    b.advance(15 * MIN)
    assert a.state == SUCCEEDED and b.nodes[node].state == "ready"  # idle, not yet reaped
    c, _ = b.submit("nlp", 1, 30)
    # Isolation is about running at the same time; sequential reuse is allowed (see DESIGN.md).
    assert c.state == RUNNING and c.node_id == node


# ---------------------------------------------------------------- 4. lifecycle
def test_cancel_queued_and_running(env):
    b = env.broker
    q, _ = b.submit("vision", 1, 30)
    b.cancel(q.id)
    assert q.state == CANCELLED and q.node_id is None
    r, _ = b.submit("vision", 1, 30)
    b.advance(10 * MIN)
    assert r.state == RUNNING
    b.cancel(r.id)
    assert r.state == CANCELLED
    with pytest.raises(Conflict):
        b.cancel(r.id)


def test_complete_reported_by_caller(env):
    b = env.broker
    j, _ = b.submit("vision", 1, 30)  # no simulated runtime: runs until reported
    b.advance(10 * MIN)
    b.complete(j.id, "failed")
    assert j.state == FAILED
    with pytest.raises(Conflict):
        b.complete(j.id, "succeeded")


def test_max_runtime_guard(make_env):
    b = make_env(max_runtime_factor=2).broker
    j, _ = b.submit("speech", 1, 60, sim_runtime_s=48 * 60 * MIN)
    b.run_until_quiet()
    assert j.state == FAILED and j.end_reason == "exceeded_max_runtime"
    assert j.ended_at - j.last_started_at == pytest.approx(120 * MIN)


# --------------------------------------------------------------- 5. fairness
def _burst_then_small_team(policy):
    from tests.conftest import Env
    e = Env(max_nodes=2, policy=policy)
    b = e.broker
    for _ in range(64):  # vision floods the queue with 1-GPU jobs
        b.submit("vision", 1, 30, sim_runtime_s=30 * MIN)
    b.advance(10 * MIN)
    late, _ = b.submit("nlp", 1, 30, sim_runtime_s=30 * MIN)
    b.run_until_quiet()
    return late.wait_s


def test_fair_policy_bounds_wait_of_small_team_during_burst():
    fair, fifo = _burst_then_small_team("fair"), _burst_then_small_team("fifo")
    assert fair < fifo
    assert fair <= 50 * MIN  # one drain of a 30-minute node plus a boot


def test_high_priority_jumps_queue(make_env):
    b = make_env(max_nodes=1).broker
    first, _ = b.submit("vision", 8, 30, sim_runtime_s=30 * MIN)
    low, _ = b.submit("vision", 8, 30, "low", sim_runtime_s=30 * MIN)
    high, _ = b.submit("vision", 8, 30, "high", sim_runtime_s=30 * MIN)
    b.run_until_quiet()
    assert high.started_at < low.started_at


# --------------------------------------------------------- 6. cost reporting
def test_ledger_reconciles_with_provider_bill(make_env):
    b = make_env(seed=7, outages=True).broker
    for i in range(40):
        b.submit(["a", "b", "c"][i % 3], [1, 2, 4, 8][i % 4], 30, sim_runtime_s=(10 + i) * MIN)
        b.advance(3 * MIN)
    b.run_until_quiet()
    assert ledger_total(b) == pytest.approx(env_total := b.provider.total_cost(), rel=1e-9)
    assert report_for(b)["total_cost"] == pytest.approx(env_total, abs=1e-3)


def test_gpu_hours_and_idle_attribution(env):
    b = env.broker
    j, _ = b.submit("vision", 1, 60, sim_runtime_s=60 * MIN)
    b.run_until_quiet()
    row = [r for r in report_for(b)["teams"] if r["team"] == "vision"][0]
    assert row["gpu_hours"] == pytest.approx(1.0)
    assert row["used_cost"] == pytest.approx(1.0)  # gpu-s, 1/h
    # boot + 10 min idle tail before reaping are vision's, too
    assert row["waste_cost"] > 0 and row["total_cost"] == pytest.approx(b.provider.total_cost(), abs=1e-3)


def test_cost_window_prorates(env):
    b = env.broker
    b.submit("vision", 1, 60, sim_runtime_s=60 * MIN)
    b.run_until_quiet()
    whole = report_for(b)["total_cost"]
    first_half = report_for(b, 0, 40 * MIN)["total_cost"]
    second_half = report_for(b, 40 * MIN, None)["total_cost"]
    assert first_half + second_half == pytest.approx(whole, abs=1e-3)
    assert 0 < first_half < whole


# ------------------------------------------------------- 7. restart safety
def test_restart_preserves_jobs_nodes_costs_and_time(make_env):
    e = make_env(file_backed=True)
    b = e.broker
    jobs = [b.submit("vision", 1, 30, sim_runtime_s=30 * MIN, idempotency_key=f"k{i}")[0] for i in range(3)]
    b.submit("nlp", 4, 60, sim_runtime_s=60 * MIN)
    b.advance(20 * MIN)
    before = {j.id: (j.state, j.node_id) for j in b.jobs.values()}
    nodes_before = {n.id: n.state for n in b.nodes.values()}
    cost_before = ledger_total(b)
    t = e.clock.now()

    b = e.restart()
    assert e.clock.now() == t
    assert {j.id: (j.state, j.node_id) for j in b.jobs.values()} == before
    assert {n.id: n.state for n in b.nodes.values()} == nodes_before
    assert ledger_total(b) == pytest.approx(cost_before)
    again, created = b.submit("vision", 1, 30, idempotency_key="k0")
    assert not created and again.id == jobs[0].id  # idempotency survives restart
    b.run_until_quiet()
    assert all(j.state == SUCCEEDED for j in b.jobs.values())
    assert ledger_total(b) == pytest.approx(b.provider.total_cost(), rel=1e-9)


def test_restart_terminates_orphaned_provider_nodes(make_env):
    e = make_env(file_backed=True)
    # simulate a crash right after launch_node() but before the broker recorded it
    orphan = e.provider.launch_node("gpu-l")
    e.clock.set(5 * MIN)
    b = e.restart()
    assert e.provider.describe_node(orphan)["state"] == "terminated"
    assert b.stats.orphans_terminated == 1
    assert ledger_total(b) == pytest.approx(e.provider.total_cost(), rel=1e-9)


# ----------------------------------------------------- interruptible nodes
def test_reclaimed_interruptible_node_requeues_jobs(make_env, monkeypatch):
    monkeypatch.setattr(prov, "RECLAIM_HAZARD_PER_HOUR", 50.0)  # reclaim almost at once
    b = make_env(interruptible_for=("low",)).broker
    low, _ = b.submit("vision", 1, 30, "low", sim_runtime_s=30 * MIN)
    normal, _ = b.submit("vision", 1, 30, "normal", sim_runtime_s=30 * MIN)
    assert b.nodes[low.node_id].interruptible and not b.nodes[normal.node_id].interruptible
    monkeypatch.setattr(prov, "RECLAIM_HAZARD_PER_HOUR", 1e-9)  # later launches are stable
    b.run_until_quiet()
    assert low.state == SUCCEEDED and low.attempts >= 2 and b.stats.reclaims >= 1
    assert ledger_total(b) == pytest.approx(b.provider.total_cost(), rel=1e-9)


def test_reclaim_notice_stops_new_placements(make_env, monkeypatch):
    monkeypatch.setattr(prov, "RECLAIM_HAZARD_PER_HOUR", 2.0)
    b = make_env(interruptible_for=("low",)).broker
    j, _ = b.submit("vision", 1, 600, "low", sim_runtime_s=600 * MIN)
    node = b.nodes[j.node_id]
    notice = b.provider.describe_node(node.id)["reclaim_notice_at"]
    b.advance_to(notice + 1)
    assert node.state == DRAINING
    k, _ = b.submit("vision", 1, 30, "low")
    assert k.node_id != node.id
