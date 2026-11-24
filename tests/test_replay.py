import pytest

from broker.models import BrokerConfig
from broker.replay import load_trace, run


@pytest.fixture(scope="module")
def trace():
    return load_trace()


def test_trace_cleaning(trace):
    rows, issues = trace
    assert issues["rows_in_file"] == 494
    assert issues["duplicates_dropped"] == 13
    assert [g for _, _, g in issues["invalid_gpus_rejected"]] == [3, 16]
    assert issues["non_utc_offsets"] == 15
    assert len(rows) == 479
    assert all(a.submitted_at <= b.submitted_at for a, b in zip(rows, rows[1:]))


def test_full_replay_invariants(trace):
    rows, _ = trace
    res = run(rows, BrokerConfig(), seed=1)
    assert res["max_alive_nodes"] <= 10
    assert res["cost"]["total_cost"] == pytest.approx(res["provider_bill"], abs=0.01)
    assert res["waits"]["ALL"]["n"] == len(rows)
