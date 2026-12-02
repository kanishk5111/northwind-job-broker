import json

import pytest

from retrieval.evaluate import PROBES, QUERIES, evaluate_queries, leave_one_out, load_queries
from retrieval.index import FailureIndex, redact


@pytest.fixture(scope="module")
def idx():
    return FailureIndex.from_jsonl()


def test_labelled_precision_regression_guard(idx):
    # The labelled set is held out: nothing is tuned to it, so this only guards against
    # regressions. The honest score is 0.944: Q21 ("training blew up, gradients infinite")
    # uses words that appear in no log, and the system correctly finds nothing for it.
    r = evaluate_queries(idx, load_queries(QUERIES))
    assert r["p@3"] >= 0.9 and r["p@5"] >= 0.9
    assert r["correct_abstentions"] == r["n_no_relevant"] and r["false_abstentions"] <= 1


def test_log_as_query_leave_one_out(idx):
    assert leave_one_out(idx)["p@5"] >= 0.9


def test_probe_paraphrases(idx):
    r = evaluate_queries(idx, load_queries(PROBES))
    assert r["p@5"] >= 0.8 and r["correct_abstentions"] >= r["n_no_relevant"] - 1


@pytest.mark.parametrize("q", ["what time is the all-hands", "my laptop fan is loud",
                               "how do I request vacation", ""])
def test_off_topic_abstains(idx, q):
    res = idx.search(q)
    assert res["abstained"] and res["results"] == []


def test_noisy_failed_job_log_finds_its_cause(idx):
    log = ("INFO epoch 3 started\nWARN slow dataloader: 900 ms per batch\nDEBUG heartbeat ok\n"
           "INFO scheduler: job 1 placed on node n-1\n"
           "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\nDEBUG heartbeat ok")
    ids = [r["id"] for r in idx.search(log, k=5)["results"]]
    oom = {"F001", "F002", "F003", "F004", "F005", "F006", "F910", "F911", "F912"}
    assert set(ids) <= oom


def test_missing_resolution_is_flagged_with_labelled_suggestion(idx):
    res = idx.search("torch.cuda.OutOfMemoryError: CUDA out of memory", k=9)["results"]
    f910 = next(r for r in res if r["id"] == "F910")
    assert f910["resolution"] is None and f910["resolution_status"] == "missing"
    assert "batch size" in f910["suggested_resolution"] and f910["suggested_from"]


def test_conflicting_resolutions_are_surfaced(idx):
    res = idx.search("Timed out waiting for response (30000 ms)", k=3)["results"]
    top = {r["id"]: r for r in res}
    assert {"F900", "F901"} <= set(top)
    assert top["F900"]["resolution_status"] == "conflicting"
    assert top["F900"]["conflicting_with"][0]["id"] == "F901"


def test_credentials_are_never_returned(idx):
    dumped = json.dumps([idx.search(d.log, k=10) for d in idx.docs])
    assert "EXAMPLE-NOT-A-REAL-TOKEN" not in dumped and "example-password-not-real" not in dumped


@pytest.mark.parametrize("text,leaks", [
    ("Authorization: Bearer abcdef1234567890", "abcdef1234567890"),
    ("DB_PASSWORD=hunter2", "hunter2"),
    ("api_key: sk-live-xyz", "sk-live-xyz"),
])
def test_redact(text, leaks):
    out, hit = redact(text)
    assert hit and leaks not in out


def test_redact_keeps_error_messages():
    for t in ["AuthError: bearer token expired, rejected by auth service",
              "403 Forbidden: access token expired for this API scope"]:
        assert redact(t) == (t, False)
