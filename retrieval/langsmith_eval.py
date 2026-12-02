"""Log the failure-search evaluation to LangSmith (optional).

    set LANGSMITH_API_KEY=...                          (Windows; `export` on macOS/Linux)
    python -m retrieval.langsmith_eval                 # upload dataset once, run an experiment
    python -m retrieval.langsmith_eval --dry-run       # same scoring, locally, no upload

What it does:
* Creates the dataset "northwind-failure-search-01c" from the 24 labelled questions
  (only if it does not exist yet, so reruns never duplicate examples).
* Runs the current search over every question as one LangSmith experiment.
* Per question it records p_at_3 / p_at_5 (questions with relevant logs) or
  correct_no_answer (questions where nothing is relevant).
* Experiment-level summary scores match the brief: P@3 and P@5 averaged over the
  questions that have relevant logs, plus how many no-answer questions got nothing.

01c is the held-out test set: look at the scores, do not tune against them.
Nothing here is needed to run the broker or the tests.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess

from .evaluate import QUERIES, load_queries, precision_at
from .index import ROOT, FailureIndex

DATASET = "northwind-failure-search-01c"
_index = FailureIndex.from_jsonl()


def target(inputs: dict) -> dict:
    """The system under test: the same search the API endpoint serves."""
    res = _index.search(inputs["query"], k=5)
    return {"ids": [r["id"] for r in res["results"]], "abstained": res["abstained"],
            "resolutions": [r["resolution"] for r in res["results"]]}


def row_scores(outputs: dict, reference_outputs: dict) -> dict:
    expected = set(reference_outputs["expected_ids"])
    ids = outputs["ids"]
    if expected:
        return {"results": [{"key": "p_at_3", "score": precision_at(ids, expected, 3)},
                            {"key": "p_at_5", "score": precision_at(ids, expected, 5)}]}
    return {"results": [{"key": "correct_no_answer", "score": int(not ids)}]}


def summary_scores(outputs: list[dict], reference_outputs: list[dict]) -> dict:
    p3, p5, no_answer = [], [], []
    for out, ref in zip(outputs, reference_outputs):
        expected = set(ref["expected_ids"])
        if expected:
            p3.append(precision_at(out["ids"], expected, 3))
            p5.append(precision_at(out["ids"], expected, 5))
        else:
            no_answer.append(not out["ids"])
    return {"results": [{"key": "P@3", "score": statistics.mean(p3)},
                        {"key": "P@5", "score": statistics.mean(p5)},
                        {"key": "no_answer_correct_share", "score": sum(no_answer) / len(no_answer)}]}


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="score locally, upload nothing")
    ap.add_argument("--prefix", default="bm25-glossary", help="experiment name prefix in LangSmith")
    args = ap.parse_args()

    queries = load_queries(QUERIES)
    if args.dry_run:
        outs = [target({"query": q["query"]}) for q in queries]
        refs = [{"expected_ids": q["expected_ids"]} for q in queries]
        for r in summary_scores(outs, refs)["results"]:
            print(f"{r['key']}: {r['score']:.3f}")
        return

    if not (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")):
        raise SystemExit("Set LANGSMITH_API_KEY first (or use --dry-run).")
    from langsmith import Client
    from langsmith.evaluation import evaluate

    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        ds = client.create_dataset(DATASET, description="Northwind take-home: 24 labelled failure-search "
                                                        "questions (01c). Held-out test set.")
        client.create_examples(dataset_id=ds.id, examples=[
            {"inputs": {"qid": q["qid"], "query": q["query"]}, "outputs": {"expected_ids": q["expected_ids"]}}
            for q in queries])
        print(f"created dataset {DATASET} with {len(queries)} examples")

    results = evaluate(target, data=DATASET, evaluators=[row_scores], summary_evaluators=[summary_scores],
                       experiment_prefix=args.prefix, metadata={"git_commit": _git_commit()},
                       description="BM25 + glossary + cause grouping + abstention")
    print(f"experiment: {results.experiment_name}")


if __name__ == "__main__":
    main()
