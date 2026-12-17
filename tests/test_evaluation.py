"""Tests for retrieval evaluation (recall@k, MRR@k).

A fake search function stands in for the database and model, so these run offline.
"""

import json
from datetime import datetime
from pathlib import Path

import pytest

from askfauxdesk.evaluation import (
    DEFAULT_EVAL_SET,
    EvalQuestion,
    evaluate_retrieval,
    first_relevant_rank,
    load_eval_set,
    reciprocal_rank,
    retrieval_questions,
    save_report,
)
from askfauxdesk.retrieval import SearchResult


def result(doc_id: str, n: int) -> SearchResult:
    return SearchResult(f"{doc_id}-{n}", doc_id, doc_id, [doc_id], "text", score=1 - n / 10)


def question(qid: str, qtype: str, docs: tuple[str, ...]) -> EvalQuestion:
    return EvalQuestion(qid, f"question {qid}", question_type=qtype, source_doc_ids=docs)


# --------------------------------------------------------------------------- metrics


@pytest.mark.parametrize(
    ("retrieved", "expected", "rank", "rr"),
    [
        (["D02", "D05"], ["D02"], 1, 1.0),
        (["D05", "D05", "D09", "D02"], ["D09"], 3, 1 / 3),
        (["D05", "D06"], ["D09"], None, 0.0),
        (["D05", "D03", "D09"], ["D09", "D03"], 2, 0.5),  # several expected: first one counts
    ],
)
def test_first_relevant_rank_and_reciprocal_rank(retrieved, expected, rank, rr) -> None:
    assert first_relevant_rank(retrieved, expected) == rank
    assert reciprocal_rank(rank) == pytest.approx(rr)


def test_unanswerable_and_sourceless_questions_are_skipped() -> None:
    questions = [
        question("Q1", "simple_lookup", ("D02",)),
        question("Q2", "unanswerable", ()),
        question("Q3", "unanswerable", ("D01",)),
        question("Q4", "table", ()),
    ]
    kept, skipped = retrieval_questions(questions)
    assert [q.id for q in kept] == ["Q1"]
    assert [q.id for q in skipped] == ["Q2", "Q3", "Q4"]


def test_report_overall_and_per_type() -> None:
    questions = [
        question("Q1", "table", ("D07",)),  # rank 1
        question("Q2", "table", ("D09",)),  # rank 2
        question("Q3", "multi_doc", ("D03", "D09")),  # miss
        question("Q4", "unanswerable", ()),
    ]
    ranked = {
        "question Q1": ["D07", "D08"],
        "question Q2": ["D08", "D09"],
        "question Q3": ["D01", "D02"],
    }
    calls = []

    def fake_search(text: str, k: int, role: str) -> list[SearchResult]:
        calls.append((text, k))
        return [result(d, i) for i, d in enumerate(ranked[text][:k])]

    report = evaluate_retrieval(questions, fake_search, k=5, config={"embedding_model": "fake"})

    assert calls == [("question Q1", 5), ("question Q2", 5), ("question Q3", 5)]
    assert report.skipped == ["Q4"]
    assert report.overall == {"n": 3, "recall": pytest.approx(2 / 3), "mrr": pytest.approx(0.5)}
    assert report.by_type["table"] == {"n": 2, "recall": 1.0, "mrr": pytest.approx(0.75)}
    assert report.by_type["multi_doc"] == {"n": 1, "recall": 0.0, "mrr": 0.0}
    assert report.config == {"embedding_model": "fake", "k": 5, "rerank": "off"}
    miss = report.questions[2]
    assert (miss.hit, miss.first_relevant_rank, miss.reciprocal_rank) == (False, None, 0.0)
    assert [r["doc_id"] for r in miss.retrieved] == ["D01", "D02"]


def test_save_report_writes_timestamped_json(tmp_path: Path) -> None:
    report = evaluate_retrieval(
        [question("Q1", "table", ("D07",))], lambda text, k, role: [result("D07", 0)], k=5
    )
    path = save_report(report, tmp_path / "results", now=datetime(2026, 12, 17, 9, 30, 5))

    assert path.name == "retrieval_20261217-093005.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["created_at"] == "2026-12-17T09:30:05"
    assert saved["overall"]["recall"] == 1.0
    assert saved["questions"][0]["id"] == "Q1"
    assert saved["questions"][0]["first_relevant_rank"] == 1


# --------------------------------------------------------------------------- real eval set


def test_real_eval_set_has_40_retrieval_questions() -> None:
    questions = load_eval_set(DEFAULT_EVAL_SET)
    kept, skipped = retrieval_questions(questions)
    assert len(questions) == 43
    assert len(kept) == 40
    assert {q.question_type for q in skipped} == {"unanswerable"}
