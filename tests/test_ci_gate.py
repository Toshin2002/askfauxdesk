"""The CI eval: fixed seeded subset and the regression gate against a baseline."""

from collections import Counter

import pytest

from askfauxdesk.evaluation import (
    EvalQuestion,
    compare_to_baseline,
    gate_markdown,
    select_subset,
)


def q(qid: str, qtype: str) -> EvalQuestion:
    return EvalQuestion(id=qid, question=f"question {qid}", question_type=qtype, source_doc_ids=())


QUESTIONS = [
    *(q(f"S{i:02}", "simple_lookup") for i in range(10)),
    *(q(f"T{i:02}", "table") for i in range(8)),
    *(q(f"U{i}", "unanswerable") for i in range(3)),
    q("R1", "restricted"),
]


def test_subset_is_the_same_every_time_for_a_seed() -> None:
    first = [x.id for x in select_subset(QUESTIONS, 8, seed=42)]
    assert first == [x.id for x in select_subset(QUESTIONS, 8, seed=42)]
    assert first != [x.id for x in select_subset(QUESTIONS, 8, seed=7)]


def test_subset_covers_every_type_before_repeating_one() -> None:
    subset = select_subset(QUESTIONS, 6, seed=1)
    counts = Counter(x.question_type for x in subset)
    assert set(counts) == {"simple_lookup", "table", "unanswerable", "restricted"}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_subset_keeps_eval_set_order_and_handles_edges() -> None:
    subset = select_subset(QUESTIONS, 10, seed=3)
    positions = [QUESTIONS.index(x) for x in subset]
    assert positions == sorted(positions) and len(subset) == 10
    assert select_subset(QUESTIONS, 100, seed=3) == QUESTIONS
    with pytest.raises(ValueError):
        select_subset(QUESTIONS, 0)


BASELINE = {"created": "2026-12-18 12:00", "scores": {"recall": 0.9, "correctness": 0.6}}


@pytest.mark.parametrize(
    ("recall", "correctness", "ok"),
    [
        (0.9, 0.6, (True, True)),  # unchanged
        (1.0, 0.7, (True, True)),  # better
        (0.85, 0.55, (True, True)),  # exactly 5 points down: allowed
        (0.84, 0.6, (False, True)),  # recall 6 points down
        (0.9, 0.5333, (True, False)),  # one of 15 questions flipped: 6.7 points
    ],
)
def test_gate_fails_only_beyond_the_allowed_drop(recall, correctness, ok) -> None:
    rows = compare_to_baseline({"recall": recall, "correctness": correctness}, BASELINE, 5)
    assert tuple(r.ok for r in rows) == ok


def test_gate_markdown_shows_the_result_and_subset() -> None:
    rows = compare_to_baseline({"recall": 0.8, "correctness": 0.6}, BASELINE, 5)
    text = gate_markdown(rows, BASELINE, 5, ["Q01", "Q02"], 42, passed=False)
    assert "**Result:** FAIL" in text
    assert "| recall | 0.900 | 0.800 | -10.0 | ✗ |" in text
    assert "seed 42: Q01, Q02" in text
