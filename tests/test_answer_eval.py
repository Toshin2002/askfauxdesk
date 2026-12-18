"""Tests for answer evaluation: judge parsing, scoring rules, the LLM cache and the report.

Fake LLMs stand in for Groq, so nothing here touches the network.
"""

import json
from datetime import datetime
from pathlib import Path

import pytest

from askfauxdesk.evaluation import (
    CachedChatModel,
    EvalQuestion,
    JudgeError,
    LLMCache,
    evaluate_answers,
    parse_verdict,
    save_answer_report,
    score_answer,
)
from askfauxdesk.generation import IDK_ANSWER, LLMError, LLMRateLimitError
from askfauxdesk.retrieval import SearchResult

CHUNK = SearchResult(
    "c1", "D09", "Refund Policy (v2)", ["Refund Policy (v2)"], "Refunds within 30 days.", 0.7
)
ANSWERABLE = EvalQuestion(
    "Q01", "Refund window?", "simple_lookup", ("D09",), expected_answer="30 days"
)
UNANSWERABLE = EvalQuestion("Q40", "Who is the CEO?", "unanswerable", ())


class FakeLLM:
    """Replies from a list (or one fixed reply); records every prompt it gets."""

    def __init__(self, *replies: str, model: str = "fake-model") -> None:
        self.replies = list(replies)
        self.model = model
        self.provider = "fake"
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def verdict_json(correct: int, faithful: int, reason: str = "ok") -> str:
    return json.dumps({"correct": correct, "faithful": faithful, "reason": reason})


# --------------------------------------------------------------------------- judge parsing


def test_parse_verdict_accepts_json_with_surrounding_text() -> None:
    reply = 'Here you go:\n{"correct": 1, "faithful": "0", "reason": "  Adds a\\nfact. "}'
    verdict = parse_verdict(reply)
    assert (verdict.correct, verdict.faithful, verdict.reason) == (1, 0, "Adds a fact.")


@pytest.mark.parametrize(
    "reply",
    [
        "I think it is correct.",  # no JSON
        '{"correct": 1, "faithful": 1',  # broken JSON
        '{"correct": 2, "faithful": 1, "reason": "x"}',  # not 0/1
        '{"correct": 1, "faithful": 1, "reason": ""}',  # no reason
    ],
)
def test_parse_verdict_rejects_bad_replies(reply: str) -> None:
    with pytest.raises(JudgeError):
        parse_verdict(reply)


# --------------------------------------------------------------------------- scoring rules


def test_unanswerable_and_idk_is_correct_without_judge() -> None:
    judge = FakeLLM("should not be called")
    assert score_answer(UNANSWERABLE, IDK_ANSWER, [], judge)[:2] == (1, 1)
    assert judge.prompts == []


def test_answerable_but_idk_is_wrong_but_faithful_without_judge() -> None:
    judge = FakeLLM("should not be called")
    correct, faithful, _, scored_by = score_answer(ANSWERABLE, IDK_ANSWER, [CHUNK], judge)
    assert (correct, faithful, scored_by) == (0, 1, "rule")
    assert judge.prompts == []


def test_unanswerable_but_answered_is_wrong_and_judged_for_faithfulness() -> None:
    judge = FakeLLM(verdict_json(1, 0, "Not in the chunks."))
    correct, faithful, reason, scored_by = score_answer(UNANSWERABLE, "Jane Doe.", [CHUNK], judge)
    assert (correct, faithful, scored_by) == (0, 0, "rule+judge")
    assert "Not in the chunks." in reason


def test_judge_sees_question_expected_answer_chunks_and_answer() -> None:
    judge = FakeLLM(verdict_json(1, 1))
    score_answer(ANSWERABLE, "Within 30 days [D09].", [CHUNK], judge)
    system, user = judge.prompts[0]
    assert "strict grader" in system
    for part in ("Refund window?", "30 days", "Refunds within 30 days.", "Within 30 days [D09]."):
        assert part in user


# --------------------------------------------------------------------------- cache


def test_cache_hit_skips_the_llm_and_survives_reload(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    llm = FakeLLM("reply")
    first = CachedChatModel(llm, LLMCache(path))
    assert first.complete("sys", "user") == "reply"
    assert first.complete("sys", "user") == "reply"
    assert (first.calls, first.hits, len(llm.prompts)) == (1, 1, 1)

    again = CachedChatModel(llm, LLMCache(path))  # a new run reads the saved file
    assert again.complete("sys", "user") == "reply"
    assert (again.calls, again.hits) == (0, 1)


def test_cache_misses_when_prompt_or_model_changes(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "cache.json")
    CachedChatModel(FakeLLM("a"), cache).complete("sys", "user")

    changed_prompt = CachedChatModel(FakeLLM("b"), cache)
    assert changed_prompt.complete("sys", "user, different chunks") == "b"
    other_model = CachedChatModel(FakeLLM("c", model="other-model"), cache)
    assert other_model.complete("sys", "user") == "c"


def test_disabled_cache_always_calls(tmp_path: Path) -> None:
    model = CachedChatModel(FakeLLM("r"), LLMCache(None))
    model.complete("s", "u")
    model.complete("s", "u")
    assert (model.calls, model.hits) == (2, 0)


# --------------------------------------------------------------------------- full run


def run(questions, generator_replies, judge_replies, tmp_path: Path):
    cache = LLMCache(tmp_path / "cache.json")
    generator = CachedChatModel(FakeLLM(*generator_replies, model="gen"), cache)
    judge = CachedChatModel(FakeLLM(*judge_replies, model="judge"), cache)
    return evaluate_answers(questions, lambda q, k, role: [CHUNK], generator, judge, k=5)


def test_report_scores_per_type_and_rerun_uses_cache(tmp_path: Path) -> None:
    questions = [ANSWERABLE, UNANSWERABLE]
    report = run(questions, ["Within 30 days [D09].", IDK_ANSWER], [verdict_json(1, 1)], tmp_path)

    assert [r.cited_doc_ids for r in report.questions] == [["D09"], []]
    assert report.overall == {"n": 2, "errors": 0, "correctness": 1.0, "faithfulness": 1.0}
    assert set(report.by_type) == {"simple_lookup", "unanswerable"}
    assert (report.llm_calls, report.cache_hits) == (3, 0)  # 2 answers + 1 judge
    assert report.config["judge_model"] == "judge"

    rerun = run(questions, ["unused"], ["unused"], tmp_path)
    assert (rerun.llm_calls, rerun.cache_hits) == (0, 3)
    assert rerun.overall == report.overall


def test_errors_are_recorded_not_scored_and_stop_the_run(tmp_path: Path) -> None:
    questions = [EvalQuestion(f"Q{i}", f"q{i}", "table", ("D09",)) for i in range(5)]
    report = run(questions, [LLMError("rate limit")], ["unused"], tmp_path)

    assert report.stopped_early
    assert len(report.questions) == 3  # stopped after 3 errors in a row
    assert all(r.scored_by == "error" and r.correct is None for r in report.questions)
    assert report.overall["n"] == 0 and report.overall["errors"] == 3


def run_with_sleep(questions, generator_replies, judge_replies, tmp_path: Path):
    waits: list[float] = []
    cache = LLMCache(tmp_path / "cache.json")
    generator = CachedChatModel(FakeLLM(*generator_replies, model="gen"), cache)
    judge = CachedChatModel(FakeLLM(*judge_replies, model="judge"), cache)
    report = evaluate_answers(
        questions,
        lambda q, k, role: [CHUNK],
        generator,
        judge,
        k=5,
        rate_limit_wait_s=7,
        sleep=waits.append,
    )
    return report, waits


def test_rate_limit_waits_and_retries_the_question(tmp_path: Path) -> None:
    # The judge is rate-limited once: wait, retry; the answer comes from the cache.
    report, waits = run_with_sleep(
        [ANSWERABLE],
        ["Within 30 days [D09]."],
        [LLMRateLimitError("rate limit"), verdict_json(1, 1)],
        tmp_path,
    )

    assert waits == [7]
    assert report.overall["errors"] == 0 and report.overall["correctness"] == 1.0
    assert report.cache_hits == 1  # the generated answer was not paid for twice


def test_rate_limit_gives_up_after_the_retries(tmp_path: Path) -> None:
    report, waits = run_with_sleep(
        [ANSWERABLE], [LLMRateLimitError("rate limit")], ["unused"], tmp_path
    )

    assert waits == [7, 7]  # RATE_LIMIT_RETRIES = 2
    assert report.questions[0].scored_by == "error"


def test_other_llm_errors_are_not_retried(tmp_path: Path) -> None:
    report, waits = run_with_sleep([ANSWERABLE], [LLMError("bad key")], ["unused"], tmp_path)

    assert waits == []
    assert report.overall["errors"] == 1


def test_save_answer_report(tmp_path: Path) -> None:
    report = run([ANSWERABLE], ["Within 30 days [D09]."], [verdict_json(1, 1, "Exact.")], tmp_path)
    path = save_answer_report(report, tmp_path / "results", now=datetime(2026, 12, 17, 10, 0, 0))

    assert path.name == "answers_20261217-100000.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["questions"][0]["reason"] == "Exact."
    assert saved["questions"][0]["retrieved_doc_ids"] == ["D09"]
