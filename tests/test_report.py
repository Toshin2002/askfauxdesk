"""Tests for timing/usage in the LLM cache, cost, worst questions and REPORT.md.

Fake LLMs and a fake search function: offline, no database.
"""

import json
from datetime import datetime
from pathlib import Path

import pytest

from askfauxdesk.evaluation import (
    AnswerReport,
    AnswerResult,
    CachedChatModel,
    EvalQuestion,
    LLMCache,
    LLMCall,
    Pricing,
    QuestionResult,
    RetrievalReport,
    build_markdown_report,
    evaluate_answers,
    evaluate_retrieval,
    latency_and_cost,
    save_answer_report,
    save_report,
    worst_questions,
    write_markdown_report,
)
from askfauxdesk.generation import IDK_ANSWER
from askfauxdesk.retrieval import SearchResult


class UsageLLM:
    """Fake LLM that reports token usage like LLMClient does."""

    def __init__(self, reply: str, usage: tuple[int, int] = (1000, 200), model: str = "m") -> None:
        self.reply, self.model, self.provider = reply, model, "fake"
        self.last_usage = usage
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.reply


# --------------------------------------------------------------------------- cache + cost


def test_cache_keeps_original_latency_and_tokens(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    first = CachedChatModel(UsageLLM("hi", (1200, 300)), LLMCache(path))
    first.complete("s", "u")
    original = first.history[0]
    assert (original.input_tokens, original.output_tokens) == (1200, 300)

    rerun = CachedChatModel(UsageLLM("unused"), LLMCache(path))
    assert rerun.complete("s", "u") == "hi"
    assert rerun.hits == 1 and rerun.llm.calls == 0
    assert rerun.history[0] == original  # same latency + tokens as the real call


def test_old_reply_only_cache_entries_are_misses(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    key = LLMCache.key("fake", "m", "s", "u")
    path.write_text(json.dumps({key: "old reply without timing"}), encoding="utf-8")

    model = CachedChatModel(UsageLLM("new"), LLMCache(path))
    assert model.complete("s", "u") == "new"
    assert (model.calls, model.hits) == (1, 0)


def test_cache_save_retries_a_locked_file_then_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_replace = Path.replace
    failures = {"left": 2}

    def flaky_replace(self: Path, target: Path) -> Path:
        if failures["left"] > 0:
            failures["left"] -= 1
            raise PermissionError("locked by OneDrive")
        return real_replace(self, target)

    monkeypatch.setattr("askfauxdesk.evaluation.time.sleep", lambda s: None)
    monkeypatch.setattr(Path, "replace", flaky_replace)
    cache = LLMCache(tmp_path / "cache.json")
    cache.put("k1", LLMCall("r", 1.0))  # fails twice, then succeeds
    assert LLMCache(tmp_path / "cache.json").get("k1") == LLMCall("r", 1.0)

    failures["left"] = 99  # always locked: warn, don't crash, keep the entry in memory
    cache.put("k2", LLMCall("r2", 1.0))
    assert "could not save LLM cache" in capsys.readouterr().out
    assert cache.get("k2") == LLMCall("r2", 1.0)


def test_pricing_cost_per_million_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = [LLMCall("a", 1.0, 1_000_000, 0), LLMCall("b", 1.0, 0, 2_000_000), LLMCall("c", 1.0)]
    assert Pricing(0.33, 0.71).cost(calls) == pytest.approx(0.33 + 1.42)
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M", "1.5")
    monkeypatch.delenv("LLM_PRICE_OUTPUT_PER_M", raising=False)
    assert Pricing.from_env() == Pricing(1.5, 0.71)


# --------------------------------------------------------------------------- full pipeline

CHUNK = SearchResult("c1", "D09", "Refunds", ["Refunds"], "30 days.", 0.7)
QUESTIONS = [
    EvalQuestion("Q01", "Refund window?", "simple_lookup", ("D09",), expected_answer="30 days"),
    EvalQuestion("Q02", "API base?", "simple_lookup", ("D02",), expected_answer="/v2"),
    EvalQuestion("Q40", "CEO?", "unanswerable", ()),
]


def run_both(tmp_path: Path, judge_reply: str) -> tuple[RetrievalReport, AnswerReport]:
    cache = LLMCache(tmp_path / "cache.json")
    generator = CachedChatModel(UsageLLM("30 days [D09].", (1000, 200), "gen"), cache)
    judge = CachedChatModel(UsageLLM(judge_reply, (2000, 100), "judge"), cache)

    def search(question: str, k: int, role: str) -> list[SearchResult]:
        return [CHUNK]

    retrieval = evaluate_retrieval(QUESTIONS, search, k=5, config={"embedding_model": "emb"})
    answers = evaluate_answers(QUESTIONS, search, generator, judge, k=5, pricing=Pricing(1, 1))
    return retrieval, answers


def test_answer_results_carry_latency_tokens_and_cost(tmp_path: Path) -> None:
    _, answers = run_both(tmp_path, '{"correct": 1, "faithful": 1, "reason": "ok"}')
    q01 = answers.questions[0]
    assert q01.llm_ms is not None and q01.retrieval_ms >= 0
    assert (q01.gen_input_tokens, q01.gen_output_tokens) == (1000, 200)
    assert q01.gen_cost_usd == pytest.approx(1200 / 1e6)
    assert q01.judge_cost_usd == pytest.approx(2100 / 1e6)

    summary = latency_and_cost(answers)
    assert summary["questions_timed"] == 3
    assert summary["median_gen_cost_usd"] == pytest.approx(1200 / 1e6)


def _answer(qid: str, qtype: str, correct, faithful, reason: str = "r") -> AnswerResult:
    return AnswerResult(qid, qtype, "q", "e", "a", [], [], correct, faithful, reason, "judge")


def _retrieval(qid: str, rank: int | None) -> QuestionResult:
    return QuestionResult(
        qid, "t", "q", ["D1"], [], rank, rank is not None, 1 / rank if rank else 0
    )


def test_worst_questions_order() -> None:
    answers = AnswerReport(
        {},
        {},
        {},
        questions=[
            _answer("A_ok", "t", 1, 1),
            _answer("B_wrong", "t", 0, 1),
            _answer("C_err", "t", None, None),
            _answer("D_both", "t", 0, 0),
            _answer("E_unfaithful", "t", 1, 0),
            _answer("F_ok_retrieval_miss", "t", 1, 1),
            _answer("G_ok_rank3", "t", 1, 1),
        ],
    )
    retrieval = RetrievalReport(
        {},
        {},
        {},
        questions=[_retrieval("F_ok_retrieval_miss", None), _retrieval("G_ok_rank3", 3)],
    )
    ranked = [a.id for a, _ in worst_questions(answers, retrieval, count=6)]
    assert ranked == [
        "C_err",
        "D_both",
        "B_wrong",
        "E_unfaithful",
        "F_ok_retrieval_miss",
        "G_ok_rank3",
    ]


# --------------------------------------------------------------------------- REPORT.md


def test_markdown_report_sections(tmp_path: Path) -> None:
    retrieval, answers = run_both(tmp_path, '{"correct": 0, "faithful": 1, "reason": "Off | by"}')
    md = build_markdown_report(retrieval, answers, tag="baseline", now=datetime(2026, 12, 17, 9))

    assert md.startswith("# AskFauxdesk evaluation report — baseline")
    assert "| question_type | n | recall@5 | MRR@5 | correct | faithful |" in md
    assert "| simple_lookup | 2 | 0.500 | 0.500 | 0.000 | 1.000 |" in md
    assert "| unanswerable | 1 | – | – | 0.000 | 1.000 |" in md  # said 30 days, not IDK
    assert "| **OVERALL** | 3 |" in md
    assert "## 10 worst questions" in md
    assert "Off \\| by" in md  # a pipe in a reason doesn't break the table
    assert "## Latency and cost per question" in md
    assert "| LLM generation |" in md and "| generation cost | $0.00120 |" in md


def test_tagged_files(tmp_path: Path) -> None:
    retrieval, answers = run_both(tmp_path, '{"correct": 1, "faithful": 1, "reason": "ok"}')
    now = datetime(2026, 12, 17, 9, 0, 0)
    out = tmp_path / "results"

    assert save_report(retrieval, out, now, tag="baseline").name == (
        "retrieval_20261217-090000_baseline.json"
    )
    answers_path = save_answer_report(answers, out, now, tag="baseline")
    assert json.loads(answers_path.read_text(encoding="utf-8"))["tag"] == "baseline"

    paths = write_markdown_report("# report", out, tag="baseline")
    assert [p.name for p in paths] == ["REPORT.md", "REPORT_baseline.md"]
    assert write_markdown_report("# dev", out)[0].read_text(encoding="utf-8") == "# dev"
    assert (out / "REPORT_baseline.md").read_text(encoding="utf-8") == "# report"  # kept


def test_idk_answer_has_cost_zero_when_no_context(tmp_path: Path) -> None:
    generator = CachedChatModel(UsageLLM("unused"), LLMCache(None))
    judge = CachedChatModel(UsageLLM("unused"), LLMCache(None))
    report = evaluate_answers(QUESTIONS[2:], lambda q, k, role: [], generator, judge)
    only = report.questions[0]
    assert only.answer == IDK_ANSWER and only.correct == 1
    assert only.llm_ms is None and only.gen_cost_usd == 0.0
