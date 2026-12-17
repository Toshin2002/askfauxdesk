"""Tests for the cross-encoder reranker and how ask/eval use it.

A fake reranker stands in for bge-reranker-base, except in the one `slow` test that
loads the real model (~1.1 GB download on first run).
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from askfauxdesk import embeddings, generation, history, rerank, retrieval, router, store
from askfauxdesk.cli import main
from askfauxdesk.evaluation import (
    CachedChatModel,
    EvalQuestion,
    LLMCache,
    build_markdown_report,
    evaluate_answers,
    evaluate_retrieval,
)
from askfauxdesk.rerank import (
    RERANK_CANDIDATES,
    RERANK_TOP_N,
    RerankConfigError,
    rerank_enabled_from_env,
)
from askfauxdesk.retrieval import SearchResult


def chunk(i: int, doc_id: str | None = None, text: str | None = None) -> SearchResult:
    return SearchResult(
        f"c{i}", doc_id or f"D{i:02}", f"Doc {i}", [], text or f"text {i}", 1 / (i + 1)
    )


# 40 candidates in retrieval order; the fake reranker prefers texts containing "refund".
CANDIDATES = [chunk(i) for i in range(40)]
CANDIDATES[25] = chunk(25, "D09", "refund within 30 days")


class FakeReranker:
    model_name = "fake-reranker"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, len(texts)))
        return [0.9 if "refund" in t else 0.1 for t in texts]


# --------------------------------------------------------------------------- rerank()


def test_rerank_orders_by_reranker_score_and_keeps_top_n() -> None:
    kept = rerank.rerank("refund?", CANDIDATES[:30], FakeReranker(), top_n=6)

    assert len(kept) == 6
    assert kept[0].chunk_id == "c25"  # rank 26 in retrieval, first after reranking
    assert kept[0].score == 0.9  # the score is now the reranker's
    assert [c.chunk_id for c in kept[1:]] == ["c0", "c1", "c2", "c3", "c4"]  # ties: stable


def test_rerank_handles_fewer_candidates_than_top_n() -> None:
    assert len(rerank.rerank("q", CANDIDATES[:3], FakeReranker(), top_n=6)) == 3
    assert rerank.rerank("q", [], FakeReranker(), top_n=6) == []
    with pytest.raises(ValueError):
        rerank.rerank("q", CANDIDATES[:3], FakeReranker(), top_n=0)


@pytest.mark.parametrize(
    ("value", "enabled"), [(None, False), ("", False), ("off", False), (" ON ", True)]
)
def test_rerank_setting_from_env(
    monkeypatch: pytest.MonkeyPatch, value: str | None, enabled: bool
) -> None:
    if value is None:
        monkeypatch.delenv("RERANK", raising=False)
    else:
        monkeypatch.setenv("RERANK", value)
    assert rerank_enabled_from_env() is enabled


def test_unknown_rerank_setting_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RERANK", "yes")
    with pytest.raises(RerankConfigError, match="on or off"):
        rerank_enabled_from_env()


# --------------------------------------------------------------------------- evaluation


QUESTION = EvalQuestion(
    "Q01", "refund window?", "simple_lookup", ("D09",), expected_answer="30 days"
)


def search_candidates(question: str, k: int, role: str) -> list[SearchResult]:
    return CANDIDATES[:k]


def test_retrieval_eval_reranks_30_candidates_and_scores_top_k() -> None:
    reranker = FakeReranker()
    report = evaluate_retrieval([QUESTION], search_candidates, 5, {}, reranker=reranker)

    assert reranker.calls == [("refund window?", RERANK_CANDIDATES)]
    result = report.questions[0]
    assert result.first_relevant_rank == 1  # D09 was 26th, reranked to 1st
    assert len(result.retrieved) == 5  # scored on top k, comparable with RERANK=off
    assert report.config["rerank"] == "on"
    assert report.config["rerank_model"] == "fake-reranker"


def test_retrieval_eval_without_reranker_misses_the_deep_chunk() -> None:
    report = evaluate_retrieval([QUESTION], search_candidates, 5, {})
    assert report.questions[0].first_relevant_rank is None
    assert report.config["rerank"] == "off"


class FakeLLM:
    provider = "fake"

    def __init__(self, model: str, reply: str) -> None:
        self.model, self.reply = model, reply

    def complete(self, system: str, user: str) -> str:
        return self.reply


def test_answer_eval_gives_the_llm_top_6_and_times_reranking(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "cache.json")
    generator = CachedChatModel(FakeLLM("gen", "Refunds within 30 days [D09]."), cache)
    verdict = json.dumps({"correct": 1, "faithful": 1, "reason": "ok"})
    judge = CachedChatModel(FakeLLM("judge", verdict), cache)

    report = evaluate_answers(
        [QUESTION], search_candidates, generator, judge, 5, {}, reranker=FakeReranker()
    )

    result = report.questions[0]
    assert len(result.retrieved_doc_ids) == RERANK_TOP_N
    assert result.retrieved_doc_ids[0] == "D09"
    assert result.rerank_ms is not None and result.rerank_ms >= 0
    assert report.config["rerank_top_n"] == RERANK_TOP_N

    retrieval_report = evaluate_retrieval([QUESTION], search_candidates, 5, {}, FakeReranker())
    markdown = build_markdown_report(retrieval_report, report)
    assert "rerank on (`fake-reranker`, top 30 → 6 chunks to the LLM)" in markdown
    assert "| reranking |" in markdown


def test_answer_eval_without_reranker_has_no_rerank_time(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "cache.json")
    generator = CachedChatModel(FakeLLM("gen", "30 days [D01]."), cache)
    judge = CachedChatModel(FakeLLM("judge", '{"correct": 0, "faithful": 1, "reason": "x"}'), cache)

    report = evaluate_answers([QUESTION], search_candidates, generator, judge, 5, {})

    assert report.questions[0].rerank_ms is None
    assert len(report.questions[0].retrieved_doc_ids) == 5


# --------------------------------------------------------------------------- ask


class FakeConnection:
    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeEmbedder:
    def embed_query(self, text: str):
        return [0.0]


@pytest.fixture
def rerank_pipeline(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """`ask` with fakes and RERANK=on; returns the k each search was called with."""
    asked_k: list[int] = []

    def fake_search(conn, query, vector, k, mode, roles, include_superseded=False):
        asked_k.append(k)
        return CANDIDATES[:k]

    monkeypatch.setenv("RERANK", "on")
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    monkeypatch.delenv("RELEVANCE_THRESHOLD", raising=False)  # gate off
    monkeypatch.setattr(
        generation.LLMClient,
        "from_env",
        classmethod(lambda cls: FakeLLM("fake-model", "Within 30 days [D09].")),
    )
    monkeypatch.setattr(embeddings, "SentenceTransformerEmbedder", FakeEmbedder)
    monkeypatch.setattr(store, "connect", lambda: FakeConnection())
    monkeypatch.setattr(retrieval, "search_embedded", fake_search)
    monkeypatch.setattr(rerank, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr(history, "load_supersessions", lambda conn: [])
    monkeypatch.setattr(
        router, "router_from_env", lambda: FakeLLM("router", '{"route": "document_qa"}')
    )
    return asked_k


def test_ask_with_rerank_logs_rerank_latency_and_keeps_6(
    rerank_pipeline: list[int], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ask", "refund window?", "--show-context"]) == 0
    out = capsys.readouterr().out

    assert rerank_pipeline == [RERANK_CANDIDATES]  # retrieved 30 candidates
    assert "vector mode + rerank" in out
    assert "  [1] 0.900  D09" in out and "  [6] " in out and "  [7] " not in out
    stages = [line.split()[0] for line in out.split("Latency:")[1].strip().splitlines()]
    assert stages == ["route", "model", "embed", "search", "rerank", "rerank", "LLM", "total"]


def test_ask_rejects_unknown_rerank_setting(
    rerank_pipeline: list[int], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RERANK", "maybe")
    assert main(["ask", "refund window?"]) == 1
    assert "RERANK='maybe' is not supported" in capsys.readouterr().err


# --------------------------------------------------------------------------- real model


@pytest.mark.slow
def test_real_reranker_prefers_the_passage_that_answers() -> None:
    reranker = rerank.CrossEncoderReranker()
    scores = reranker.score(
        "How long is the refund window for annual plans?",
        [
            "Our office is closed on public holidays.",
            "Annual plans can be fully refunded within 30 days of purchase.",
        ],
    )
    assert scores[1] > scores[0]
    assert all(0.0 <= s <= 1.0 for s in scores)  # sigmoid output for a 1-label model
