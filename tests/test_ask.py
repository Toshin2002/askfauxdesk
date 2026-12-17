"""Tests for `askfauxdesk ask`: output layout and per-stage latency.

The embedder, database and LLM are replaced with fakes, so these run offline in milliseconds.
"""

import json
import time
from datetime import date
from pathlib import Path

import pytest
from fakes import FakeEmbedder

from askfauxdesk import conversation, embeddings, generation, history, retrieval, router, store
from askfauxdesk.cli import Stopwatch, main
from askfauxdesk.retrieval import SearchResult

CHUNKS = [
    SearchResult(
        chunk_id="c1",
        doc_id="D09",
        title="Refund Policy (v2)",
        heading_path=["Refund Policy (v2)", "Page 1"],
        text="Refund Policy (v2) > Page 1\n\nAnnual plans: full refund within 30 days.",
        score=0.72,
        effective_date=date(2026, 3, 1),
    ),
    SearchResult(
        chunk_id="c2",
        doc_id="D08",
        title="Refund Policy (v1)",
        heading_path=["Refund Policy (v1)", "Page 1"],
        text="Refund Policy (v1) > Page 1\n\nRefunds within 14 days.",
        score=0.70,
        effective_date=date(2024, 2, 1),
    ),
]


class FakeConnection:
    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeLLM:
    model = "fake-model"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def complete(self, system: str, user: str) -> str:
        return self.reply


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch):
    """Swap the model, database and LLM used by `ask`; returns a setter for the LLM reply."""
    llm = FakeLLM("Annual plans can be refunded within 30 days [D09].")
    monkeypatch.setattr(generation.LLMClient, "from_env", classmethod(lambda cls: llm))
    monkeypatch.setattr(embeddings, "SentenceTransformerEmbedder", FakeEmbedder)
    monkeypatch.setattr(store, "connect", lambda: FakeConnection())
    monkeypatch.setattr(
        retrieval,
        "search_by_vector",
        lambda conn, vector, k, roles, include_superseded=False: CHUNKS[:k],
    )
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)  # vector, whatever .env says
    monkeypatch.delenv("RERANK", raising=False)  # off
    monkeypatch.delenv("RELEVANCE_THRESHOLD", raising=False)  # gate off
    monkeypatch.setattr(history, "load_supersessions", lambda conn: [])
    monkeypatch.setattr(router, "router_from_env", lambda: FakeLLM('{"route": "document_qa"}'))
    return llm


def test_ask_prints_answer_citations_and_latency(
    fake_pipeline: FakeLLM, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ask", "What is the refund window?"]) == 0
    out = capsys.readouterr().out

    assert "Annual plans can be refunded within 30 days [D09]." in out
    assert "[D09] Refund Policy (v2) > Page 1  (effective 2026-03-01)" in out
    assert "[D08]" not in out  # in the context but not cited
    stages = [line.split()[0] for line in out.split("Latency:")[1].strip().splitlines()]
    assert stages == ["route", "model", "embed", "search", "LLM", "total"]
    assert "Context given to" not in out  # only with --show-context


def test_ask_show_context_lists_every_chunk(
    fake_pipeline: FakeLLM, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ask", "refunds?", "--show-context"]) == 0
    out = capsys.readouterr().out
    assert "[1] 0.720  D09  Refund Policy (v2) > Page 1  <- cited" in out
    assert "[2] 0.700  D08  Refund Policy (v1) > Page 1" in out


def test_ask_idk_answer_has_no_citations(
    fake_pipeline: FakeLLM, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_pipeline.reply = generation.IDK_ANSWER
    assert main(["ask", "Who is the CEO?"]) == 0
    assert "Citations:\n  (none)" in capsys.readouterr().out


def test_ask_hybrid_mode_fuses_vector_and_keyword_results(
    fake_pipeline: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    monkeypatch.setattr(
        retrieval,
        "keyword_search",
        lambda conn, query, k, roles, include_superseded=False: CHUNKS[::-1][:k],
    )
    assert main(["ask", "refunds?", "--show-context", "-k", "1"]) == 0
    assert "hybrid mode, score = RRF" in capsys.readouterr().out


def test_ask_rejects_unknown_retrieval_mode(
    fake_pipeline: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RETRIEVAL_MODE", "bm25")
    assert main(["ask", "refunds?"]) == 1
    assert "RETRIEVAL_MODE='bm25' is not supported" in capsys.readouterr().err


def test_ask_searches_with_the_expanded_role(
    fake_pipeline: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[list[str]] = []

    def fake_search(conn, query, vector, k, mode, roles, include_superseded=False):
        seen.append(roles)
        return CHUNKS[:k]

    monkeypatch.setattr(retrieval, "search_embedded", fake_search)
    assert main(["ask", "refunds?", "--role", "hr"]) == 0
    assert seen == [["*", "employee", "hr"]]
    assert "Role: hr (sees documents allowed for: *, employee, hr)" in capsys.readouterr().out

    assert main(["ask", "refunds?"]) == 0  # no --role: least privilege
    assert seen[-1] == ["*"]


def test_ask_rejects_unknown_role(fake_pipeline: FakeLLM) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["ask", "refunds?", "--role", "admin"])
    assert exit_info.value.code == 2


class FakeRewriter:
    model = "fake-rewriter"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def chat(fake_pipeline: FakeLLM, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """(history file, rewriter, searched questions) for `ask --history`."""
    history = tmp_path / "chat.json"
    history.write_text(
        json.dumps(
            [
                {"role": "user", "content": "Which plan has SSO?"},
                {"role": "assistant", "content": "SSO is on the Enterprise plan [D03]."},
            ]
        ),
        encoding="utf-8",
    )
    rewriter = FakeRewriter("How much does the Enterprise plan cost?")
    monkeypatch.setattr(conversation, "rewriter_from_env", lambda: rewriter)
    searched: list[str] = []

    def fake_search(conn, query, vector, k, mode, roles, include_superseded=False):
        searched.append(query)
        return CHUNKS[:k]

    monkeypatch.setattr(retrieval, "search_embedded", fake_search)
    return history, rewriter, searched


def test_ask_with_history_retrieves_with_the_standalone_question(
    chat, capsys: pytest.CaptureFixture[str]
) -> None:
    history, rewriter, searched = chat
    assert main(["ask", "how much does it cost?", "--history", str(history)]) == 0
    out = capsys.readouterr().out

    assert rewriter.calls == 1
    assert searched == ["How much does the Enterprise plan cost?"]
    assert "Standalone question: How much does the Enterprise plan cost?" in out
    stages = [line.split()[0] for line in out.split("Latency:")[1].strip().splitlines()]
    assert stages == ["rewrite", "route", "model", "embed", "search", "LLM", "total"]


def test_ask_with_empty_history_makes_no_rewrite_call(
    chat, capsys: pytest.CaptureFixture[str]
) -> None:
    history, rewriter, searched = chat
    history.write_text("[]", encoding="utf-8")
    assert main(["ask", "how much does it cost?", "--history", str(history)]) == 0

    assert rewriter.calls == 0
    assert searched == ["how much does it cost?"]
    assert "Standalone question" not in capsys.readouterr().out


def test_ask_falls_back_to_the_message_when_the_rewrite_fails(
    chat, capsys: pytest.CaptureFixture[str]
) -> None:
    history, rewriter, searched = chat
    rewriter.reply = generation.LLMError("LLM rate limit reached")
    assert main(["ask", "how much does it cost?", "--history", str(history)]) == 0

    assert searched == ["how much does it cost?"]
    assert "warning: could not rewrite the question" in capsys.readouterr().out


def test_ask_rejects_a_bad_history_file(chat, capsys: pytest.CaptureFixture[str]) -> None:
    history, rewriter, _ = chat
    history.write_text('[{"role": "system", "content": "hi"}]', encoding="utf-8")
    assert main(["ask", "how much?", "--history", str(history)]) == 1

    assert "role must be 'user' or 'assistant'" in capsys.readouterr().err
    assert rewriter.calls == 0


def test_stopwatch_adds_up_stages_in_order() -> None:
    watch = Stopwatch()
    with watch.stage("search"):
        time.sleep(0.01)
    with watch.stage("embed"):
        pass
    with watch.stage("search"):  # re-entering a stage adds to it
        time.sleep(0.01)

    assert list(watch.stages) == ["search", "embed"]
    assert watch.stages["search"] >= 0.02
    assert watch.total() >= sum(watch.stages.values())
