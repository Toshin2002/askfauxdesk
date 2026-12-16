"""Tests for `askfauxdesk ask`: output layout and per-stage latency.

The embedder, database and LLM are replaced with fakes, so these run offline in milliseconds.
"""

import time
from datetime import date

import pytest
from fakes import FakeEmbedder

from askfauxdesk import embeddings, generation, retrieval, store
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
    monkeypatch.setattr(retrieval, "search_by_vector", lambda conn, vector, k: CHUNKS[:k])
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
    assert stages == ["model", "embed", "search", "LLM", "total"]  # "model load" first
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
