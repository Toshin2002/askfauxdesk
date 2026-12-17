"""Tests for the relevance gate: refusing in `ask`, the threshold sweep and REPORT.md."""

from pathlib import Path

import pytest
from test_rerank import FakeLLM, rerank_pipeline  # noqa: F401  (fixture, used by name)

from askfauxdesk import gate, generation
from askfauxdesk.cli import main
from askfauxdesk.gate import GateScore, SweepRow
from askfauxdesk.retrieval import SearchResult


def result(score: float) -> SearchResult:
    return SearchResult("c1", "D01", "Doc", [], "text", score)


def gs(qid: str, score: float, refuse: bool = False) -> GateScore:
    return GateScore(qid, "unanswerable" if refuse else "simple_lookup", "?", score, "D01", refuse)


# --------------------------------------------------------------------------- gate decision


def test_refuses_only_below_the_threshold() -> None:
    assert gate.should_refuse([result(0.1), result(0.29)], 0.3)
    assert not gate.should_refuse([result(0.1), result(0.3)], 0.3)  # equal passes
    assert gate.should_refuse([], 0.3)  # nothing retrieved


@pytest.mark.parametrize(
    ("value", "expected"), [("", None), ("0.25", 0.25), ("0", 0.0), (" 1 ", 1.0)]
)
def test_threshold_from_env(monkeypatch: pytest.MonkeyPatch, value: str, expected) -> None:
    monkeypatch.setenv("RELEVANCE_THRESHOLD", value)
    assert gate.threshold_from_env() == expected


@pytest.mark.parametrize("value", ["high", "1.5", "-0.1"])
def test_bad_threshold_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("RELEVANCE_THRESHOLD", value)
    with pytest.raises(gate.GateConfigError):
        gate.threshold_from_env()


# --------------------------------------------------------------------------- ask


@pytest.fixture
def llm_calls(monkeypatch: pytest.MonkeyPatch, rerank_pipeline) -> list[str]:  # noqa: F811
    """Counts answer-LLM calls in `ask` (RERANK=on; the fake reranker's best score is 0.9)."""
    calls: list[str] = []

    class CountingLLM(FakeLLM):
        def complete(self, system: str, user: str) -> str:
            calls.append(user)
            return super().complete(system, user)

    llm = CountingLLM("fake-model", "Within 30 days [D09].")
    monkeypatch.setattr(generation.LLMClient, "from_env", classmethod(lambda cls: llm))
    return calls


def test_ask_refuses_without_calling_the_llm_below_threshold(
    llm_calls: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "0.95")
    assert main(["ask", "refund window?"]) == 0
    out = capsys.readouterr().out
    assert llm_calls == []
    assert gate.REFUSAL in out
    assert "best reranker score 0.900 < threshold 0.950; LLM skipped" in out
    assert "LLM" not in out.split("Latency:")[1]  # no LLM stage timed


def test_ask_answers_when_the_best_chunk_passes(
    llm_calls: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "0.5")
    assert main(["ask", "refund window?"]) == 0
    out = capsys.readouterr().out
    assert len(llm_calls) == 1
    assert "Within 30 days [D09]." in out and "passed" in out


def test_gate_is_ignored_with_rerank_off(
    llm_calls: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RERANK", "off")
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "0.99")
    assert main(["ask", "refund window?"]) == 0
    out = capsys.readouterr().out
    assert len(llm_calls) == 1
    assert "RELEVANCE_THRESHOLD is ignored with RERANK=off" in out


def test_ask_rejects_a_bad_threshold(
    llm_calls: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "lots")
    assert main(["ask", "refund window?"]) == 1
    assert "is not a number" in capsys.readouterr().err


# --------------------------------------------------------------------------- tuning

SCORES = [gs("U1", 0.01, True), gs("U2", 0.05, True), gs("A1", 0.40), gs("A2", 0.90)]


def test_sweep_counts_correct_and_wrong_refusals() -> None:
    rows = {r.threshold: r for r in gate.sweep(SCORES)}
    assert len(rows) == 101
    assert (rows[0.0].correct_refusals, rows[0.0].wrong_refusals) == (0, 0)
    assert (rows[0.02].correct_refusals, rows[0.02].wrong_refusals) == (1, 0)
    assert (rows[0.06].correct_refusals, rows[0.06].wrong_refusals) == (2, 0)
    assert rows[0.5] == SweepRow(0.5, 2, 1, ["A1"])
    assert (rows[1.0].correct_refusals, rows[1.0].wrong_refusals) == (2, 2)


def test_choose_threshold_sits_between_the_groups() -> None:
    threshold, note = gate.choose_threshold(SCORES)
    assert threshold == pytest.approx(0.225)  # halfway between 0.05 and 0.40
    assert "refuses 2 of 2 unanswerable" in note


def test_choose_threshold_says_so_when_an_unanswerable_scores_high() -> None:
    threshold, note = gate.choose_threshold([*SCORES, gs("U3", 0.6, True)])
    assert threshold == pytest.approx(0.225)
    assert "refuses 2 of 3" in note and "can't be separated" in note


def test_choose_threshold_none_when_nothing_separates() -> None:
    threshold, note = gate.choose_threshold([gs("U1", 0.5, True), gs("A1", 0.4)])
    assert threshold is None and "no threshold" in note


def test_report_round_trips_and_upserts_into_report_md(tmp_path: Path) -> None:
    report = gate.build_report(SCORES, {"rerank_model": "fake", "tuned_at": "today"})
    gate.save_report(report, tmp_path)
    loaded = gate.load_latest_report(tmp_path)
    assert loaded == report

    section = gate.markdown_section(loaded)
    assert "| 0.23 ← | 2 | 0 |" in section  # chosen threshold row is marked
    assert "| 0.50 | 2 | 1 | ✓✓ ✗ | A1 |" in section
    assert "| U1 | unanswerable | yes | 0.0100 | D01 |" in section

    existing = "# Report\n\n## Scores\n\ntable\n\n## Relevance gate\n\nSTALE\n\n## Latency\n\nx\n"
    updated = gate.upsert_section(existing, section)
    assert "STALE" not in updated and updated.count("## Relevance gate") == 1
    assert updated.index("## Scores") < updated.index("## Relevance gate")
    assert updated.index("## Relevance gate") < updated.index("## Latency")
    assert gate.upsert_section("# Report\n", section).endswith(section)
