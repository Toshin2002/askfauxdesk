"""Relevance gate: refuse without calling the LLM when no retrieved chunk is relevant enough.

The cross-encoder reranker scores each (question, chunk) pair from 0 to 1, comparable
across questions. If even the best chunk scores below RELEVANCE_THRESHOLD, the documents
almost certainly don't answer the question, so `ask` returns REFUSAL instead of letting
the LLM guess. Only meaningful with RERANK=on (RRF / cosine scores aren't calibrated).

The threshold is tuned on the eval set by `askfauxdesk tune-gate` (no LLM calls): it
records each question's best reranker score and sweeps thresholds.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from askfauxdesk.generation import IDK_ANSWER
from askfauxdesk.retrieval import SearchResult

REFUSAL = IDK_ANSWER  # same phrase the LLM uses, so the answer eval scores it as "I don't know"
SHOULD_REFUSE_TYPES = frozenset({"unanswerable"})  # the documents don't answer these
EXCLUDED_TYPES = frozenset({"aggregation"})  # answered by the ticket router, not retrieval
SWEEP_STEPS = 100  # thresholds 0.00, 0.01, ..., 1.00


class GateConfigError(ValueError):
    """RELEVANCE_THRESHOLD has a value we don't support."""


def threshold_from_env() -> float | None:
    """RELEVANCE_THRESHOLD from the environment: a number 0-1, or None (empty = gate off)."""
    value = os.environ.get("RELEVANCE_THRESHOLD", "").strip()
    if not value:
        return None
    try:
        threshold = float(value)
    except ValueError:
        raise GateConfigError(f"RELEVANCE_THRESHOLD={value!r} is not a number") from None
    if not 0.0 <= threshold <= 1.0:
        raise GateConfigError(f"RELEVANCE_THRESHOLD={value!r} must be between 0 and 1")
    return threshold


def best_score(chunks: Sequence[SearchResult]) -> float | None:
    """Highest score among the chunks (reranker scores), None if there are none."""
    return max((c.score for c in chunks), default=None)


def should_refuse(chunks: Sequence[SearchResult], threshold: float) -> bool:
    """True when no chunk reaches the threshold (no chunks at all: refuse too)."""
    top = best_score(chunks)
    return top is None or top < threshold


# --------------------------------------------------------------------------- tuning


@dataclass
class GateScore:
    id: str
    question_type: str
    question: str
    top_score: float  # best reranker score over the chunks this question's role may see
    top_doc_id: str | None
    should_refuse: bool  # True for unanswerable questions


@dataclass
class SweepRow:
    threshold: float
    correct_refusals: int  # unanswerable questions refused
    wrong_refusals: int  # answerable questions refused
    wrong_refusal_ids: list[str] = field(default_factory=list)


@dataclass
class GateReport:
    config: dict[str, Any]
    scores: list[GateScore]
    sweep: list[SweepRow]
    chosen: float | None  # recommended threshold, None if no threshold refuses anything cleanly
    note: str


def sweep(scores: Sequence[GateScore], steps: int = SWEEP_STEPS) -> list[SweepRow]:
    """Correct and wrong refusals at each threshold from 0 to 1 (refuse if score < t)."""
    rows = []
    for i in range(steps + 1):
        t = round(i / steps, 4)
        refused = [s for s in scores if s.top_score < t]
        rows.append(
            SweepRow(
                threshold=t,
                correct_refusals=sum(s.should_refuse for s in refused),
                wrong_refusals=sum(not s.should_refuse for s in refused),
                wrong_refusal_ids=[s.id for s in refused if not s.should_refuse],
            )
        )
    return rows


def choose_threshold(scores: Sequence[GateScore]) -> tuple[float | None, str]:
    """(threshold, explanation): the best threshold with zero wrong refusals.

    Placed halfway between the highest unanswerable score that is still below every
    answerable score and the lowest answerable score, so both sides get some margin.
    """
    answerable = sorted(s.top_score for s in scores if not s.should_refuse)
    refuse = sorted(s.top_score for s in scores if s.should_refuse)
    if not refuse:
        return None, "no unanswerable questions in the eval set"
    if not answerable:
        return None, "no answerable questions in the eval set"
    lowest_answerable = answerable[0]
    below = [x for x in refuse if x < lowest_answerable]
    if not below:
        return None, (
            f"no threshold refuses an unanswerable question without refusing an answerable "
            f"one (lowest answerable score {lowest_answerable:.3f} <= every unanswerable score)"
        )
    threshold = round((below[-1] + lowest_answerable) / 2, 4)
    note = (
        f"refuses {len(below)} of {len(refuse)} unanswerable questions and 0 answerable ones "
        f"(highest refused score {below[-1]:.3f}, lowest answerable {lowest_answerable:.3f}, "
        f"margin {lowest_answerable - below[-1]:.3f})"
    )
    if len(below) < len(refuse):
        note += "; the others score as high as answerable questions and can't be separated"
    return threshold, note


def build_report(scores: Sequence[GateScore], config: dict[str, Any]) -> GateReport:
    chosen, note = choose_threshold(scores)
    return GateReport(
        config=config,
        scores=sorted(scores, key=lambda s: s.top_score),
        sweep=sweep(scores),
        chosen=chosen,
        note=note,
    )


def save_report(report: GateReport, out_dir: str | Path, now: datetime | None = None) -> Path:
    """Write <out_dir>/gate_<timestamp>.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gate_{(now or datetime.now()):%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return path


def load_latest_report(out_dir: str | Path) -> GateReport | None:
    """The newest gate_*.json in out_dir, or None."""
    paths = sorted(Path(out_dir).glob("gate_*.json"))
    if not paths:
        return None
    data = json.loads(paths[-1].read_text(encoding="utf-8"))
    return GateReport(
        config=data["config"],
        scores=[GateScore(**s) for s in data["scores"]],
        sweep=[SweepRow(**r) for r in data["sweep"]],
        chosen=data["chosen"],
        note=data["note"],
    )


# --------------------------------------------------------------------------- REPORT.md

SECTION_TITLE = "## Relevance gate"
CURVE_STEP = 0.05  # rows in the REPORT.md table (the JSON keeps every 0.01)


def _curve_rows(report: GateReport) -> list[SweepRow]:
    """Every CURVE_STEP, plus the chosen threshold's neighbourhood and where counts change."""
    keep = []
    previous = None
    chosen = None if report.chosen is None else round(report.chosen, 2)
    for row in report.sweep:
        counts = (row.correct_refusals, row.wrong_refusals)
        on_grid = abs(row.threshold / CURVE_STEP - round(row.threshold / CURVE_STEP)) < 1e-9
        if on_grid or counts != previous or row.threshold == chosen:
            keep.append(row)
        previous = counts
    return keep


def _bar(n: int, char: str) -> str:
    return char * n or "·"


def markdown_section(report: GateReport) -> str:
    """The '## Relevance gate' section: the trade-off curve and every question's score."""
    n_refuse = sum(s.should_refuse for s in report.scores)
    n_answerable = len(report.scores) - n_refuse
    cfg = report.config
    chosen = "none" if report.chosen is None else f"**{report.chosen:.3f}**"
    lines = [
        SECTION_TITLE,
        "",
        f"Best reranker score (`{cfg.get('rerank_model', '?')}`, {cfg.get('retrieval_mode', '?')}"
        f" retrieval, top {cfg.get('rerank_candidates', '?')} candidates) per question, asked as "
        f'its `asking_role`. Below the threshold, `ask` answers "{REFUSAL}" without calling '
        f"the LLM. {n_refuse} unanswerable vs {n_answerable} answerable questions "
        f"({', '.join(sorted(EXCLUDED_TYPES))} excluded: handled by the router). "
        f"Tuned on {cfg.get('tuned_at', '?')}.",
        "",
        f"- **Recommended RELEVANCE_THRESHOLD:** {chosen}: {report.note}.",
        "",
        "### Trade-off: threshold vs refusals",
        "",
        f"| threshold | correct refusals (of {n_refuse}) | wrong refusals (of {n_answerable}) "
        "| curve (✓ correct, ✗ wrong) | answerable questions refused |",
        "|--:|--:|--:|---|---|",
    ]
    chosen_row = None if report.chosen is None else round(report.chosen, 2)
    for row in _curve_rows(report):
        mark = " ←" if row.threshold == chosen_row else ""
        refused = ", ".join(row.wrong_refusal_ids[:8]) + (
            f" +{len(row.wrong_refusal_ids) - 8} more" if len(row.wrong_refusal_ids) > 8 else ""
        )
        lines.append(
            f"| {row.threshold:.2f}{mark} | {row.correct_refusals} | {row.wrong_refusals} "
            f"| {_bar(row.correct_refusals, '✓')} {_bar(row.wrong_refusals, '✗')} "
            f"| {refused or '–'} |"
        )
    lines += [
        "",
        "Rows every 0.05, plus each threshold where a count changes. A question is refused "
        "when its best score is below the threshold.",
        "",
        "### Best score per question (lowest first)",
        "",
        "| id | type | should refuse | best score | best chunk from |",
        "|---|---|:-:|--:|---|",
    ]
    for s in report.scores:
        lines.append(
            f"| {s.id} | {s.question_type} | {'yes' if s.should_refuse else 'no'} "
            f"| {s.top_score:.4f} | {s.top_doc_id or '–'} |"
        )
    lines.append("")
    return "\n".join(lines)


def upsert_section(markdown: str, section: str) -> str:
    """Replace the '## Relevance gate' section in markdown (or append it)."""
    pattern = re.compile(rf"^{re.escape(SECTION_TITLE)}\n.*?(?=^## (?!#)|\Z)", re.S | re.M)
    if pattern.search(markdown):
        return (
            pattern.sub(lambda _: section.rstrip("\n") + "\n\n", markdown, count=1).rstrip("\n")
            + "\n"
        )
    return markdown.rstrip("\n") + "\n\n" + section
