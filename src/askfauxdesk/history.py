"""Decide whether a question needs superseded (historical) document versions.

Superseded documents are excluded from retrieval by default: their rules no longer apply.
But "I bought an annual plan on 10 November 2025, can I get a refund?" is about a purchase
made before Refund Policy v2 took effect (2026-03-01), so the old version may be the one
that applies. Rule (no LLM): if the question mentions a date before the effective date of
a document that supersedes another, include superseded versions.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import psycopg

_MONTHS = {
    name: number
    for number in range(1, 13)
    for name in {calendar.month_name[number].lower(), calendar.month_abbr[number].lower()}
}
_MONTHS["sept"] = 9
_MONTH = r"(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"((?:19|20)\d{2})"

# Most specific first; each match is removed from the text before the next pattern runs,
# so "10 November 2025" is not also read as "November 2025" or "2025".
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ymd", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")),
    ("dmy", re.compile(rf"\b{_DAY}\s+{_MONTH}\s*,?\s+{_YEAR}\b", re.I)),
    ("mdy", re.compile(rf"\b{_MONTH}\s+{_DAY}\s*,?\s+{_YEAR}\b", re.I)),
    ("my", re.compile(rf"\b{_MONTH}\s+{_YEAR}\b", re.I)),
    ("y", re.compile(rf"\b{_YEAR}\b")),
]


def question_dates(text: str) -> list[date]:
    """Dates mentioned in `text`, each as the LAST day of the period it names.

    "2025-11-10" and "10 November 2025" -> 2025-11-10; "November 2025" -> 2025-11-30;
    "2025" -> 2025-12-31. Using the end of the period means a date only counts as
    "before" an effective date if the whole period is before it. Invalid dates are skipped.
    """
    found: list[date] = []
    for kind, pattern in _PATTERNS:

        def take(match: re.Match[str], kind: str = kind) -> str:
            value = _to_date(kind, match.groups())
            if value is not None:
                found.append(value)
            return " "  # remove the match so less specific patterns don't re-read it

        text = pattern.sub(take, text)
    return sorted(found)


def _to_date(kind: str, groups: tuple[str, ...]) -> date | None:
    try:
        if kind == "ymd":
            return date(int(groups[0]), int(groups[1]), int(groups[2]))
        if kind == "dmy":
            return date(int(groups[2]), _MONTHS[groups[1].lower()], int(groups[0]))
        if kind == "mdy":
            return date(int(groups[2]), _MONTHS[groups[0].lower()], int(groups[1]))
        if kind == "my":
            year, month = int(groups[1]), _MONTHS[groups[0].lower()]
            return date(year, month, calendar.monthrange(year, month)[1])
        return date(int(groups[0]), 12, 31)
    except (ValueError, KeyError):
        return None  # e.g. 31 February


@dataclass(frozen=True)
class Supersession:
    doc_id: str  # the newer document, e.g. D09
    supersedes: str  # the older one it replaces, e.g. D08
    effective_date: date  # when the newer one took effect


@dataclass(frozen=True)
class HistoryDecision:
    include_superseded: bool
    reason: str  # one line, for `ask` output and debugging


def load_supersessions(conn: psycopg.Connection) -> list[Supersession]:
    """Every (newer doc, doc it supersedes, effective date) from documents.metadata."""
    rows = conn.execute(
        "SELECT doc_id, metadata->>'supersedes', (metadata->>'effective_date')::date"
        " FROM documents"
        " WHERE metadata->>'supersedes' IS NOT NULL AND metadata->>'effective_date' IS NOT NULL"
        " ORDER BY doc_id"
    ).fetchall()
    return [Supersession(doc_id, old, effective) for doc_id, old, effective in rows]


def decide(question: str, supersessions: Sequence[Supersession]) -> HistoryDecision:
    """Include superseded versions if the question names a date before a newer version's
    effective date; otherwise exclude them (the default)."""
    dates = question_dates(question)
    for mentioned in dates:
        for s in supersessions:
            if mentioned < s.effective_date:
                return HistoryDecision(
                    True,
                    f"including superseded documents: question date {mentioned} is before "
                    f"{s.doc_id} took effect on {s.effective_date} (it supersedes {s.supersedes})",
                )
    if dates:
        return HistoryDecision(False, "question dates are not before any newer version")
    return HistoryDecision(False, "no date in the question")
