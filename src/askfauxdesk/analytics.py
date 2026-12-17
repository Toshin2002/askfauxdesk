"""Answer counting / listing questions about support tickets from the CSV export.

Top-k retrieval can't count: "How many tickets mention E-4290?" needs every matching row,
not the 5 most similar chunks. So these questions are answered by a few predefined,
parameterised query functions over the CSV (loaded with pandas). The router (router.py)
only picks a function name from QUERY_FUNCTIONS and fills in its parameters; the values
are validated here, and nothing the LLM writes is ever executed.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from askfauxdesk.generation import Answer
from askfauxdesk.ingest import load_metadata
from askfauxdesk.retrieval import SearchResult

DEFAULT_CORPUS_DIR = "Context-folder/corpus"
DEFAULT_METADATA_PATH = "Context-folder/metadata.json"
TICKETS_FILE = "csv/support_tickets_export.csv"  # relative to CORPUS_DIR
# Columns shown in the evidence table (the full row has more).
EVIDENCE_COLUMNS = [
    "ticket_id",
    "created_date",
    "plan",
    "subject",
    "error_code",
    "priority",
    "status",
]
MAX_LISTED = 25  # longest list of ticket ids written into an answer

_ERROR_CODE = re.compile(r"^E-\d{4}$")
_PRIORITY = re.compile(r"^P\d$")


class AnalyticsError(ValueError):
    """An unknown query function or an invalid parameter value."""


@dataclass
class Tickets:
    frame: pd.DataFrame  # every column as text; missing values as ""
    doc_id: str  # from metadata.json, used for the [doc_id] citation
    title: str
    allowed_roles: list[str] = field(default_factory=list)  # who may query it (metadata.json)


def load_tickets(
    corpus_dir: str | Path | None = None, metadata_path: str | Path | None = None
) -> Tickets:
    """Read the ticket export (CORPUS_DIR / METADATA_PATH from the environment by default)."""
    corpus_dir = Path(corpus_dir or os.environ.get("CORPUS_DIR") or DEFAULT_CORPUS_DIR)
    metadata_path = metadata_path or os.environ.get("METADATA_PATH") or DEFAULT_METADATA_PATH
    path = corpus_dir / TICKETS_FILE
    entry = load_metadata(metadata_path).get(path.resolve())
    if entry is None:
        raise AnalyticsError(f"{path} has no entry in {metadata_path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return Tickets(
        frame=frame,
        doc_id=entry["id"],
        title=entry.get("title") or path.stem,
        allowed_roles=list(entry.get("allowed_roles") or []),
    )


@dataclass
class QueryResult:
    function: str
    params: dict[str, str]
    description: str  # e.g. "mention error code E-4290"
    rows: pd.DataFrame = field(repr=False)
    doc_id: str = ""
    title: str = ""

    @property
    def count(self) -> int:
        return len(self.rows)

    @property
    def ticket_ids(self) -> list[str]:
        return list(self.rows["ticket_id"])

    def answer_text(self) -> str:
        """A fixed-template answer: the count, then the ticket ids, with a citation."""
        cite = f"[{self.doc_id}]"
        if self.count == 0:
            return f"No tickets in the support ticket export {self.description} {cite}."
        noun = "ticket" if self.count == 1 else "tickets"
        ids = self.ticket_ids[:MAX_LISTED]
        listed = ", ".join(ids) + (
            f" and {self.count - len(ids)} more" if self.count > len(ids) else ""
        )
        return f"{self.count} {noun} {self.description}: {listed} {cite}."

    def evidence(self) -> SearchResult:
        """The query and its matching rows, shaped like a retrieved chunk (for the judge
        and --show-context), so faithfulness can be checked against what was computed."""
        call = ", ".join(f"{k}={v}" for k, v in self.params.items())
        lines = [
            f"{self.title} > query result",
            "",
            f"Query: {self.function}({call}) over all {self.title} rows",
            f"Matching tickets: {self.count}",
        ]
        if self.count:
            shown = self.rows[EVIDENCE_COLUMNS]
            lines += ["", "| " + " | ".join(shown.columns) + " |"]
            lines += ["|" + "---|" * len(shown.columns)]
            lines += ["| " + " | ".join(row) + " |" for row in shown.itertuples(index=False)]
        return SearchResult(
            chunk_id=f"analytics:{self.function}",
            doc_id=self.doc_id,
            title=self.title,
            heading_path=[self.title, "query result"],
            text="\n".join(lines),
            score=1.0,
        )

    def to_answer(self) -> Answer:
        return Answer(self.answer_text(), [self.doc_id], [self.evidence()])


def _result(tickets: Tickets, function: str, params: dict, description: str, mask) -> QueryResult:
    rows = tickets.frame[mask].sort_values("ticket_id")
    return QueryResult(function, params, description, rows, tickets.doc_id, tickets.title)


def count_by_error_code(tickets: Tickets, error_code: str) -> QueryResult:
    """Tickets whose error_code is, or whose subject mentions, the given code (E-1234)."""
    code = str(error_code).strip().upper()
    if not _ERROR_CODE.match(code):
        raise AnalyticsError(f"error_code must look like E-1234, got {error_code!r}")
    frame = tickets.frame
    mask = (frame["error_code"].str.upper() == code) | frame["subject"].str.upper().str.contains(
        code, regex=False
    )
    return _result(
        tickets, "count_by_error_code", {"error_code": code}, f"mention error code {code}", mask
    )


def list_tickets(
    tickets: Tickets, priority: str | None = None, status: str | None = None
) -> QueryResult:
    """Tickets with the given priority (P1-P4) and/or status (open, pending, solved, closed)."""
    frame = tickets.frame
    mask = pd.Series(True, index=frame.index)
    params: dict[str, str] = {}
    parts: list[str] = []
    if priority:
        value = str(priority).strip().upper()
        known = sorted(frame["priority"].unique())
        if not _PRIORITY.match(value) or value not in known:
            raise AnalyticsError(f"priority must be one of {', '.join(known)}, got {priority!r}")
        mask &= frame["priority"] == value
        params["priority"] = value
        parts.append(f"priority {value}")
    if status:
        value = str(status).strip().lower()
        known = sorted(frame["status"].str.lower().unique())
        if value not in known:
            raise AnalyticsError(f"status must be one of {', '.join(known)}, got {status!r}")
        mask &= frame["status"].str.lower() == value
        params["status"] = value
        parts.append(f"status {value}")
    if not params:
        raise AnalyticsError("list_tickets needs a priority, a status, or both")
    return _result(tickets, "list_tickets", params, "have " + " and ".join(parts), mask)


# The only functions the router may call: (function, accepted params, required params).
QUERY_FUNCTIONS: dict[str, tuple[Callable[..., QueryResult], frozenset[str], frozenset[str]]] = {
    "count_by_error_code": (
        count_by_error_code,
        frozenset({"error_code"}),
        frozenset({"error_code"}),
    ),
    "list_tickets": (list_tickets, frozenset({"priority", "status"}), frozenset()),
}


def run_query(tickets: Tickets, function: str, params: dict[str, Any]) -> QueryResult:
    """Look up `function` in QUERY_FUNCTIONS and call it with validated keyword params."""
    if function not in QUERY_FUNCTIONS:
        raise AnalyticsError(f"unknown query function {function!r}")
    func, allowed, required = QUERY_FUNCTIONS[function]
    unknown = set(params) - allowed
    if unknown:
        raise AnalyticsError(f"{function} does not take {', '.join(sorted(unknown))}")
    clean = {k: v for k, v in params.items() if v not in (None, "")}
    missing = required - set(clean)
    if missing:
        raise AnalyticsError(f"{function} needs {', '.join(sorted(missing))}")
    if not all(isinstance(v, str) for v in clean.values()):
        raise AnalyticsError("query parameters must be text")
    return func(tickets, **clean)
