"""Tests for the ticket query functions, run against the real support ticket export."""

import pytest

from askfauxdesk.analytics import (
    AnalyticsError,
    Tickets,
    count_by_error_code,
    list_tickets,
    load_tickets,
    run_query,
)


@pytest.fixture(scope="module")
def tickets() -> Tickets:
    return load_tickets("Context-folder/corpus", "Context-folder/metadata.json")


def test_loads_all_tickets_with_doc_id_from_metadata(tickets: Tickets) -> None:
    assert len(tickets.frame) == 50
    assert tickets.doc_id == "D16"
    assert "error_code" in tickets.frame.columns


def test_count_by_error_code(tickets: Tickets) -> None:
    result = count_by_error_code(tickets, " e-4290 ")  # normalised to E-4290

    assert result.count == 8
    assert result.ticket_ids == sorted(result.ticket_ids)
    assert result.answer_text().startswith("8 tickets mention error code E-4290: TCK-")
    assert result.answer_text().endswith("[D16].")


def test_unknown_error_code_is_a_valid_zero(tickets: Tickets) -> None:
    result = count_by_error_code(tickets, "E-9999")
    assert result.count == 0
    assert result.answer_text() == (
        "No tickets in the support ticket export mention error code E-9999 [D16]."
    )


@pytest.mark.parametrize("bad", ["4290", "E4290", "E-42901", "429 errors"])
def test_error_code_format_is_checked(tickets: Tickets, bad: str) -> None:
    with pytest.raises(AnalyticsError, match="E-1234"):
        count_by_error_code(tickets, bad)


def test_list_by_priority_and_status(tickets: Tickets) -> None:
    frame = tickets.frame
    expected = frame[(frame["priority"] == "P1") & (frame["status"] == "open")]

    result = list_tickets(tickets, priority="p1", status="Open")

    assert result.count == len(expected) > 0
    assert set(result.ticket_ids) == set(expected["ticket_id"])
    assert result.params == {"priority": "P1", "status": "open"}
    assert "have priority P1 and status open" in result.answer_text()


def test_list_by_status_only(tickets: Tickets) -> None:
    assert list_tickets(tickets, status="pending").count == 9


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "needs a priority"),
        ({"priority": "P9"}, "priority must be"),
        ({"status": "x"}, "status"),
    ],
)
def test_list_tickets_validates(tickets: Tickets, kwargs: dict, message: str) -> None:
    with pytest.raises(AnalyticsError, match=message):
        list_tickets(tickets, **kwargs)


def test_evidence_contains_the_query_and_every_matching_row(tickets: Tickets) -> None:
    result = count_by_error_code(tickets, "E-1003")
    evidence = result.evidence()

    assert evidence.doc_id == "D16"
    assert "Query: count_by_error_code(error_code=E-1003)" in evidence.text
    assert "Matching tickets: 3" in evidence.text
    assert all(tid in evidence.text for tid in result.ticket_ids)

    answer = result.to_answer()
    assert answer.cited_doc_ids == ["D16"] and answer.chunks == [evidence]


@pytest.mark.parametrize(
    ("function", "params", "message"),
    [
        ("drop_table", {}, "unknown query function"),
        ("__import__", {"name": "os"}, "unknown query function"),
        ("count_by_error_code", {"error_code": "E-4290", "sql": "1=1"}, "does not take sql"),
        ("count_by_error_code", {}, "needs error_code"),
        ("list_tickets", {"priority": 1}, "must be text"),
    ],
)
def test_run_query_only_runs_allow_listed_functions(
    tickets: Tickets, function: str, params: dict, message: str
) -> None:
    with pytest.raises(AnalyticsError, match=message):
        run_query(tickets, function, params)


def test_run_query_ignores_empty_optional_params(tickets: Tickets) -> None:
    result = run_query(tickets, "list_tickets", {"priority": None, "status": "open"})
    assert result.params == {"status": "open"}
