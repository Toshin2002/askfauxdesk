"""Tests for deciding when a question needs superseded (historical) document versions."""

from datetime import date

import pytest

from askfauxdesk.history import Supersession, decide, question_dates

REFUND_V2 = Supersession("D09", "D08", date(2026, 3, 1))  # as in metadata.json


@pytest.mark.parametrize(
    ("text", "dates"),
    [
        ("bought on 2025-11-10", [date(2025, 11, 10)]),
        ("I bought it on 10 November 2025.", [date(2025, 11, 10)]),
        ("purchased 3rd Feb, 2026", [date(2026, 2, 3)]),
        ("ordered on November 10, 2025", [date(2025, 11, 10)]),
        ("ordered Sept. 4 2025", [date(2025, 9, 4)]),
        ("signed up in February 2026", [date(2026, 2, 28)]),  # whole month: its last day
        ("signed up in 2025", [date(2025, 12, 31)]),  # whole year: its last day
        ("from 2025-01-02 to 5 March 2026", [date(2025, 1, 2), date(2026, 3, 5)]),
        ("What is the refund window?", []),
        ("31 February 2026 or 2026-13-01", []),  # impossible dates are skipped
        ("Pricing for 25 agents", []),  # a number, not a year
    ],
)
def test_question_dates(text: str, dates: list[date]) -> None:
    assert question_dates(text) == dates


@pytest.mark.parametrize(
    "question",
    [
        "I bought an annual plan on 10 November 2025, can I get a refund?",
        "We purchased in January 2026; what refund policy applies?",
        "Our plan started in 2025. What was the refund window then?",
    ],
)
def test_dates_before_a_newer_version_include_superseded(question: str) -> None:
    decision = decide(question, [REFUND_V2])
    assert decision.include_superseded
    assert "before D09 took effect on 2026-03-01 (it supersedes D08)" in decision.reason


@pytest.mark.parametrize(
    "question",
    [
        "What is the refund window?",  # no date: current documents only
        "I bought an annual plan on 2 March 2026; can I get a refund?",  # after v2
        "Signed up in March 2026",  # the month ends after 2026-03-01
        "What changed in 2026?",  # the year ends after 2026-03-01
    ],
)
def test_otherwise_superseded_stays_excluded(question: str) -> None:
    assert not decide(question, [REFUND_V2]).include_superseded


def test_no_supersessions_means_nothing_to_include() -> None:
    assert not decide("bought on 1 January 2020", []).include_superseded
