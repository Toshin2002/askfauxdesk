"""Tests for the question router and how the answer eval uses it.

Fake LLMs everywhere except `test_real_router_*` (marker `llm`: 2 calls to the router
model; run with `uv run --env-file .env pytest`, skipped without LLM_API_KEY).
"""

import json
import os
from pathlib import Path

import pytest

from askfauxdesk.analytics import load_tickets
from askfauxdesk.evaluation import (
    CachedChatModel,
    EvalQuestion,
    LLMCache,
    build_markdown_report,
    evaluate_answers,
    evaluate_retrieval,
)
from askfauxdesk.generation import LLMError
from askfauxdesk.retrieval import SearchResult
from askfauxdesk.roles import expand_role
from askfauxdesk.router import (
    DOCUMENT_QA,
    TICKET_ANALYTICS,
    Route,
    RouteError,
    answer_by_route,
    parse_route,
    route_question,
    router_from_env,
)

SUPPORT = expand_role("support")


def load() -> object:
    return load_tickets("Context-folder/corpus", "Context-folder/metadata.json")


class FakeLLM:
    provider = "fake"

    def __init__(self, reply: str | Exception, model: str = "fake-router") -> None:
        self.reply, self.model = reply, model
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


ANALYTICS_REPLY = json.dumps(
    {
        "route": "ticket_analytics",
        "function": "count_by_error_code",
        "params": {"error_code": "E-4290"},
    }
)

# --------------------------------------------------------------------------- parsing


def test_parse_analytics_route_with_surrounding_text() -> None:
    route = parse_route(f"Sure:\n{ANALYTICS_REPLY}\n")
    assert route == Route(TICKET_ANALYTICS, "count_by_error_code", {"error_code": "E-4290"})


def test_parse_document_route() -> None:
    assert parse_route('{"route": "document_qa"}') == Route(DOCUMENT_QA)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("document_qa", "no JSON"),
        ('{"route": "sql"}', "unknown route"),
        ('{"route": "ticket_analytics", "function": "eval"}', "unknown query function"),
        (
            '{"route": "ticket_analytics", "function": "list_tickets", "params": {"priority": 1}}',
            "text values",
        ),
        ('{"route": "ticket_analytics",', "no JSON"),
    ],
)
def test_parse_rejects_anything_unexpected(reply: str, message: str) -> None:
    with pytest.raises(RouteError, match=message):
        parse_route(reply)


@pytest.mark.parametrize("reply", ["not json", LLMError("rate limit")])
def test_router_falls_back_to_document_qa(reply) -> None:
    route = route_question("How many tickets mention E-4290?", FakeLLM(reply))
    assert route.route == DOCUMENT_QA
    assert route.note.startswith("router fallback:")


# --------------------------------------------------------------------------- answering


def test_analytics_route_answers_from_the_csv_without_an_llm() -> None:
    route, answer = answer_by_route(parse_route(ANALYTICS_REPLY), load, SUPPORT)

    assert route.route == TICKET_ANALYTICS
    assert answer is not None
    assert answer.answer.startswith("8 tickets mention error code E-4290")
    assert answer.cited_doc_ids == ["D16"]


def test_document_route_does_not_load_the_csv() -> None:
    def must_not_load():
        raise AssertionError("CSV loaded for a document question")

    route, answer = answer_by_route(Route(DOCUMENT_QA), must_not_load, SUPPORT)
    assert (route.route, answer) == (DOCUMENT_QA, None)


def test_invalid_query_params_fall_back_to_document_qa() -> None:
    bad = Route(TICKET_ANALYTICS, "list_tickets", {"priority": "P9"})
    route, answer = answer_by_route(bad, load, SUPPORT)
    assert answer is None
    assert route.route == DOCUMENT_QA
    assert "analytics fallback: priority must be" in route.note


@pytest.mark.parametrize("role", ["public", "employee", "sales", "hr"])
def test_ticket_queries_are_refused_for_roles_without_access(role: str) -> None:
    # D16 (the ticket export) allows support and engineering only.
    route, answer = answer_by_route(parse_route(ANALYTICS_REPLY), load, expand_role(role))
    assert answer is None
    assert route.route == DOCUMENT_QA
    assert route.note == "analytics fallback: not allowed for this role"


@pytest.mark.parametrize("role", ["support", "engineering"])
def test_ticket_queries_run_for_allowed_roles(role: str) -> None:
    _, answer = answer_by_route(parse_route(ANALYTICS_REPLY), load, expand_role(role))
    assert answer is not None


def test_router_model_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("ROUTER_MODEL", raising=False)
    llm = router_from_env()
    assert (llm.model, llm.reasoning_effort) == ("openai/gpt-oss-20b", "low")


# --------------------------------------------------------------------------- evaluation

AGGREGATION = EvalQuestion(
    "Q38",
    "How many tickets mention E-4290?",
    "aggregation",
    ("D16",),
    asking_role="support",
    expected_answer="8",
)
LOOKUP = EvalQuestion(
    "Q01", "What is the refund window?", "simple_lookup", ("D09",), expected_answer="30 days"
)
CHUNK = SearchResult("c1", "D09", "Refund Policy", [], "Refunds within 30 days.", 0.7)


class RoutingFake:
    """Router that sends ticket questions to count_by_error_code, the rest to documents."""

    provider, model = "fake", "fake-router"

    def complete(self, system: str, user: str) -> str:
        return ANALYTICS_REPLY if "tickets" in user else '{"route": "document_qa"}'


def test_answer_eval_routes_aggregation_questions_to_the_query(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "cache.json")
    generator = CachedChatModel(FakeLLM("Within 30 days [D09].", model="gen"), cache)
    judge = CachedChatModel(
        FakeLLM('{"correct": 1, "faithful": 1, "reason": "ok"}', model="judge"), cache
    )
    router = CachedChatModel(RoutingFake(), cache)
    searched: list[str] = []

    def search(question: str, k: int, role: str) -> list[SearchResult]:
        searched.append(question)
        return [CHUNK]

    report = evaluate_answers(
        [AGGREGATION, LOOKUP], search, generator, judge, 5, {}, router=router, tickets_loader=load
    )

    agg, lookup = report.questions
    assert agg.route == TICKET_ANALYTICS
    assert agg.route_note == "count_by_error_code(error_code=E-4290)"
    assert agg.answer.startswith("8 tickets")
    assert agg.retrieved_doc_ids == ["D16"] and agg.llm_ms is None  # no generation call
    assert lookup.route == DOCUMENT_QA
    assert searched == ["What is the refund window?"]  # only the document question searched
    assert generator.calls == 1 and router.calls == 2
    assert report.llm_calls == 1 + 2 + 2  # generation + judge x2 + router x2
    assert "Query: count_by_error_code(error_code=E-4290)" in judge.llm.prompts[0]

    markdown = build_markdown_report(evaluate_retrieval([LOOKUP], search, 5, {}), report)
    assert "## Router" in markdown
    assert "| Q38 | aggregation | ticket_analytics | count_by_error_code(error_code=E-4290) |" in (
        markdown
    )


# --------------------------------------------------------------------------- real LLM


@pytest.mark.llm
def test_real_router_sends_counting_questions_to_ticket_analytics() -> None:
    if not os.environ.get("LLM_API_KEY"):
        pytest.skip("LLM_API_KEY not set; run: uv run --env-file .env pytest")
    router = router_from_env()

    count = route_question("How many tickets mention E-4290?", router)
    assert count.route == TICKET_ANALYTICS, count.note
    assert count.function == "count_by_error_code"
    assert (count.params.get("error_code") or "").upper() == "E-4290"

    doc = route_question("What is the refund window for annual plans?", router)
    assert doc.route == DOCUMENT_QA, doc.note
