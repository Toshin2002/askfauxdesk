"""Decide how to answer a question: from the documents, or by querying the ticket CSV.

One call to a small LLM classifies the question and, for ticket analytics, picks one of
the predefined query functions in analytics.QUERY_FUNCTIONS and its parameters, as JSON.
The reply is treated as data: only an allow-listed function name and validated text
parameters are used. Anything unexpected falls back to document_qa, the normal pipeline.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from askfauxdesk.analytics import QUERY_FUNCTIONS, AnalyticsError, Tickets, run_query
from askfauxdesk.generation import DEFAULT_PROVIDER, Answer, ChatModel, LLMClient, LLMError
from askfauxdesk.roles import can_see

DOCUMENT_QA = "document_qa"
TICKET_ANALYTICS = "ticket_analytics"
# Same small model as the question rewriter; override with ROUTER_MODEL in .env.
DEFAULT_ROUTER_MODEL = "openai/gpt-oss-20b"
ROUTER_MAX_TOKENS = 1024  # includes the model's (low-effort) reasoning

ROUTER_SYSTEM = """\
You route questions for a help assistant of the company Fauxdesk. Choose one route:

- ticket_analytics: the question asks to COUNT or LIST support tickets from the support \
ticket export, filtered by an error code, a priority, or a status. Examples: "How many \
tickets mention E-4290?", "Which P1 tickets are still open?", "List the pending tickets".
- document_qa: everything else, including questions about what an error code means or \
how to fix it, policies, plans, prices, and procedures.

For ticket_analytics, also choose one function and its parameters:
- count_by_error_code: {"error_code": "E-1234"}
- list_tickets: {"priority": "P1".."P4" or null, "status": "open" | "pending" | \
"solved" | "closed" or null} (at least one of them)

Reply with JSON only, no other text:
{"route": "ticket_analytics", "function": "<name>", "params": {...}}
or
{"route": "document_qa"}"""


class RouteError(ValueError):
    """The router's reply is not a valid route."""


@dataclass
class Route:
    route: str  # DOCUMENT_QA or TICKET_ANALYTICS
    function: str | None = None
    params: dict[str, str | None] = field(default_factory=dict)
    note: str = ""  # why we fell back to document_qa, if we did


def parse_route(reply: str) -> Route:
    """The first JSON object in the reply, checked against the allowed routes/functions."""
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        raise RouteError("no JSON object in the router reply")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as err:
        raise RouteError(f"router reply is not valid JSON: {err}") from err
    if not isinstance(data, dict):
        raise RouteError("router reply is not a JSON object")
    route = data.get("route")
    if route == DOCUMENT_QA:
        return Route(DOCUMENT_QA)
    if route != TICKET_ANALYTICS:
        raise RouteError(f"unknown route {route!r}")
    function = data.get("function")
    if function not in QUERY_FUNCTIONS:
        raise RouteError(f"unknown query function {function!r}")
    params = data.get("params") or {}
    if not isinstance(params, dict) or not all(
        isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in params.items()
    ):
        raise RouteError("params must be an object of text values")
    return Route(TICKET_ANALYTICS, function, params)


def route_question(question: str, llm: ChatModel) -> Route:
    """Classify `question`; on any LLM or parsing problem, fall back to document_qa."""
    try:
        return parse_route(llm.complete(ROUTER_SYSTEM, f"Question: {question.strip()}"))
    except (LLMError, RouteError) as err:
        return Route(DOCUMENT_QA, note=f"router fallback: {err}")


def answer_by_route(
    route: Route, tickets_loader, roles: Sequence[str]
) -> tuple[Route, Answer | None]:
    """For ticket_analytics, run the chosen query and return its Answer.

    `roles` is the user's expanded role set: the ticket CSV is queried only if its
    allowed_roles (metadata.json) overlap it, the same rule as the SQL filter on chunks.
    Returns (route, None) for document_qa, or (document_qa fallback route, None) when the
    query can't or may not run: the caller then uses the normal (role-filtered) document
    pipeline. `tickets_loader` is called only for ticket_analytics routes.
    """
    if route.route != TICKET_ANALYTICS:
        return route, None
    try:
        tickets: Tickets = tickets_loader()
        if not can_see(tickets.allowed_roles, list(roles)):
            return Route(DOCUMENT_QA, note="analytics fallback: not allowed for this role"), None
        result = run_query(tickets, route.function or "", route.params)
    except (AnalyticsError, OSError) as err:
        return Route(DOCUMENT_QA, note=f"analytics fallback: {err}"), None
    return route, result.to_answer()


def router_from_env() -> LLMClient:
    """The small routing model: ROUTER_MODEL (default gpt-oss-20b), same provider and key."""
    return LLMClient(
        provider=os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER,
        model=os.environ.get("ROUTER_MODEL") or DEFAULT_ROUTER_MODEL,
        api_key=os.environ.get("LLM_API_KEY", ""),
        max_tokens=ROUTER_MAX_TOKENS,
        reasoning_effort="low",
    )
