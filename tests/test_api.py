"""API tests over HTTP with httpx (Starlette's TestClient is an httpx.Client).

The real Pipeline runs with fakes for the embedder, database, LLMs and reranker, so
these are offline, fast and make no LLM calls.
"""

import json
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime, timedelta

import jwt
import psycopg
import pytest
from fastapi.testclient import TestClient

from askfauxdesk import auth, history, ingest, retrieval, store
from askfauxdesk.api import create_app
from askfauxdesk.generation import LLMError
from askfauxdesk.pipeline import Pipeline
from askfauxdesk.retrieval import SearchResult
from askfauxdesk.roles import expand_role

SECRET = "test-secret-" + "x" * 40

CHUNKS = [
    SearchResult(
        chunk_id="c1",
        doc_id="D09",
        title="Refund Policy (v2)",
        heading_path=["Refund Policy (v2)", "Annual plans"],
        text="Refund Policy (v2) > Annual plans\n\nAnnual plans: full refund within 30 days.",
        score=0.9,
        effective_date=date(2026, 3, 1),
    ),
    SearchResult(
        chunk_id="c2",
        doc_id="D06",
        title="FAQ",
        heading_path=["FAQ"],
        text="FAQ\n\nAsk support for refunds.",
        score=0.4,
    ),
]


# --------------------------------------------------------------------------- fakes


class FakeEmbedder:
    model_name = "fake-embedder"

    def embed_query(self, text: str) -> list[float]:
        return [0.0]


class FakeConnection:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def __enter__(self) -> "FakeConnection":
        if self.fail:
            raise psycopg.OperationalError("connection refused")
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str) -> None:
        return None


class FakeLLM:
    def __init__(self, model: str, reply: str, error: bool = False) -> None:
        self.model = model
        self.reply = reply
        self.error = error
        self.calls: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        if self.error:
            raise LLMError("LLM rate limit reached (free tier); wait a minute and retry")
        return self.reply

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.calls.append(user)
        if self.error:
            raise LLMError("LLM rate limit reached (free tier); wait a minute and retry")
        words = self.reply.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "


class FakeReranker:
    model_name = "fake-reranker"

    def __init__(self, score: float) -> None:
        self.value = score

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [self.value] * len(texts)


class Fakes:
    """Everything the test pipeline uses; tests inspect and tweak it."""

    def __init__(self) -> None:
        self.llm = FakeLLM("fake-120b", "Annual plans can be refunded within 30 days [D09].")
        self.router = FakeLLM("fake-router", '{"route": "document_qa"}')
        self.rewriter = FakeLLM("fake-rewriter", "How much does the Enterprise plan cost?")
        self.searched_roles: list[list[str]] = []
        self.searched_queries: list[str] = []
        self.db_down = False
        self.factory_calls = 0
        self.reranker: FakeReranker | None = None
        self.threshold: float | None = None

    def pipeline(self) -> Pipeline:
        self.factory_calls += 1
        return Pipeline(
            embedder=FakeEmbedder(),
            llm=self.llm,
            router_llm=self.router,
            rewriter=self.rewriter,
            reranker=self.reranker,
            threshold=self.threshold,
            connect=lambda: FakeConnection(fail=self.db_down),
        )


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Fakes:
    f = Fakes()

    def fake_search(conn, query, vector, k, mode, roles, include_superseded=False):
        f.searched_roles.append(list(roles))
        f.searched_queries.append(query)
        return CHUNKS[:k]

    monkeypatch.setattr(retrieval, "search_embedded", fake_search)
    monkeypatch.setattr(history, "load_supersessions", lambda conn: [])
    return f


@pytest.fixture
def client(fakes: Fakes) -> Iterator[TestClient]:
    with TestClient(create_app(fakes.pipeline, secret=SECRET)) as c:  # runs startup
        yield c


def bearer(role: str = "public", admin: bool = False, secret: str = SECRET, **kw) -> dict:
    return {"Authorization": f"Bearer {auth.issue_token(role, secret, admin=admin, **kw)}"}


def sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# --------------------------------------------------------------------------- startup, health


def test_models_load_once_at_startup(client: TestClient, fakes: Fakes) -> None:
    for _ in range(3):
        assert (
            client.post("/search", json={"query": "refunds"}, headers=bearer()).status_code == 200
        )
    assert fakes.factory_calls == 1


def test_health_needs_no_token_and_reports_db_and_models(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["database"] == "ok" and body["models_loaded"]
    assert body["models"]["embedding"] == "fake-embedder"
    assert body["models"]["llm"] == "fake-120b"


def test_health_is_503_when_the_database_is_down(client: TestClient, fakes: Fakes) -> None:
    fakes.db_down = True
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["database"] == "unavailable (OperationalError)"


def test_startup_fails_without_a_jwt_secret(fakes: Fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(auth.AuthConfigError), TestClient(create_app(fakes.pipeline)):
        pass


# --------------------------------------------------------------------------- auth


@pytest.mark.parametrize("path", ["/ask", "/ask/stream", "/search"])
def test_endpoints_need_a_token(client: TestClient, path: str) -> None:
    body = {"query": "x"} if path == "/search" else {"question": "x"}
    response = client.post(path, json=body)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_token_signed_with_another_secret_is_rejected(client: TestClient) -> None:
    headers = bearer("hr", secret="someone-elses-secret-" + "y" * 40)
    response = client.post("/ask", json={"question": "salary bands?"}, headers=headers)
    assert response.status_code == 401
    assert "Signature verification failed" in response.json()["detail"]


def test_expired_token_is_rejected(client: TestClient) -> None:
    past = datetime.now(UTC) - timedelta(hours=2)
    response = client.post(
        "/ask", json={"question": "x"}, headers=bearer("hr", ttl_seconds=60, now=past)
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "token has expired"


def test_edited_role_claim_breaks_the_signature(client: TestClient) -> None:
    token = auth.issue_token("public", SECRET)
    header, _, signature = token.split(".")
    claims = jwt.decode(token, options={"verify_signature": False})
    claims["role"] = "hr"  # the attack: keep the signature, promote the role
    payload = jwt.encode(claims, "z" * 40, algorithm="HS256").split(".")[1]  # only payload used
    forged = f"{header}.{payload}.{signature}"
    response = client.post(
        "/ask", json={"question": "x"}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert response.status_code == 401


def test_unsigned_alg_none_token_is_rejected(client: TestClient) -> None:
    claims = {"iss": auth.ISSUER, "sub": "x", "role": "hr", "iat": 0, "exp": 2**31}
    token = jwt.encode(claims, None, algorithm="none")
    response = client.post(
        "/ask", json={"question": "x"}, headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 401


def test_role_in_the_request_body_is_rejected(client: TestClient, fakes: Fakes) -> None:
    response = client.post(
        "/ask", json={"question": "salary bands?", "role": "hr"}, headers=bearer("public")
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"
    assert fakes.llm.calls == []


def test_search_uses_the_role_from_the_token(client: TestClient, fakes: Fakes) -> None:
    response = client.post("/search", json={"query": "salary bands"}, headers=bearer("hr"))
    assert response.status_code == 200
    assert response.json()["role"] == "hr"
    assert fakes.searched_roles == [expand_role("hr")]


# --------------------------------------------------------------------------- /ask


def test_ask_returns_answer_citations_and_latency(client: TestClient, fakes: Fakes) -> None:
    response = client.post(
        "/ask", json={"question": "What is the refund window?"}, headers=bearer("employee")
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Annual plans can be refunded within 30 days [D09]."
    assert body["citations"] == [
        {"doc_id": "D09", "title": "Refund Policy (v2)", "location": "Annual plans"}
    ]
    assert body["route"] == "document_qa"
    assert set(body["latency_ms"]) >= {"route", "embed", "search", "LLM", "total"}
    assert fakes.searched_roles == [expand_role("employee")]
    assert len(fakes.llm.calls) == 1 and fakes.rewriter.calls == []  # no history: no rewrite


def test_ask_with_history_rewrites_the_question(client: TestClient, fakes: Fakes) -> None:
    history_turns = [
        {"role": "user", "content": "Which plan has SSO?"},
        {"role": "assistant", "content": "The Enterprise plan [D02]."},
    ]
    response = client.post(
        "/ask",
        json={"question": "how much does it cost?", "history": history_turns},
        headers=bearer(),
    )
    assert response.status_code == 200
    assert response.json()["standalone_question"] == "How much does the Enterprise plan cost?"
    assert fakes.searched_queries == ["How much does the Enterprise plan cost?"]
    assert "rewrite" in response.json()["latency_ms"]


def test_ask_llm_error_is_502(client: TestClient, fakes: Fakes) -> None:
    fakes.llm.error = True
    response = client.post("/ask", json={"question": "refunds?"}, headers=bearer())
    assert response.status_code == 502
    assert "rate limit" in response.json()["detail"]


def test_ask_rejects_an_empty_question(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "   "}, headers=bearer())
    assert response.status_code == 422


def test_relevance_gate_refuses_without_the_llm(fakes: Fakes) -> None:
    fakes.reranker, fakes.threshold = FakeReranker(score=0.01), 0.04
    with TestClient(create_app(fakes.pipeline, secret=SECRET)) as client:
        response = client.post("/ask", json={"question": "WhatsApp price?"}, headers=bearer())
    body = response.json()
    assert body["answer"] == "I don't know based on the available documents."
    assert body["gate"] == {"best_score": 0.01, "threshold": 0.04, "refused": True}
    assert fakes.llm.calls == []


# --------------------------------------------------------------------------- /ask/stream


def test_stream_sends_meta_tokens_then_done(client: TestClient, fakes: Fakes) -> None:
    response = client.post("/ask/stream", json={"question": "refunds?"}, headers=bearer())
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response.text)

    names = [name for name, _ in events]
    assert names[0] == "meta" and names[-1] == "done"
    assert set(names[1:-1]) == {"token"} and len(names) > 3  # several pieces
    streamed = "".join(data["text"] for name, data in events if name == "token")
    done = events[-1][1]
    assert streamed == done["answer"] == "Annual plans can be refunded within 30 days [D09]."
    assert done["citations"][0]["doc_id"] == "D09"
    assert done["time_to_first_token_ms"] <= done["latency_ms"]["total"]


def test_stream_reports_llm_errors_as_an_event(client: TestClient, fakes: Fakes) -> None:
    fakes.llm.error = True
    response = client.post("/ask/stream", json={"question": "refunds?"}, headers=bearer())
    events = sse_events(response.text)
    assert [name for name, _ in events] == ["meta", "error"]
    assert "rate limit" in events[-1][1]["message"]


# --------------------------------------------------------------------------- /admin/reindex


def test_reindex_needs_an_admin_token(client: TestClient) -> None:
    assert client.post("/admin/reindex", headers=bearer("executive")).status_code == 403


def test_reindex_reuses_the_loaded_embedder(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = {}

    def fake_index(conn, documents, model_name, make_embedder):
        used["embedder"], used["model"] = make_embedder(), model_name
        return store.IndexReport(updated=["D09"], unchanged=["D01"], chunks_written=4)

    monkeypatch.setattr(ingest, "load_corpus", lambda corpus, metadata: ["doc"])
    monkeypatch.setattr(store, "index_corpus", fake_index)
    response = client.post("/admin/reindex", headers=bearer("public", admin=True))
    assert response.status_code == 200
    assert response.json()["updated"] == ["D09"] and response.json()["chunks_written"] == 4
    assert isinstance(used["embedder"], FakeEmbedder) and used["model"] == "fake-embedder"


def test_second_reindex_while_one_runs_is_409(client: TestClient) -> None:
    pipeline = client.app.state.pipeline
    with pipeline.reindex_lock:
        response = client.post("/admin/reindex", headers=bearer(admin=True))
    assert response.status_code == 409


# --------------------------------------------------------------------------- auth module


def test_token_round_trip() -> None:
    user = auth.verify_token(auth.issue_token("hr", SECRET, subject="alice", admin=True), SECRET)
    assert user == auth.User(subject="alice", role="hr", admin=True)
    assert user.roles == expand_role("hr")


def test_unknown_role_cannot_be_issued() -> None:
    with pytest.raises(auth.AuthError):
        auth.issue_token("superuser", SECRET)


def test_short_secret_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET", "short")
    with pytest.raises(auth.AuthConfigError):
        auth.secret_from_env()


# --------------------------------------------------------------------------- observability


def test_every_response_has_a_request_id(client: TestClient) -> None:
    generated = client.get("/health").headers["x-request-id"]
    assert len(generated) == 32
    echoed = client.get("/health", headers={"X-Request-ID": "my-trace-123"})
    assert echoed.headers["x-request-id"] == "my-trace-123"
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert unsafe.headers["x-request-id"] != "bad id\nwith newline"  # replaced, not echoed


def _json_logs(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def test_logs_are_json_lines_with_request_id_user_and_stages(
    client: TestClient, fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes.llm.last_usage = (1200, 80)
    capsys.readouterr()  # drop startup logs
    response = client.post(
        "/ask",
        json={"question": "refund window?"},
        headers={**bearer("hr"), "X-Request-ID": "req-42"},
    )
    assert response.status_code == 200
    logs = _json_logs(capsys.readouterr().err)

    assert logs and all(entry["request_id"] == "req-42" for entry in logs)
    stages = {e["stage"]: e for e in logs if e["event"] == "stage"}
    assert list(stages) == ["route", "retrieve", "generate"]
    assert stages["retrieve"]["chunk_ids"] == ["c1", "c2"]
    assert stages["retrieve"]["scores"] == [0.9, 0.4]
    assert stages["generate"]["input_tokens"] == 1200
    assert stages["generate"]["output_tokens"] == 80
    assert stages["generate"]["cost_usd"] == pytest.approx((1200 * 0.33 + 80 * 0.71) / 1e6)
    assert stages["generate"]["cited_doc_ids"] == ["D09"]
    request_line = logs[-1]
    assert request_line["event"] == "request" and request_line["status"] == 200
    assert request_line["user"] == "dev-user" and request_line["role"] == "hr"


@pytest.fixture(scope="module")
def spans():
    """Collect finished spans in memory (the global provider can only be set once)."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


def test_stream_request_is_one_trace_with_a_span_per_stage(client: TestClient, spans) -> None:
    spans.clear()
    history_turns = [{"role": "user", "content": "Which plan has SSO?"}]
    response = client.post(
        "/ask/stream",
        json={"question": "how much?", "history": history_turns},
        headers={**bearer(), "X-Request-ID": "req-stream"},
    )
    assert response.status_code == 200
    ours = {"ask_stream", "rewrite", "route", "retrieve", "generate"}
    finished = {s.name: s for s in spans.get_finished_spans()}
    assert ours <= set(finished)  # FastAPI adds its own request spans to the same trace
    root = finished["ask_stream"]
    assert root.attributes["request_id"] == "req-stream"
    for name in ("rewrite", "route", "retrieve", "generate"):
        span = finished[name]
        assert span.context.trace_id == root.context.trace_id  # same trace
        assert span.parent.span_id == root.context.span_id  # child of the request span
    assert list(finished["retrieve"].attributes["chunk_ids"]) == ["c1", "c2"]
    assert finished["generate"].attributes["stream"] is True


# --------------------------------------------------------------------------- rate limit


def test_rate_limit_per_user_returns_429_with_retry_after(fakes: Fakes) -> None:
    from askfauxdesk.api import RateLimiter

    with TestClient(
        create_app(fakes.pipeline, secret=SECRET, rate_limiter=RateLimiter(limit=2))
    ) as client:
        alice = {"Authorization": f"Bearer {auth.issue_token('public', SECRET, subject='alice')}"}
        bob = {"Authorization": f"Bearer {auth.issue_token('public', SECRET, subject='bob')}"}
        body = {"query": "refunds"}
        assert client.post("/search", json=body, headers=alice).status_code == 200
        assert client.post("/search", json=body, headers=alice).status_code == 200
        limited = client.post("/search", json=body, headers=alice)
        assert limited.status_code == 429
        assert 1 <= int(limited.headers["retry-after"]) <= 60
        assert client.post("/search", json=body, headers=bob).status_code == 200  # own bucket
        assert client.get("/health").status_code == 200  # health is never limited


def test_rate_limiter_window_slides() -> None:
    from askfauxdesk.api import RateLimiter

    now = [0.0]
    limiter = RateLimiter(limit=2, window=60, clock=lambda: now[0])
    assert limiter.check("u") is None and limiter.check("u") is None
    assert limiter.check("u") == pytest.approx(60)
    now[0] = 30.0
    assert limiter.check("u") == pytest.approx(30)  # oldest hit leaves the window at t=60
    now[0] = 60.5
    assert limiter.check("u") is None
    assert RateLimiter(limit=0).check("u") is None  # 0 = off
