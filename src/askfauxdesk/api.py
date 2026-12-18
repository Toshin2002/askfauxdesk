"""HTTP API: `uvicorn askfauxdesk.api:app` (or `make serve`).

- Models are loaded once, at startup (the lifespan hook), and shared by every request.
- Every endpoint except /health needs `Authorization: Bearer <JWT>`; the user's role comes
  only from that signed token (see auth.py), never from the request body.
- Endpoints are plain `def`: FastAPI runs them in a thread pool, so CPU-bound model work
  doesn't block the event loop.
- Every response carries an X-Request-ID (taken from the request if valid, else new); it
  appears in every JSON log line of that request, next to the trace id.
- /ask, /ask/stream and /search are rate limited per user (token `sub`):
  RATE_LIMIT_PER_MINUTE (default 10, 0 = off) -> 429 with Retry-After.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from askfauxdesk import auth, observability, store
from askfauxdesk.conversation import Turn
from askfauxdesk.generation import LLMError
from askfauxdesk.ingest import MissingMetadataError
from askfauxdesk.pipeline import Pipeline, Timer, location_of

DEFAULT_CORPUS_DIR = "Context-folder/corpus"
DEFAULT_METADATA_PATH = "Context-folder/metadata.json"
MAX_HISTORY_TURNS = 20
DEFAULT_RATE_LIMIT_PER_MINUTE = 10
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


# --------------------------------------------------------------------------- request bodies
# extra="forbid": unknown fields are rejected (422), so a client sending {"role": "hr"}
# finds out at once that the role can't be set that way.


class ChatTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(min_length=1, max_length=4000)]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Text
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)

    def turns(self) -> list[Turn]:
        return [Turn(t.role, t.content) for t in self.history]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Text
    k: int | None = Field(default=None, ge=1, le=30)


# --------------------------------------------------------------------------- responses


class CitationOut(BaseModel):
    doc_id: str
    title: str
    location: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    route: str
    route_note: str
    standalone_question: str | None
    history_note: str | None
    gate: dict[str, Any] | None
    latency_ms: dict[str, float]


class ChunkOut(BaseModel):
    rank: int
    score: float
    doc_id: str
    title: str
    location: str
    status: str | None
    effective_date: str | None
    text: str


class SearchResponse(BaseModel):
    query: str
    role: str
    retrieval_mode: str
    reranked: bool
    history_note: str | None
    results: list[ChunkOut]
    latency_ms: dict[str, float]


# --------------------------------------------------------------------------- rate limit


class RateLimiter:
    """At most `limit` requests per user in any `window`-second span (sliding window).

    In memory, so it counts per process: fine for our single uvicorn worker. With several
    workers or replicas it would move to a shared store such as Redis.
    """

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic) -> None:
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a request; None if allowed, else seconds until the next one is allowed."""
        if self.limit <= 0:
            return None
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return hits[0] + self.window - now
            hits.append(now)
            return None


def rate_limit_from_env() -> int:
    value = os.environ.get("RATE_LIMIT_PER_MINUTE", "").strip()
    if not value:
        return DEFAULT_RATE_LIMIT_PER_MINUTE
    if not value.isdigit():
        raise ValueError(f"RATE_LIMIT_PER_MINUTE={value!r} must be a whole number (0 = off)")
    return int(value)


# --------------------------------------------------------------------------- request id + logs


class RequestContextMiddleware:
    """Gives each HTTP request a request id, returns it as X-Request-ID, logs the request.

    Plain ASGI (not BaseHTTPMiddleware) so the context also covers a streamed body, and the
    "request" log line is written when the response has really finished.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
        token = observability.new_request_context(request_id)
        start = time.perf_counter()
        status_code = 500

        async def send_with_id(message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers") or [])
                headers.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            observability.log_event(
                "request",
                method=scope.get("method"),
                path=scope.get("path"),
                status=status_code,
                duration_ms=round((time.perf_counter() - start) * 1000, 1),
            )
            observability.reset_request_context(token)


# --------------------------------------------------------------------------- dependencies

bearer = HTTPBearer(auto_error=False)  # we raise our own 401 with a clear message


def get_pipeline(request: Request) -> Pipeline:
    return request.app.state.pipeline


def current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> auth.User:
    unauthorized = {"WWW-Authenticate": "Bearer"}
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token", unauthorized)
    try:
        user = auth.verify_token(credentials.credentials, request.app.state.jwt_secret)
    except auth.AuthError as err:
        observability.log_event("auth_rejected", reason=str(err))
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(err), unauthorized) from err
    observability.update_request_context(user=user.subject, role=user.role)
    return user


def limited_user(request: Request, user: Annotated[auth.User, Depends(current_user)]) -> auth.User:
    """The user, if they are within their rate limit; 429 otherwise."""
    wait = request.app.state.rate_limiter.check(user.subject)
    if wait is not None:
        retry_after = max(1, math.ceil(wait))
        observability.log_event("rate_limited", retry_after_s=retry_after)
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"rate limit: {request.app.state.rate_limiter.limit} requests per minute",
            {"Retry-After": str(retry_after)},
        )
    return user


def admin_user(user: Annotated[auth.User, Depends(current_user)]) -> auth.User:
    if not user.admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admin token required")
    return user


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]
UserDep = Annotated[auth.User, Depends(limited_user)]  # authenticated + rate limited


def _service_error(err: Exception) -> HTTPException:
    if isinstance(err, LLMError):
        return HTTPException(status.HTTP_502_BAD_GATEWAY, f"LLM error: {err}")
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable")


def _sse(event: str, data: dict[str, Any]) -> str:
    """One server-sent event: `event:` line, one-line JSON `data:`, blank line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- app


def create_app(
    pipeline_factory: Callable[[], Pipeline] | None = None,
    secret: str | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """The app; models load when it starts (tests pass a factory with fakes)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        observability.configure_logging()
        tracing = observability.configure_tracing()
        app.state.jwt_secret = secret or auth.secret_from_env()  # fail fast if missing
        app.state.rate_limiter = rate_limiter or RateLimiter(rate_limit_from_env())
        app.state.pipeline = (pipeline_factory or Pipeline.from_env)()  # the slow part
        observability.log_event(
            "startup",
            models=app.state.pipeline.models(),
            tracing=tracing,
            rate_limit_per_minute=app.state.rate_limiter.limit,
        )
        yield

    app = FastAPI(title="AskFauxdesk", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)

    @app.get("/health")
    def health(pipeline: PipelineDep) -> JSONResponse:
        """Is the database reachable and are the models loaded? No token needed."""
        body: dict[str, Any] = {"models": pipeline.models(), "models_loaded": True}
        try:
            pipeline.check_database()
            body["database"] = "ok"
        except (psycopg.Error, store.DatabaseConfigError) as err:
            body["database"] = f"unavailable ({type(err).__name__})"
        healthy = body["database"] == "ok"
        body["status"] = "ok" if healthy else "degraded"
        code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(body, status_code=code)

    @app.post("/ask")
    def ask(body: AskRequest, user: UserDep, pipeline: PipelineDep) -> AskResponse:
        """Answer with citations and per-stage latency (role from the token)."""
        try:
            result = pipeline.ask(body.question, body.turns(), user.roles)
        except (LLMError, psycopg.Error, store.DatabaseConfigError) as err:
            observability.log_event("ask_failed", error=str(err))
            raise _service_error(err) from err
        return AskResponse(**result.to_dict())

    @app.post("/ask/stream")
    def ask_stream(body: AskRequest, user: UserDep, pipeline: PipelineDep) -> StreamingResponse:
        """The same answer as server-sent events: meta, token..., done (or error)."""

        def events() -> Iterator[str]:
            try:
                for event, data in pipeline.ask_stream(body.question, body.turns(), user.roles):
                    yield _sse(event, data)
            except (LLMError, psycopg.Error, store.DatabaseConfigError) as err:
                # Headers (200) are already sent once streaming starts: report it in-band.
                observability.log_event("ask_failed", error=str(err), stream=True)
                yield _sse("error", {"message": _service_error(err).detail})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/search")
    def search(body: SearchRequest, user: UserDep, pipeline: PipelineDep) -> SearchResponse:
        """Debugging: the chunks the role may see, as the LLM would get them. No LLM call."""
        timer = Timer("search", roles=user.roles)
        try:
            chunks, decision = pipeline.search(body.query, user.roles, body.k, timer)
        except (psycopg.Error, store.DatabaseConfigError) as err:
            raise _service_error(err) from err
        finally:
            timer.finish()
        return SearchResponse(
            query=body.query,
            role=user.role,
            retrieval_mode=pipeline.mode,
            reranked=pipeline.reranker is not None,
            history_note=decision.reason if decision.include_superseded else None,
            results=[
                ChunkOut(
                    rank=rank,
                    score=c.score,
                    doc_id=c.doc_id,
                    title=c.title,
                    location=location_of(c),
                    status=c.status,
                    effective_date=c.effective_date.isoformat() if c.effective_date else None,
                    text=c.text,
                )
                for rank, c in enumerate(chunks, start=1)
            ],
            latency_ms=timer.report(),
        )

    @app.post("/admin/reindex")
    def reindex(user: Annotated[auth.User, Depends(admin_user)], pipeline: PipelineDep) -> dict:
        """Re-index the corpus (only changed documents are re-embedded). Admin token only."""
        if not pipeline.reindex_lock.acquire(blocking=False):
            raise HTTPException(status.HTTP_409_CONFLICT, "a re-index is already running")
        try:
            report = pipeline.reindex(
                os.environ.get("CORPUS_DIR") or DEFAULT_CORPUS_DIR,
                os.environ.get("METADATA_PATH") or DEFAULT_METADATA_PATH,
            )
        except (MissingMetadataError, store.EmptyCorpusError) as err:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(err)) from err
        except (psycopg.Error, store.DatabaseConfigError) as err:
            raise _service_error(err) from err
        finally:
            pipeline.reindex_lock.release()
        return {"requested_by": user.subject, **asdict(report)}

    return app


app = create_app()  # what uvicorn serves; nothing is loaded until startup
