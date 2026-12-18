"""The question-answering pipeline, with models loaded once and reused across requests.

Same steps as `askfauxdesk ask`: rewrite a follow-up (with history) -> route (documents or
a ticket query) -> pick superseded docs from question dates -> search -> rerank (RERANK=on)
-> relevance gate -> LLM. The API builds one Pipeline at startup and shares it.

Each request is one trace (observability.Trace) with a span and a JSON log line per stage:
rewrite, route, retrieve, rerank, gate, generate, carrying chunk ids, scores, token counts
and the estimated cost.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

from askfauxdesk import conversation, gate, generation, history, rerank, retrieval, router, store
from askfauxdesk.conversation import Turn
from askfauxdesk.generation import Answer, LLMError
from askfauxdesk.observability import Stage, Trace, cost_usd
from askfauxdesk.retrieval import SearchResult

DEFAULT_K = 5  # chunks given to the LLM without the reranker (with it: RERANK_TOP_N)


class Timer:
    """Milliseconds per named stage (a stage entered twice adds up), plus the request's trace."""

    def __init__(self, name: str = "request", **attributes: Any) -> None:
        self.start = time.perf_counter()
        self.ms: dict[str, float] = {}
        self.trace = Trace(name, **attributes)

    def span(self, name: str, **fields: Any):
        """A traced + logged stage (see observability.Trace.stage)."""
        return self.trace.stage(name, **fields)

    def finish(self, **attributes: Any) -> None:
        self.trace.end(total_ms=round(self.elapsed_ms(), 1), **attributes)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.ms[name] = self.ms.get(name, 0.0) + elapsed

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000

    def report(self) -> dict[str, float]:
        stages = {name: round(ms, 1) for name, ms in self.ms.items()}
        return {**stages, "total": round(self.elapsed_ms(), 1)}


@dataclass
class Citation:
    doc_id: str
    title: str
    location: str  # section path inside the document


@dataclass
class Prepared:
    """Everything before the answer LLM; `final` is set when no LLM call is needed."""

    question: str  # standalone question (after the rewrite)
    standalone_question: str | None  # set only when the rewrite changed the question
    route: str
    route_note: str
    history_note: str | None  # why superseded documents were included, if they were
    gate: dict[str, Any] | None
    chunks: list[SearchResult]
    final: Answer | None = None  # ticket-query answer, or the relevance gate's refusal


@dataclass
class AskResult:
    answer: str
    citations: list[Citation]
    route: str
    route_note: str
    standalone_question: str | None
    history_note: str | None
    gate: dict[str, Any] | None
    latency_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def location_of(chunk: SearchResult) -> str:
    path = chunk.heading_path
    if path and path[0] == chunk.title:
        path = path[1:]
    return " > ".join(path)


def _usage(llm: Any) -> dict[str, Any]:
    """Model, tokens and tries of the LLM's last call (fakes may not track them)."""
    input_tokens, output_tokens = getattr(llm, "last_usage", (None, None))
    return {
        "model": getattr(llm, "model", None),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "attempts": getattr(llm, "last_attempts", None) or None,
    }


def _chunk_fields(chunks: Sequence[SearchResult]) -> dict[str, Any]:
    return {
        "chunk_ids": [c.chunk_id for c in chunks],
        "doc_ids": [c.doc_id for c in chunks],
        "scores": [round(float(c.score), 4) for c in chunks],
    }


def citations_for(answer: Answer) -> list[Citation]:
    """One Citation per cited doc_id, from the first context chunk of that document."""
    out = []
    for doc_id in answer.cited_doc_ids:
        chunk = next((c for c in answer.chunks if c.doc_id == doc_id), None)
        if chunk is not None:
            out.append(Citation(doc_id, chunk.title, location_of(chunk)))
    return out


class Pipeline:
    def __init__(
        self,
        *,
        embedder: Any,
        llm: Any,  # needs complete() and stream()
        router_llm: Any = None,  # None: every question goes to the documents
        rewriter: Any = None,  # None: history is ignored
        reranker: rerank.Reranker | None = None,
        mode: str = "vector",
        threshold: float | None = None,  # relevance gate; only used with a reranker
        connect: Callable[[], Any] = store.connect,
        tickets_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.router_llm = router_llm
        self.rewriter = rewriter
        self.reranker = reranker
        self.mode = mode
        self.threshold = threshold if reranker is not None else None
        self.connect = connect
        self.tickets_loader = tickets_loader
        self.reindex_lock = threading.Lock()

    @classmethod
    def from_env(cls) -> Pipeline:
        """Read settings from .env and load the models (slow: once, at startup)."""
        from askfauxdesk import analytics, embeddings

        mode = retrieval.retrieval_mode_from_env()
        rerank_on = rerank.rerank_enabled_from_env()
        threshold = gate.threshold_from_env() if rerank_on else None
        llm = generation.LLMClient.from_env()  # first: a missing key fails before model loads
        return cls(
            embedder=embeddings.SentenceTransformerEmbedder(),
            llm=llm,
            router_llm=router.router_from_env(),
            rewriter=conversation.rewriter_from_env(),
            reranker=rerank.CrossEncoderReranker() if rerank_on else None,
            mode=mode,
            threshold=threshold,
            tickets_loader=functools.cache(analytics.load_tickets),  # read the CSV once
        )

    # ------------------------------------------------------------------ info

    @property
    def default_k(self) -> int:
        return rerank.RERANK_TOP_N if self.reranker is not None else DEFAULT_K

    def models(self) -> dict[str, Any]:
        return {
            "embedding": getattr(self.embedder, "model_name", None),
            "reranker": getattr(self.reranker, "model_name", None),
            "llm": getattr(self.llm, "model", None),
            "router": getattr(self.router_llm, "model", None),
            "rewriter": getattr(self.rewriter, "model", None),
            "retrieval_mode": self.mode,
            "relevance_threshold": self.threshold,
        }

    def check_database(self) -> None:
        """Raises if Postgres can't be reached or the chunks table is missing."""
        with self.connect() as conn:
            conn.execute("SELECT 1 FROM chunks LIMIT 1")

    # ------------------------------------------------------------------ search

    def search(
        self, query: str, roles: Sequence[str], k: int | None = None, timer: Timer | None = None
    ) -> tuple[list[SearchResult], history.HistoryDecision]:
        """Top k chunks `roles` may see (+ rerank), and the superseded-docs decision."""
        own_timer = timer is None
        timer = timer or Timer("search", roles=list(roles))
        k = k or self.default_k
        n_candidates = max(rerank.RERANK_CANDIDATES, k) if self.reranker is not None else k
        try:
            with timer.span("retrieve", mode=self.mode, k=n_candidates, roles=list(roles)) as st:
                with self.connect() as conn:
                    with timer.stage("search"):
                        decision = history.decide(query, history.load_supersessions(conn))
                    with timer.stage("embed"):
                        query_vector = self.embedder.embed_query(query)
                    with timer.stage("search"):
                        chunks = retrieval.search_embedded(
                            conn,
                            query,
                            query_vector,
                            n_candidates,
                            self.mode,
                            list(roles),
                            decision.include_superseded,
                        )
                st.set(include_superseded=decision.include_superseded, **_chunk_fields(chunks))
            if self.reranker is not None:
                with timer.span("rerank", model=self.reranker.model_name, top_n=k) as st:
                    with timer.stage("rerank"):
                        chunks = rerank.rerank(query, chunks, self.reranker, top_n=k)
                    st.set(**_chunk_fields(chunks))
        finally:
            if own_timer:
                timer.finish()
        return chunks, decision

    # ------------------------------------------------------------------ ask

    def _rewrite(self, question: str, turns: Sequence[Turn], timer: Timer) -> str:
        if not turns or self.rewriter is None:
            return question
        with timer.span("rewrite", history_turns=len(turns)) as st:
            try:
                with timer.stage("rewrite"):
                    standalone = conversation.rewrite_question(turns, question, self.rewriter)
            except LLMError as err:
                st.set(fallback=str(err))
                return question  # same fallback as the CLI: answer the message as it is
            st.set(changed=standalone != question, **_usage(self.rewriter))
            return standalone

    def prepare(
        self, question: str, turns: Sequence[Turn], roles: Sequence[str], timer: Timer
    ) -> Prepared:
        standalone = self._rewrite(question, turns, timer)
        rewritten = standalone if standalone != question else None

        route_name, route_note, final = router.DOCUMENT_QA, "", None
        if self.router_llm is not None:
            with timer.span("route") as st:
                with timer.stage("route"):
                    route = router.route_question(standalone, self.router_llm)
                st.set(**_usage(self.router_llm))
                if route.route == router.TICKET_ANALYTICS and self.tickets_loader is not None:
                    with timer.stage("query"):
                        route, final = router.answer_by_route(route, self.tickets_loader, roles)
                route_name, route_note = route.route, route.note
                if final is not None:
                    call = ", ".join(f"{k}={v}" for k, v in route.params.items() if v)
                    route_note = f"{route.function}({call})"
                st.set(route=route_name, note=route_note or None)
        if final is not None:
            return Prepared(
                standalone, rewritten, route_name, route_note, None, None, list(final.chunks), final
            )

        chunks, decision = self.search(standalone, roles, timer=timer)
        gate_info = None
        if self.threshold is not None:
            with timer.span("gate") as st:
                refused = gate.should_refuse(chunks, self.threshold)
                gate_info = {
                    "best_score": gate.best_score(chunks),
                    "threshold": self.threshold,
                    "refused": refused,
                }
                st.set(**gate_info)
            if refused:
                final = Answer(gate.REFUSAL, [], chunks)
        return Prepared(
            question=standalone,
            standalone_question=rewritten,
            route=route_name,
            route_note=route_note,
            history_note=decision.reason if decision.include_superseded else None,
            gate=gate_info,
            chunks=chunks,
            final=final,
        )

    def _result(self, prepared: Prepared, answer: Answer, timer: Timer) -> AskResult:
        return AskResult(
            answer=answer.answer,
            citations=citations_for(answer),
            route=prepared.route,
            route_note=prepared.route_note,
            standalone_question=prepared.standalone_question,
            history_note=prepared.history_note,
            gate=prepared.gate,
            latency_ms=timer.report(),
        )

    def _generated(self, st: Stage, answer: Answer) -> None:
        usage = _usage(self.llm)
        st.set(
            **usage,
            cost_usd=cost_usd(usage["input_tokens"], usage["output_tokens"]),
            cited_doc_ids=answer.cited_doc_ids,
            idk=generation.is_idk(answer.answer),
            answer_chars=len(answer.answer),
        )

    def ask(self, question: str, turns: Sequence[Turn], roles: Sequence[str]) -> AskResult:
        timer = Timer("ask", roles=list(roles), history_turns=len(turns))
        try:
            prepared = self.prepare(question, turns, roles, timer)
            answer = prepared.final
            if answer is None:
                with timer.span("generate", context_chunks=len(prepared.chunks)) as st:
                    with timer.stage("LLM"):
                        answer = generation.generate_answer(
                            prepared.question, prepared.chunks, self.llm
                        )
                    self._generated(st, answer)
            return self._result(prepared, answer, timer)
        finally:
            timer.finish()

    def ask_stream(
        self, question: str, turns: Sequence[Turn], roles: Sequence[str]
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """(event, data) pairs: one "meta", "token"s as the answer arrives, then "done"."""
        timer = Timer("ask_stream", roles=list(roles), history_turns=len(turns))
        try:
            yield from self._stream(question, turns, roles, timer)
        finally:
            timer.finish()

    def _stream(
        self, question: str, turns: Sequence[Turn], roles: Sequence[str], timer: Timer
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        prepared = self.prepare(question, turns, roles, timer)
        yield (
            "meta",
            {
                "route": prepared.route,
                "route_note": prepared.route_note,
                "standalone_question": prepared.standalone_question,
                "history_note": prepared.history_note,
                "gate": prepared.gate,
            },
        )
        first_token_ms = None
        if prepared.final is not None or not prepared.chunks:
            answer = prepared.final or Answer(generation.IDK_ANSWER)
            first_token_ms = timer.elapsed_ms()
            yield "token", {"text": answer.answer}
        else:
            system, user = generation.build_prompt(prepared.question, prepared.chunks)
            pieces: list[str] = []
            with timer.span("generate", context_chunks=len(prepared.chunks), stream=True) as st:
                with timer.stage("LLM"):
                    for piece in self.llm.stream(system, user):
                        if first_token_ms is None:
                            first_token_ms = timer.elapsed_ms()
                        pieces.append(piece)
                        yield "token", {"text": piece}
                text = "".join(pieces).strip()
                if not text:
                    raise LLMError("the LLM returned an empty answer")
                cited = (
                    []
                    if generation.is_idk(text)
                    else generation.cited_doc_ids(text, [c.doc_id for c in prepared.chunks])
                )
                answer = Answer(text, cited, prepared.chunks)
                st.set(time_to_first_token_ms=round(first_token_ms or 0.0, 1))
                self._generated(st, answer)
        result = self._result(prepared, answer, timer).to_dict()
        result["time_to_first_token_ms"] = (
            None if first_token_ms is None else round(first_token_ms, 1)
        )
        yield "done", result

    # ------------------------------------------------------------------ admin

    def reindex(self, corpus_dir: str, metadata_path: str) -> store.IndexReport:
        """Incremental re-index of the corpus with the already-loaded embedder."""
        from askfauxdesk.ingest import load_corpus

        documents = load_corpus(corpus_dir, metadata_path)
        with self.connect() as conn:
            return store.index_corpus(
                conn, documents, self.embedder.model_name, lambda: self.embedder
            )
