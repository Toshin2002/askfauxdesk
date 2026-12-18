"""Command-line interface: `askfauxdesk <command>`."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from askfauxdesk.chunking import Chunk, ChunkConfig, chunk_documents
from askfauxdesk.ingest import MissingMetadataError, ParsedDocument, load_corpus
from askfauxdesk.roles import DEFAULT_ROLE, ROLES

DEFAULT_CORPUS_DIR = "Context-folder/corpus"
DEFAULT_METADATA_PATH = "Context-folder/metadata.json"
# --role for search / ask: which documents the user may see (default: least privilege).
ROLE_ARGUMENT = {
    "metavar": "ROLE",
    "default": DEFAULT_ROLE,
    "choices": ROLES,
    "help": f"user role, one of: {', '.join(ROLES)} (default {DEFAULT_ROLE})",
}
SMALL_CHUNK_TOKENS = 30  # chunks below this are flagged: often too little text to match well


def _load(corpus_dir: str, metadata_path: str) -> list[ParsedDocument] | None:
    """Load the corpus, or print the error and return None."""
    try:
        return load_corpus(corpus_dir, metadata_path)
    except MissingMetadataError as err:
        print(f"error: {err}", file=sys.stderr)
        return None


def _print_table(header: list[str], rows: list[list[str]], numeric: set[int]) -> None:
    """Print aligned columns; columns in `numeric` are right-aligned."""
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        return "  ".join(
            cell.rjust(width) if i in numeric else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()

    print(line(header))
    print(line(["-" * width for width in widths]))
    for row in rows:
        print(line(row))


# --------------------------------------------------------------------------- inspect


def inspect_corpus(corpus_dir: str, metadata_path: str) -> int:
    """Parse the whole corpus and print one summary row per document."""
    documents = _load(corpus_dir, metadata_path)
    if documents is None:
        return 1

    rows = [
        [
            doc.doc_id,
            doc.format,
            str(len(doc.sections)),
            f"{sum(len(s.text) for s in doc.sections):,}",
            doc.status or "-",
            ", ".join(doc.allowed_roles) or "-",
        ]
        for doc in documents
    ]
    _print_table(
        ["doc_id", "format", "sections", "chars", "status", "allowed_roles"], rows, numeric={2, 3}
    )

    sections = sum(len(doc.sections) for doc in documents)
    chars = sum(len(s.text) for doc in documents for s in doc.sections)
    print(f"\n{len(documents)} documents, {sections} sections, {chars:,} characters")
    return 0


# --------------------------------------------------------------------------- chunks


def _is_small(chunk: Chunk) -> bool:
    return chunk.token_count < SMALL_CHUNK_TOKENS


def _stats(tokens: list[int]) -> list[str]:
    return [str(min(tokens)), f"{statistics.median(tokens):g}", str(max(tokens))]


def _preview(chunk: Chunk, width: int = 80) -> str:
    flat = chunk.text.replace("\n\n", " | ").replace("\n", " ")
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _print_chunk_summary(chunks: list[Chunk], config: ChunkConfig) -> None:
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk)
    small = [c for c in chunks if _is_small(c)]

    print(
        f"{len(chunks)} chunks from {len(by_doc)} documents "
        f"(chunk_size={config.chunk_size}, overlap={config.overlap})"
    )
    low, median, high = _stats([c.token_count for c in chunks])
    print(f"tokens per chunk: min {low} / median {median} / max {high}")
    print(f"small chunks (< {SMALL_CHUNK_TOKENS} tokens): {len(small)}\n")

    rows = [
        [doc_id, str(len(group)), *_stats([c.token_count for c in group])]
        + [str(sum(_is_small(c) for c in group))]
        for doc_id, group in by_doc.items()
    ]
    _print_table(["doc_id", "chunks", "min", "median", "max", "small"], rows, {1, 2, 3, 4, 5})

    if small:
        print(f"\nSmall chunks (< {SMALL_CHUNK_TOKENS} tokens):")
        rows = [[c.doc_id, f"#{c.position}", str(c.token_count), _preview(c)] for c in small]
        _print_table(["doc_id", "pos", "tokens", "text"], rows, numeric={2})


def _print_doc_chunks(chunks: list[Chunk], doc_id: str) -> int:
    selected = [c for c in chunks if c.doc_id.lower() == doc_id.lower()]
    if not selected:
        valid = ", ".join(sorted({c.doc_id for c in chunks}))
        print(f"error: unknown doc_id {doc_id!r}. Valid ids: {valid}", file=sys.stderr)
        return 1

    first = selected[0]
    print(f"{first.doc_id}: {first.title} ({len(selected)} chunks)\n")
    for chunk in selected:
        flag = "  [SMALL]" if _is_small(chunk) else ""
        print(
            f"=== {chunk.doc_id} #{chunk.position}  id={chunk.chunk_id}  "
            f"{chunk.token_count} tokens{flag}"
        )
        print(chunk.text)
        print()
    return 0


def show_chunks(
    corpus_dir: str, metadata_path: str, config: ChunkConfig, doc_id: str | None = None
) -> int:
    """Chunk the corpus; print statistics, or every chunk of one document."""
    documents = _load(corpus_dir, metadata_path)
    if documents is None:
        return 1
    chunks = chunk_documents(documents, config)
    if doc_id is not None:
        return _print_doc_chunks(chunks, doc_id)
    if not chunks:
        print("0 chunks")
        return 0
    _print_chunk_summary(chunks, config)
    return 0


# --------------------------------------------------------------------------- migrate


def run_migrations() -> int:
    """Apply pending SQL migrations to the database configured in the environment."""
    import psycopg  # local imports: inspect/chunks don't need the database

    from askfauxdesk.store import DatabaseConfigError, connect, migrate

    try:
        with connect() as conn:
            applied = migrate(conn)
    except DatabaseConfigError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as err:
        print(f"error: could not connect to Postgres: {err}", file=sys.stderr)
        print("Is the database running? Try: make db-up", file=sys.stderr)
        return 1

    if applied:
        for name in applied:
            print(f"applied {name}")
        print(f"{len(applied)} migration(s) applied")
    else:
        print("database is up to date (no pending migrations)")
    return 0


# --------------------------------------------------------------------------- index


def index(corpus_dir: str, metadata_path: str) -> int:
    """Parse, chunk, embed and upsert the corpus; print what changed."""
    import psycopg

    from askfauxdesk.embeddings import SentenceTransformerEmbedder, model_name_from_env
    from askfauxdesk.store import DatabaseConfigError, EmptyCorpusError, connect, index_corpus

    documents = _load(corpus_dir, metadata_path)
    if documents is None:
        return 1
    model_name = model_name_from_env()

    def make_embedder() -> SentenceTransformerEmbedder:
        print(f"loading embedding model {model_name} ...")
        return SentenceTransformerEmbedder(model_name)

    try:
        with connect() as conn:
            report = index_corpus(conn, documents, model_name, make_embedder)
    except DatabaseConfigError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn):
        print("error: the database schema is out of date. Run: make migrate", file=sys.stderr)
        return 1
    except psycopg.OperationalError as err:
        print(f"error: could not connect to Postgres: {err}", file=sys.stderr)
        print("Is the database running? Try: make db-up", file=sys.stderr)
        return 1
    except EmptyCorpusError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    for label, doc_ids in [
        ("added", report.added),
        ("updated", report.updated),
        ("deleted", report.deleted),
    ]:
        if doc_ids:
            print(f"{label:>8}: {', '.join(doc_ids)}")
    print(
        f"added {len(report.added)}, updated {len(report.updated)}, "
        f"unchanged {len(report.unchanged)}, deleted {len(report.deleted)} "
        f"({report.chunks_written} chunks written)"
    )
    return 0


# --------------------------------------------------------------------------- search

SEARCH_PREVIEW_CHARS = 200


def _body_preview(text: str, width: int = SEARCH_PREVIEW_CHARS) -> str:
    """The chunk text without its "Title > Heading" prefix line, flattened and shortened."""
    _, _, body = text.partition("\n\n")
    flat = " ".join((body or text).split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _print_db_error(err: Exception) -> None:
    """Explain a database failure (config, schema, connection) in one or two lines."""
    import psycopg

    if isinstance(err, (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn)):
        print("error: the database schema is out of date. Run: make migrate", file=sys.stderr)
    elif isinstance(err, psycopg.OperationalError):
        print(f"error: could not connect to Postgres: {err}", file=sys.stderr)
        print("Is the database running? Try: make db-up", file=sys.stderr)
    else:
        print(f"error: {err}", file=sys.stderr)


def _run_search(query: str, k: int, mode: str, rerank_on: bool, role: str) -> list | None:
    """retrieve() (+ rerank) with friendly errors; None (after printing why) if it failed."""
    import psycopg

    from askfauxdesk.rerank import RERANK_CANDIDATES, CrossEncoderReranker, rerank
    from askfauxdesk.retrieval import retrieve
    from askfauxdesk.store import DatabaseConfigError

    try:
        if not rerank_on:
            return retrieve(query, k, role=role, mode=mode)
        candidates = retrieve(query, max(RERANK_CANDIDATES, k), role=role, mode=mode)
        return rerank(query, candidates, CrossEncoderReranker(), top_n=k)
    except (DatabaseConfigError, psycopg.Error) as err:
        _print_db_error(err)
    return None


def _status(result) -> str:
    """'  [superseded by D09, effective 2024-02-01]' for non-current chunks, else ''."""
    status = getattr(result, "status", None)
    if status in (None, "current"):
        return ""
    label = (
        f"superseded by {result.superseded_by}"
        if (status == "superseded" and result.superseded_by)
        else status
    )
    effective = f", effective {result.effective_date}" if result.effective_date else ""
    return f"  [{label}{effective}]"


def _role_line(role: str) -> str:
    from askfauxdesk.roles import expand_role

    return f"Role: {role} (sees documents allowed for: {', '.join(expand_role(role))})"


SCORE_MEANING = {"vector": "cosine similarity", "hybrid": "RRF of vector + keyword ranks"}
RERANK_SCORE_MEANING = "cross-encoder relevance, 0-1"
DEFAULT_K = 5  # chunks returned / given to the LLM when RERANK=off


def _retrieval_settings() -> tuple[str, bool] | None:
    """(RETRIEVAL_MODE, RERANK on?), or None after printing why one is invalid."""
    from askfauxdesk.rerank import RerankConfigError, rerank_enabled_from_env
    from askfauxdesk.retrieval import RetrievalConfigError, retrieval_mode_from_env

    try:
        return retrieval_mode_from_env(), rerank_enabled_from_env()
    except (RetrievalConfigError, RerankConfigError) as err:
        print(f"error: {err}", file=sys.stderr)
        return None


def _resolve_k(k: int | None, rerank_on: bool) -> int:
    """-k if given; otherwise the reranker's top-n (6) with RERANK=on, else 5."""
    from askfauxdesk.rerank import RERANK_TOP_N

    if k is not None:
        return k
    return RERANK_TOP_N if rerank_on else DEFAULT_K


def _describe(mode: str, rerank_on: bool) -> str:
    if rerank_on:
        return f"{mode} mode + rerank, score = {RERANK_SCORE_MEANING}"
    return f"{mode} mode, score = {SCORE_MEANING[mode]}"


def _location(result) -> str:
    """'Title > heading > path' without repeating the title."""
    path = result.heading_path
    if path and path[0] == result.title:
        path = path[1:]
    return " > ".join([result.title, *path])


def search(query: str, k: int | None = None, role: str = DEFAULT_ROLE) -> int:
    """Retrieve (RETRIEVAL_MODE, RERANK) and print the top-k chunks."""
    settings = _retrieval_settings()
    if settings is None:
        return 1
    mode, rerank_on = settings
    results = _run_search(query, _resolve_k(k, rerank_on), mode, rerank_on, role)
    if results is None:
        return 1
    if not results:
        print("no chunks are indexed yet. Run: make ingest")
        return 0

    print(f'Top {len(results)} for "{query}" ({_describe(mode, rerank_on)})')
    print(f"{_role_line(role)}\n")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result.score:.3f}  {result.doc_id}  {_location(result)}{_status(result)}")
        print(f"   {_body_preview(result.text)}")
        print()
    return 0


# --------------------------------------------------------------------------- ask


class Stopwatch:
    """Wall-clock time per named stage (re-entering a stage adds to it), plus the total."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self._started = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - start

    def total(self) -> float:
        return time.perf_counter() - self._started


def _print_citations(cited: list[str], chunks: list) -> None:
    print("Citations:")
    if not cited:
        print("  (none)")
    for doc_id in cited:
        from_doc = [c for c in chunks if c.doc_id == doc_id]
        first = from_doc[0]
        sections = []
        for chunk in from_doc:
            path = (
                chunk.heading_path[1:]
                if chunk.heading_path[:1] == [chunk.title]
                else chunk.heading_path
            )
            section = " > ".join(path)
            if section and section not in sections:
                sections.append(section)
        effective = first.effective_date.isoformat() if first.effective_date else "-"
        where = f" > {'; '.join(sections)}" if sections else ""
        print(f"  [{doc_id}] {first.title}{where}  (effective {effective})")


ASK_STAGES = (
    "rewrite",
    "route",
    "query",
    "model load",
    "embed",
    "search",
    "rerank model load",
    "rerank",
    "LLM",
)  # pipeline order, for printing


def _print_latency(stopwatch: Stopwatch) -> None:
    rank = {name: i for i, name in enumerate(ASK_STAGES)}
    stages = sorted(stopwatch.stages.items(), key=lambda item: rank.get(item[0], len(rank)))
    rows = [[name, f"{seconds * 1000:,.0f} ms"] for name, seconds in stages]
    rows.append(["total", f"{stopwatch.total() * 1000:,.0f} ms"])
    width = max(len(name) for name, _ in rows)
    value_width = max(len(value) for _, value in rows)
    print("Latency:")
    for name, value in rows:
        print(f"  {name.ljust(width)}  {value.rjust(value_width)}")


def ask(
    question: str,
    k: int | None = None,
    show_context: bool = False,
    history_path: str | None = None,
    role: str = DEFAULT_ROLE,
) -> int:
    """(Rewrite +) route + (query | search (+ rerank) + generation): print answer, timings.

    Everything is limited to what `role` may see: retrieval filters chunks in SQL, and the
    ticket query runs only for roles allowed on the ticket export.

    With a chat history, the question is first rewritten into a standalone question by a
    small LLM. A router then sends ticket counting/listing questions to a predefined query
    over the ticket CSV; everything else goes through retrieval and the answer LLM.
    """
    from askfauxdesk import conversation, generation

    stopwatch = Stopwatch()
    settings = _retrieval_settings()
    if settings is None:
        return 1
    mode, rerank_on = settings
    k = _resolve_k(k, rerank_on)
    from askfauxdesk import gate

    try:
        threshold = gate.threshold_from_env() if rerank_on else None
    except gate.GateConfigError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if not rerank_on and os.environ.get("RELEVANCE_THRESHOLD", "").strip():
        print("note: RELEVANCE_THRESHOLD is ignored with RERANK=off (no reranker scores)\n")
    try:
        llm = generation.LLMClient.from_env()  # first: a missing key fails before slow work
    except generation.LLMError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    history: list[conversation.Turn] = []
    if history_path:
        try:
            history = conversation.load_history(history_path)
        except conversation.HistoryError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
    if history:  # no history: nothing to resolve, so no rewrite call
        try:
            rewriter = conversation.rewriter_from_env()
            with stopwatch.stage("rewrite"):
                standalone = conversation.rewrite_question(history, question, rewriter)
        except generation.LLMError as err:
            print(f"warning: could not rewrite the question ({err}); using it as is", flush=True)
            standalone = question
        print(f"Standalone question: {standalone}\n")
        question = standalone

    from askfauxdesk.roles import expand_role

    roles = expand_role(role)
    print(f"{_role_line(role)}\n")
    routed = _route(question, stopwatch, roles)
    if routed is not None:
        result = routed
    else:
        result = _answer_from_documents(
            question, k, mode, rerank_on, roles, llm, stopwatch, threshold
        )
        if result is None:
            return 1

    print(result.answer)
    print()
    _print_citations(result.cited_doc_ids, result.chunks)
    if show_context and routed is not None:
        print("\nQuery result the answer was built from (no LLM call):")
        for line in routed.chunks[0].text.splitlines()[2:]:
            print(f"  {line}")
    elif show_context and result.chunks:
        print(
            f"\nContext given to {llm.model} (top {len(result.chunks)}, "
            f"{_describe(mode, rerank_on)}):"
        )
        for number, chunk in enumerate(result.chunks, start=1):
            mark = "  <- cited" if chunk.doc_id in result.cited_doc_ids else ""
            print(
                f"  [{number}] {chunk.score:.3f}  {chunk.doc_id}  {_location(chunk)}"
                f"{_status(chunk)}{mark}"
            )
    print()
    _print_latency(stopwatch)
    return 0


def _route(question: str, stopwatch: Stopwatch, roles: list[str]):
    """Ask the router; for ticket analytics, run the query and return its Answer, else None."""
    from askfauxdesk import analytics, generation, router

    try:
        router_llm = router.router_from_env()
    except generation.LLMError as err:
        print(f"warning: no router ({err}); answering from the documents", flush=True)
        return None
    with stopwatch.stage("route"):
        route = router.route_question(question, router_llm)
    if route.route == router.TICKET_ANALYTICS:
        with stopwatch.stage("query"):
            route, routed = router.answer_by_route(route, analytics.load_tickets, roles)
    else:
        routed = None
    if routed is not None:
        call = ", ".join(f"{k}={v}" for k, v in route.params.items() if v)
        print(f"Route: {route.route} -> {route.function}({call})\n")
    else:
        print(f"Route: {route.route}" + (f" ({route.note})" if route.note else "") + "\n")
    return routed


def _answer_from_documents(
    question: str,
    k: int,
    mode: str,
    rerank_on: bool,
    roles: list[str],
    llm,
    stopwatch,
    threshold: float | None = None,
):
    """Retrieve (+ rerank) and generate; the Answer, or None after printing an error.

    With a relevance threshold (RERANK=on only), a best reranker score below it skips the
    LLM and returns the refusal.
    """
    import psycopg

    from askfauxdesk import embeddings, gate, generation, history, rerank, retrieval, store

    n_candidates = max(rerank.RERANK_CANDIDATES, k) if rerank_on else k
    try:
        with stopwatch.stage("search"):  # connecting counts as part of the search stage
            conn = store.connect()  # before the model load, so a down database fails fast
        with conn:
            with stopwatch.stage("search"):
                decision = history.decide(question, history.load_supersessions(conn))
            if decision.include_superseded:
                print(f"History: {decision.reason}\n")
            with stopwatch.stage("model load"):
                embedder = embeddings.SentenceTransformerEmbedder()
            with stopwatch.stage("embed"):
                query_vector = embedder.embed_query(question)
            with stopwatch.stage("search"):
                chunks = retrieval.search_embedded(
                    conn,
                    question,
                    query_vector,
                    n_candidates,
                    mode,
                    roles,
                    decision.include_superseded,
                )
            if rerank_on:
                with stopwatch.stage("rerank model load"):
                    reranker = rerank.CrossEncoderReranker()
                with stopwatch.stage("rerank"):
                    chunks = rerank.rerank(question, chunks, reranker, top_n=k)
    except (store.DatabaseConfigError, psycopg.Error) as err:
        _print_db_error(err)
        return None

    if threshold is not None:
        top = gate.best_score(chunks)
        shown = "no chunks" if top is None else f"best reranker score {top:.3f}"
        if gate.should_refuse(chunks, threshold):
            print(f"Relevance gate: {shown} < threshold {threshold:.3f}; LLM skipped\n")
            return generation.Answer(gate.REFUSAL, [], chunks)
        print(f"Relevance gate: {shown} >= threshold {threshold:.3f}; passed\n")
    try:
        with stopwatch.stage("LLM"):
            result = generation.generate_answer(question, chunks, llm)
    except generation.LLMError as err:
        print(f"error: {err}", file=sys.stderr)
        return None
    if not chunks:
        print("(no chunks are indexed yet. Run: make ingest)\n")
    return result


# --------------------------------------------------------------------------- evaluation


def _make_eval_llms(cache_path: str | None):
    """(generator, judge, router) as CachedChatModels sharing one cache, or None on error."""
    from askfauxdesk import evaluation, generation, router

    try:
        generator_llm = generation.LLMClient.from_env()
        judge_llm = generation.LLMClient(
            provider=generator_llm.provider,
            model=os.environ.get("JUDGE_MODEL") or generator_llm.model,
            api_key=os.environ.get("LLM_API_KEY", ""),
        )
        router_llm = router.router_from_env()
    except generation.LLMError as err:
        print(f"error: {err}", file=sys.stderr)
        return None
    cache = evaluation.LLMCache(cache_path)
    return (
        evaluation.CachedChatModel(generator_llm, cache),
        evaluation.CachedChatModel(judge_llm, cache),
        evaluation.CachedChatModel(router_llm, cache),
    )


def _print_retrieval_summary(report, k: int) -> None:
    print(
        f"Retrieval eval: {report.overall['n']} questions, k={k} "
        f"(skipped {len(report.skipped)}: {', '.join(report.skipped) or '-'})\n"
    )
    rows = [
        [name, str(s["n"]), f"{s['recall']:.3f}", f"{s['mrr']:.3f}"]
        for name, s in [*report.by_type.items(), ("OVERALL", report.overall)]
    ]
    _print_table(["question_type", "n", f"recall@{k}", f"MRR@{k}"], rows, numeric={1, 2, 3})
    misses = [q for q in report.questions if not q.hit]
    if misses:
        print(f"\nMissed (no expected doc in top {k}):")
        for q in misses:
            got = ", ".join(dict.fromkeys(r["doc_id"] for r in q.retrieved)) or "-"
            expected = ", ".join(q.expected_doc_ids)
            print(f"  {q.id} [{q.question_type}] expected {expected}; got {got}")


def _print_answer_summary(report) -> None:
    from askfauxdesk.evaluation import MAX_CONSECUTIVE_LLM_ERRORS

    rows = [
        [name, str(s["n"]), f"{s['correctness']:.3f}", f"{s['faithfulness']:.3f}", str(s["errors"])]
        for name, s in [*report.by_type.items(), ("OVERALL", report.overall)]
    ]
    _print_table(
        ["question_type", "n", "correct", "faithful", "errors"], rows, numeric={1, 2, 3, 4}
    )
    print(f"\nLLM calls: {report.llm_calls} new, {report.cache_hits} from cache")
    if report.stopped_early:
        print(
            f"Stopped early after {MAX_CONSECUTIVE_LLM_ERRORS} LLM errors in a row "
            "(rate limit?). Re-run later: finished questions come from the cache."
        )
    failures = [r for r in report.questions if r.correct != 1 or r.faithful != 1]
    if failures:
        print("\nNot fully correct and faithful:")
        for r in failures:
            scores = "error" if r.correct is None else f"c={r.correct} f={r.faithful}"
            print(f"  {r.id} [{r.question_type}] {scores}: {r.reason}")


def run_evaluation(
    eval_set: str,
    k: int,
    results_dir: str,
    *,
    retrieval_eval: bool = True,
    answer_eval: bool = True,
    cache_path: str | None = None,
    limit: int | None = None,
    tag: str | None = None,
    subset: int | None = None,
    seed: int = 42,
    baseline_path: str | None = None,
    max_drop: float = 5.0,
    write_baseline: str | None = None,
) -> int:
    """Run the retrieval and/or answer evaluation; with both, also write REPORT.md.

    subset/seed: evaluate a fixed, seeded, type-stratified sample (CI). baseline_path:
    exit 1 if recall@k or correctness dropped more than max_drop points below it.
    write_baseline: save this run's scores as the new baseline.
    """
    import functools

    import psycopg

    from askfauxdesk import analytics, embeddings, evaluation, rerank, retrieval, store

    settings = _retrieval_settings()
    if settings is None:
        return 1
    mode, rerank_on = settings
    try:
        questions = evaluation.load_eval_set(eval_set)[:limit]
    except (OSError, ValueError, KeyError) as err:
        print(f"error: could not read eval set {eval_set}: {err}", file=sys.stderr)
        return 1
    if subset:
        questions = evaluation.select_subset(questions, subset, seed)
        ids = ", ".join(q.id for q in questions)
        print(f"Subset: {len(questions)} questions, seed {seed}: {ids}")
    baseline = None
    if baseline_path:
        try:
            baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            print(f"error: could not read baseline {baseline_path}: {err}", file=sys.stderr)
            return 1
        expected = baseline.get("subset", {}).get("ids")
        if expected and expected != [q.id for q in questions]:
            print(
                f"error: this run's questions differ from the baseline's subset ({expected}); "
                "use the same --subset/--seed, or write a new baseline",
                file=sys.stderr,
            )
            return 1
    llms = None
    if answer_eval:
        llms = _make_eval_llms(cache_path)  # before the slow model load: fail fast
        if llms is None:
            return 1

    def progress(number: int, total: int, r: evaluation.AnswerResult) -> None:
        scores = "error" if r.correct is None else f"correct={r.correct} faithful={r.faithful}"
        routed = f"  [{r.route}: {r.route_note}]" if r.route != "document_qa" else ""
        fallback = f"  [{r.route_note}]" if "fallback" in r.route_note else ""
        print(
            f"  [{number:>2}/{total}] {r.id} {r.question_type:<18} {scores}{routed}{fallback}",
            flush=True,
        )

    ret_report = ans_report = None
    try:
        with store.connect() as conn:
            embedder = embeddings.SentenceTransformerEmbedder()  # loaded once for everything

            def search(question: str, top_k: int, role: str) -> list:
                return retrieval.retrieve(
                    question, top_k, role=role, mode=mode, conn=conn, embedder=embedder
                )

            config = {
                "eval_set": eval_set,
                "embedding_model": embedder.model_name,
                "retrieval_mode": mode,
            }
            reranker = rerank.CrossEncoderReranker() if rerank_on else None  # loaded once
            print(
                f"Retrieval mode: {mode}, rerank: "
                + (
                    f"on ({reranker.model_name}, top {rerank.RERANK_CANDIDATES} -> "
                    f"{rerank.RERANK_TOP_N})"
                    if reranker
                    else "off"
                )
                + "\n"
            )
            if retrieval_eval:
                ret_report = evaluation.evaluate_retrieval(
                    questions, search, k, config, reranker=reranker
                )
                _print_retrieval_summary(ret_report, k)
                print()
            if answer_eval:
                generator, judge, router_llm = llms
                print(
                    f"Answer eval: {len(questions)} questions, k={k}, "
                    f"router={router_llm.model}, generator={generator.model}, judge={judge.model}, "
                    f"cache={'off' if cache_path is None else cache_path}\n"
                )
                ans_report = evaluation.evaluate_answers(
                    questions,
                    search,
                    generator,
                    judge,
                    k,
                    config,
                    on_result=progress,
                    pricing=evaluation.Pricing.from_env(),
                    reranker=reranker,
                    router=router_llm,
                    tickets_loader=functools.cache(analytics.load_tickets),  # read CSV once
                )
                print()
                _print_answer_summary(ans_report)
    except (store.DatabaseConfigError, psycopg.Error) as err:
        _print_db_error(err)
        return 1

    print()
    if ret_report:
        path = evaluation.save_report(ret_report, results_dir, tag=tag)
        print(f"Retrieval results saved to {path}")
    if ans_report:
        path = evaluation.save_answer_report(ans_report, results_dir, tag=tag)
        print(f"Answer results saved to {path}")
    exit_code = 0
    if ret_report and ans_report:
        from askfauxdesk import gate

        markdown = evaluation.build_markdown_report(ret_report, ans_report, tag=tag)
        latest_gate = gate.load_latest_report(results_dir)  # keep the tune-gate section
        if latest_gate is not None:
            markdown = gate.upsert_section(markdown, gate.markdown_section(latest_gate))
        ids = [q.id for q in questions]
        if baseline is not None:
            rows = evaluation.compare_to_baseline(
                evaluation.baseline_scores(ret_report, ans_report), baseline, max_drop
            )
            incomplete = ans_report.stopped_early or ans_report.overall["errors"] > 0
            passed = all(r.ok for r in rows) and not incomplete
            note = "answer eval incomplete (LLM errors)" if incomplete else ""
            markdown += "\n" + evaluation.gate_markdown(
                rows, baseline, max_drop, ids, seed, passed, note
            )
            print(f"\nRegression check against {baseline_path} (max drop {max_drop:g} points):")
            for r in rows:
                mark = "ok" if r.ok else "FAIL"
                print(
                    f"  {r.metric:<12} baseline {r.baseline:.3f}  now {r.current:.3f}  "
                    f"change {-r.drop_points:+.1f} points  {mark}"
                )
            if note:
                print(f"  FAIL: {note}")
            exit_code = 0 if passed else 1
        for path in evaluation.write_markdown_report(markdown, results_dir, tag=tag):
            print(f"Report written to {path}")
        if write_baseline and (ans_report.stopped_early or ans_report.overall["errors"] > 0):
            print(f"Baseline NOT written to {write_baseline}: the answer eval had LLM errors.")
            exit_code = 1
        elif write_baseline:
            data = evaluation.build_baseline(ret_report, ans_report, ids, seed)
            Path(write_baseline).parent.mkdir(parents=True, exist_ok=True)
            Path(write_baseline).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"Baseline written to {write_baseline}: {data['scores']}")
    return exit_code


# --------------------------------------------------------------------------- relevance gate


def tune_gate(eval_set: str, results_dir: str) -> int:
    """Best reranker score per eval question -> threshold sweep -> JSON + REPORT.md section.

    No LLM calls: retrieval + the cross-encoder only (always loaded here, whatever RERANK
    says). Each question is searched as its asking_role, like the evals.
    """
    from datetime import datetime
    from pathlib import Path

    import psycopg

    from askfauxdesk import embeddings, evaluation, gate, rerank, retrieval, store

    settings = _retrieval_settings()
    if settings is None:
        return 1
    mode, _ = settings
    try:
        questions = evaluation.load_eval_set(eval_set)
    except (OSError, ValueError, KeyError) as err:
        print(f"error: could not read eval set {eval_set}: {err}", file=sys.stderr)
        return 1
    questions = [q for q in questions if q.question_type not in gate.EXCLUDED_TYPES]

    scores: list[gate.GateScore] = []
    try:
        with store.connect() as conn:
            embedder = embeddings.SentenceTransformerEmbedder()
            reranker = rerank.CrossEncoderReranker()
            print(
                f"Scoring {len(questions)} questions ({mode} retrieval, top "
                f"{rerank.RERANK_CANDIDATES} reranked by {reranker.model_name}; no LLM calls)\n",
                flush=True,
            )
            for number, q in enumerate(questions, start=1):
                chunks = retrieval.retrieve(
                    q.question,
                    rerank.RERANK_CANDIDATES,
                    role=evaluation.question_role(q),
                    mode=mode,
                    conn=conn,
                    embedder=embedder,
                )
                values = reranker.score(q.question, [c.text for c in chunks])
                best = max(range(len(values)), key=values.__getitem__, default=None)
                score = gate.GateScore(
                    id=q.id,
                    question_type=q.question_type,
                    question=q.question,
                    top_score=0.0 if best is None else values[best],
                    top_doc_id=None if best is None else chunks[best].doc_id,
                    should_refuse=q.question_type in gate.SHOULD_REFUSE_TYPES,
                )
                scores.append(score)
                print(
                    f"  [{number:>2}/{len(questions)}] {q.id} {q.question_type:<18} "
                    f"best {score.top_score:.4f} ({score.top_doc_id or '-'})",
                    flush=True,
                )
    except (store.DatabaseConfigError, psycopg.Error) as err:
        _print_db_error(err)
        return 1

    now = datetime.now()
    report = gate.build_report(
        scores,
        {
            "eval_set": eval_set,
            "retrieval_mode": mode,
            "embedding_model": embedder.model_name,
            "rerank_model": reranker.model_name,
            "rerank_candidates": rerank.RERANK_CANDIDATES,
            "tuned_at": f"{now:%Y-%m-%d %H:%M}",
        },
    )
    print()
    print(f"Recommended RELEVANCE_THRESHOLD: {report.chosen}")
    print(f"  {report.note}")
    json_path = gate.save_report(report, results_dir, now)
    report_path = Path(results_dir) / "REPORT.md"
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    report_path.write_text(
        gate.upsert_section(existing, gate.markdown_section(report)), encoding="utf-8"
    )
    print(f"\nScores and sweep saved to {json_path}")
    print(f"Trade-off curve written to {report_path} ({gate.SECTION_TITLE[3:]} section)")
    return 0


# --------------------------------------------------------------------------- dev tokens


def dev_token(role: str, subject: str, admin: bool, ttl: int) -> int:
    """Print a signed JWT for the API (dev only: anyone with JWT_SECRET can mint these)."""
    from askfauxdesk import auth

    try:
        token = auth.issue_token(
            role, auth.secret_from_env(), subject=subject, admin=admin, ttl_seconds=ttl
        )
    except (auth.AuthConfigError, auth.AuthError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(token)
    return 0


# --------------------------------------------------------------------------- entry point


def _tag(value: str) -> str:
    """argparse type for --tag: letters, digits, '-' and '_' only (it goes in file names)."""
    import re

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value):
        raise argparse.ArgumentTypeError("use 1-40 letters, digits, '-' or '_'")
    return value


def main(argv: list[str] | None = None) -> int:
    # Don't crash on characters the Windows console can't show (e.g. "—"); replace them.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    corpus_args = argparse.ArgumentParser(add_help=False)
    corpus_args.add_argument(
        "--corpus-dir",
        default=os.environ.get("CORPUS_DIR", DEFAULT_CORPUS_DIR),
        help="folder of documents to parse (env: CORPUS_DIR)",
    )
    corpus_args.add_argument(
        "--metadata",
        default=os.environ.get("METADATA_PATH", DEFAULT_METADATA_PATH),
        help="path to metadata.json (env: METADATA_PATH)",
    )

    parser = argparse.ArgumentParser(prog="askfauxdesk", description="AskFauxdesk RAG assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "inspect", parents=[corpus_args], help="parse the whole corpus and print a summary"
    )
    chunks = commands.add_parser(
        "chunks", parents=[corpus_args], help="chunk the corpus and print chunk statistics"
    )
    chunks.add_argument("--doc", metavar="DOC_ID", help="show every chunk of one document (D07)")
    chunks.add_argument("--chunk-size", type=int, default=ChunkConfig.chunk_size)
    chunks.add_argument("--overlap", type=int, default=ChunkConfig.overlap)
    commands.add_parser(
        "migrate", help="create/update the database schema (settings: POSTGRES_* env vars)"
    )

    commands.add_parser(
        "index",
        parents=[corpus_args],
        help="parse, chunk, embed and store the corpus (only changed documents are re-embedded)",
    )

    search_cmd = commands.add_parser(
        "search", help="vector search: print the chunks most similar to a query"
    )
    search_cmd.add_argument("query", help='the question, in quotes: "refund window"')
    search_cmd.add_argument("-k", type=int, help="number of results (default 5; 6 with RERANK=on)")
    search_cmd.add_argument("--role", **ROLE_ARGUMENT)

    ask_cmd = commands.add_parser(
        "ask", help="answer a question from the documents, with [doc_id] citations (uses the LLM)"
    )
    ask_cmd.add_argument("query", help='the question, in quotes: "What is the refund window?"')
    ask_cmd.add_argument(
        "-k", type=int, help="chunks given as context (default 5; 6 with RERANK=on)"
    )
    ask_cmd.add_argument(
        "--show-context", action="store_true", help="also list the chunks given to the LLM"
    )
    ask_cmd.add_argument("--role", **ROLE_ARGUMENT)
    ask_cmd.add_argument(
        "--history",
        metavar="FILE",
        help='earlier turns as JSON: [{"role": "user"|"assistant", "content": "..."}, ...]; '
        "the question is rewritten into a standalone question before retrieval",
    )

    from askfauxdesk.evaluation import DEFAULT_RESULTS_DIR, eval_set_path_from_env

    eval_cmd = commands.add_parser(
        "eval-retrieval",
        help="score retrieval on the eval set (recall@k, MRR@k); no LLM calls",
    )
    eval_cmd.add_argument(
        "--eval-set",
        default=eval_set_path_from_env(),
        help="path to eval_set.json (env: EVAL_SET_PATH)",
    )
    eval_cmd.add_argument("-k", type=int, default=5, help="top-k chunks to check (default 5)")
    eval_cmd.add_argument(
        "--results-dir", default=DEFAULT_RESULTS_DIR, help="where to save the JSON results"
    )

    from askfauxdesk.evaluation import DEFAULT_LLM_CACHE

    answers_cmd = commands.add_parser(
        "eval-answers",
        help="run the full pipeline per question and score answers with an LLM judge",
    )
    answers_cmd.add_argument(
        "--eval-set",
        default=eval_set_path_from_env(),
        help="path to eval_set.json (env: EVAL_SET_PATH)",
    )
    answers_cmd.add_argument(
        "-k",
        type=int,
        default=5,
        help="chunks given as context and k of recall@k (default 5); with RERANK=on the "
        "LLM gets the reranker's top 6 and retrieval is scored on its top k",
    )
    answers_cmd.add_argument(
        "--results-dir", default=DEFAULT_RESULTS_DIR, help="where to save the JSON results"
    )
    answers_cmd.add_argument(
        "--limit", type=int, metavar="N", help="only the first N questions (quick checks)"
    )
    answers_cmd.add_argument(
        "--no-cache", action="store_true", help=f"ignore and don't write {DEFAULT_LLM_CACHE}"
    )

    full_eval = commands.add_parser(
        "eval",
        parents=[answers_cmd],
        add_help=False,
        help="run both evaluations and write results/REPORT.md",
    )
    full_eval.add_argument(
        "--tag",
        type=_tag,
        help="name for this run, e.g. baseline: saved in file names and REPORT_<tag>.md",
    )
    full_eval.add_argument(
        "--subset",
        type=int,
        metavar="N",
        help="only a fixed sample of N questions, spread over question types (see --seed)",
    )
    full_eval.add_argument("--seed", type=int, default=42, help="seed for --subset (default 42)")
    full_eval.add_argument(
        "--baseline",
        metavar="FILE",
        help="fail (exit 1) if recall@k or correctness drops more than --max-drop points below "
        "the scores in FILE, e.g. results/ci_baseline.json",
    )
    full_eval.add_argument(
        "--max-drop",
        type=float,
        default=5.0,
        help="allowed drop in percentage points for --baseline (default 5)",
    )
    full_eval.add_argument(
        "--write-baseline", metavar="FILE", help="save this run's scores as the baseline FILE"
    )

    gate_cmd = commands.add_parser(
        "tune-gate",
        help="score each eval question's best reranker chunk and pick RELEVANCE_THRESHOLD "
        "(no LLM calls; ~30 s per question on CPU)",
    )
    gate_cmd.add_argument(
        "--eval-set",
        default=eval_set_path_from_env(),
        help="path to eval_set.json (env: EVAL_SET_PATH)",
    )
    gate_cmd.add_argument(
        "--results-dir", default=DEFAULT_RESULTS_DIR, help="where to save JSON and REPORT.md"
    )

    token_cmd = commands.add_parser(
        "dev-token", help="print a signed JWT for the API (dev only; needs JWT_SECRET)"
    )
    token_cmd.add_argument("--role", **ROLE_ARGUMENT)
    token_cmd.add_argument("--sub", default="dev-user", help="user id in the token")
    token_cmd.add_argument("--admin", action="store_true", help="allow /admin/reindex")
    token_cmd.add_argument(
        "--ttl", type=int, default=3600, help="seconds until it expires (default 3600)"
    )

    args = parser.parse_args(argv)
    if args.command == "dev-token":
        return dev_token(args.role, args.sub, args.admin, args.ttl)
    if args.command == "tune-gate":
        return tune_gate(args.eval_set, args.results_dir)
    if args.command in ("eval", "eval-answers"):
        if args.k < 1:
            parser.error("-k must be at least 1")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be at least 1")
        cache_path = None if args.no_cache else DEFAULT_LLM_CACHE
        return run_evaluation(
            args.eval_set,
            args.k,
            args.results_dir,
            retrieval_eval=args.command == "eval",
            cache_path=cache_path,
            limit=args.limit,
            tag=getattr(args, "tag", None),
            subset=getattr(args, "subset", None),
            seed=getattr(args, "seed", 42),
            baseline_path=getattr(args, "baseline", None),
            max_drop=getattr(args, "max_drop", 5.0),
            write_baseline=getattr(args, "write_baseline", None),
        )
    if args.command == "eval-retrieval":
        if args.k < 1:
            parser.error("-k must be at least 1")
        return run_evaluation(args.eval_set, args.k, args.results_dir, answer_eval=False)
    if args.command in ("search", "ask"):
        if args.k is not None and args.k < 1:
            parser.error("-k must be at least 1")
        if not args.query.strip():
            parser.error("query is empty")
        if args.command == "search":
            return search(args.query, args.k, role=args.role)
        return ask(
            args.query,
            args.k,
            show_context=args.show_context,
            history_path=args.history,
            role=args.role,
        )
    if args.command == "migrate":
        return run_migrations()
    if args.command == "index":
        return index(args.corpus_dir, args.metadata)
    if args.command == "inspect":
        return inspect_corpus(args.corpus_dir, args.metadata)
    if args.command == "chunks":
        try:
            config = ChunkConfig(chunk_size=args.chunk_size, overlap=args.overlap)
        except ValueError as err:
            parser.error(str(err))  # prints usage + message, exits with code 2
        return show_chunks(args.corpus_dir, args.metadata, config, args.doc)
    return 2  # unreachable: argparse rejects unknown commands


if __name__ == "__main__":
    sys.exit(main())
