"""Turn a question into the most relevant chunks.

Two modes, chosen with RETRIEVAL_MODE in .env:
- vector: cosine similarity between the query embedding and chunk embeddings.
- hybrid: vector search + Postgres full-text (keyword) search, merged with Reciprocal
  Rank Fusion.
No role filtering or reranking yet, so results can include chunks from restricted or
superseded documents.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from askfauxdesk.embeddings import Embedder, SentenceTransformerEmbedder
from askfauxdesk.store import connect

# pgvector's HNSW index looks at `hnsw.ef_search` candidates (default 40) and can return no
# more rows than that, so it is raised for larger k.
_DEFAULT_EF_SEARCH = 40

# `<=>` is pgvector's cosine distance (0 = same direction, 2 = opposite).
# Ordering by it (ascending) lets Postgres use the HNSW index on chunks.embedding.
_SEARCH_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, c.heading_path, c.text, c.effective_date,
       1 - (c.embedding <=> %(query)s) AS score
FROM chunks AS c
JOIN documents AS d ON d.doc_id = c.doc_id
ORDER BY c.embedding <=> %(query)s
LIMIT %(k)s
"""

# Keyword search: plainto_tsquery stems the question and drops stop words, giving
# 'refund' & 'window'. Requiring every word ("&") usually matches nothing for a full
# question, so the ANDs become ORs ("|"): a chunk matches if it has any of the words, and
# ts_rank_cd ranks chunks with more (and closer together) matching words higher.
_KEYWORD_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, c.heading_path, c.text, c.effective_date,
       ts_rank_cd(c.tsv, q.query) AS score
FROM chunks AS c
JOIN documents AS d ON d.doc_id = c.doc_id
CROSS JOIN (
    SELECT replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery AS query
) AS q
WHERE c.tsv @@ q.query
ORDER BY score DESC, c.chunk_id
LIMIT %(k)s
"""

RETRIEVAL_MODES = ("vector", "hybrid")
DEFAULT_RETRIEVAL_MODE = "vector"
RRF_K = 60  # the usual constant from the RRF paper: damps the weight of the very top ranks
HYBRID_CANDIDATES = 30  # how many results each search contributes before fusion


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    title: str
    heading_path: list[str]
    text: str  # the stored chunk text (prefix line + body), as it was embedded
    # vector: cosine similarity (1 = same direction, ~0 = unrelated);
    # keyword: ts_rank_cd; hybrid: the RRF score (higher = ranked well in more lists)
    score: float
    effective_date: date | None = None  # from metadata.json, via the chunks table


class RetrievalConfigError(ValueError):
    """RETRIEVAL_MODE has a value we don't support."""


def retrieval_mode_from_env() -> str:
    """RETRIEVAL_MODE from the environment; empty or unset means vector."""
    mode = os.environ.get("RETRIEVAL_MODE", "").strip().lower() or DEFAULT_RETRIEVAL_MODE
    if mode not in RETRIEVAL_MODES:
        raise RetrievalConfigError(
            f"RETRIEVAL_MODE={mode!r} is not supported; use one of: {', '.join(RETRIEVAL_MODES)}"
        )
    return mode


def retrieve(
    query: str,
    k: int = 5,
    *,
    mode: str | None = None,
    conn: psycopg.Connection | None = None,
    embedder: Embedder | None = None,
) -> list[SearchResult]:
    """The k best chunks for `query` in `mode` (default: RETRIEVAL_MODE), best first.

    Without `conn` / `embedder`, connects using the POSTGRES_* settings and loads the
    embedding model named by EMBEDDING_MODEL.
    """
    if not query.strip():
        raise ValueError("query is empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    mode = mode or retrieval_mode_from_env()  # before connecting: a bad mode fails fast

    own_conn = conn is None
    conn = conn or connect()  # connect first: fail fast before loading the model
    try:
        embedder = embedder or SentenceTransformerEmbedder()
        return search_embedded(conn, query, embedder.embed_query(query), k, mode)
    finally:
        if own_conn:
            conn.close()


def vector_search(
    query: str,
    k: int = 5,
    *,
    conn: psycopg.Connection | None = None,
    embedder: Embedder | None = None,
) -> list[SearchResult]:
    """Embed `query` and return the k most similar chunks, best first.

    Without `conn` / `embedder`, connects using the POSTGRES_* settings and loads the
    embedding model named by EMBEDDING_MODEL.
    """
    return retrieve(query, k, mode="vector", conn=conn, embedder=embedder)


def search_embedded(
    conn: psycopg.Connection, query: str, query_vector: np.ndarray, k: int, mode: str
) -> list[SearchResult]:
    """The database half of retrieve(), for a query that is already embedded.

    Separate from embedding so callers (e.g. `askfauxdesk ask`) can time the two stages.
    """
    if mode == "vector":
        return search_by_vector(conn, query_vector, k)
    if mode == "hybrid":
        return hybrid_search(conn, query, query_vector, k)
    raise RetrievalConfigError(f"unknown retrieval mode {mode!r}")


def search_by_vector(
    conn: psycopg.Connection, query_vector: np.ndarray, k: int
) -> list[SearchResult]:
    """The database half of vector_search: the k chunks closest to an already-embedded query.

    Separate from embedding so callers (e.g. `askfauxdesk ask`) can time the two stages.
    """
    with conn.transaction():
        register_vector(conn)  # send the numpy query vector as a pgvector `vector`
        # is_local=true: the setting only lasts for this transaction.
        conn.execute(
            "SELECT set_config('hnsw.ef_search', %s, true)", (str(max(_DEFAULT_EF_SEARCH, k)),)
        )
        rows = conn.execute(_SEARCH_SQL, {"query": query_vector, "k": k}).fetchall()
    return _to_results(rows)


def keyword_search(conn: psycopg.Connection, query: str, k: int) -> list[SearchResult]:
    """The k chunks that best match the words of `query` (Postgres full-text search).

    Chunks containing none of the query's words are not returned, so there may be fewer
    than k results (none for a query made only of stop words like "what is it").
    """
    with conn.transaction():
        rows = conn.execute(_KEYWORD_SQL, {"query": query, "k": k}).fetchall()
    return _to_results(rows)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[SearchResult]], k: int, rrf_k: int = RRF_K
) -> list[SearchResult]:
    """Merge ranked lists into one: score(chunk) = sum over lists of 1 / (rrf_k + rank).

    Only ranks matter, not the original scores, so cosine similarities and ts_rank values
    (which are on different scales) can be combined. A chunk found by several lists gets
    a contribution from each. Ties go to the chunk with the better single rank.
    """
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first_seen: dict[str, SearchResult] = {}
    for results in ranked_lists:
        for rank, result in enumerate(results, start=1):
            cid = result.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
            first_seen.setdefault(cid, result)
    order = sorted(fused, key=lambda cid: (-fused[cid], best_rank[cid], cid))
    return [replace(first_seen[cid], score=fused[cid]) for cid in order[:k]]


def hybrid_search(
    conn: psycopg.Connection,
    query: str,
    query_vector: np.ndarray,
    k: int,
    candidates: int = HYBRID_CANDIDATES,
) -> list[SearchResult]:
    """Vector and keyword search (`candidates` results each), fused with RRF; top k."""
    n = max(candidates, k)
    vector_hits = search_by_vector(conn, query_vector, n)
    keyword_hits = keyword_search(conn, query, n)
    return reciprocal_rank_fusion([vector_hits, keyword_hits], k)


def _to_results(rows: Sequence[tuple]) -> list[SearchResult]:
    return [
        SearchResult(
            chunk_id=chunk_id,
            doc_id=doc_id,
            title=title,
            heading_path=list(heading_path),
            text=text,
            score=float(score),
            effective_date=effective_date,
        )
        for chunk_id, doc_id, title, heading_path, text, effective_date, score in rows
    ]
