"""Turn a question into the most relevant chunks.

Two modes, chosen with RETRIEVAL_MODE in .env:
- vector: cosine similarity between the query embedding and chunk embeddings.
- hybrid: vector search + Postgres full-text (keyword) search, merged with Reciprocal
  Rank Fusion.
Every search takes the user's expanded role set (roles.expand_role) and filters chunks in
SQL with `allowed_roles && roles`, in both the vector and the keyword query, before any
ranking: a chunk the user may not see never enters a candidate list.

Document status (metadata.json): chunks of "superseded" documents are excluded the same
way unless include_superseded is set (history.decide sets it for questions about dates
before a newer version took effect). "partially_outdated" chunks are kept but moved down
OUTDATED_PENALTY places in the final ranking (demote_outdated).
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
from askfauxdesk.history import decide, load_supersessions
from askfauxdesk.roles import expand_role
from askfauxdesk.store import connect

# pgvector's HNSW index looks at `hnsw.ef_search` candidates (default 40) and can return no
# more rows than that, so it is raised for larger k.
_DEFAULT_EF_SEARCH = 40
# With a WHERE filter, HNSW would drop disallowed rows from those ~40 candidates and could
# return fewer than k. An iterative scan (pgvector >= 0.8) keeps walking the index until
# it has k rows that pass the filter; strict_order keeps results exactly ordered by distance.
_ITERATIVE_SCAN = "strict_order"

# `<=>` is pgvector's cosine distance (0 = same direction, 2 = opposite).
# Ordering by it (ascending) lets Postgres use the HNSW index on chunks.embedding.
_SEARCH_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, c.heading_path, c.text, c.effective_date,
       c.status, newer.doc_id AS superseded_by,
       1 - (c.embedding <=> %(query)s) AS score
FROM chunks AS c
JOIN documents AS d ON d.doc_id = c.doc_id
LEFT JOIN documents AS newer ON newer.metadata->>'supersedes' = c.doc_id
WHERE c.allowed_roles && %(roles)s::text[]
  AND (c.status IS DISTINCT FROM 'superseded' OR %(include_superseded)s)
ORDER BY c.embedding <=> %(query)s
LIMIT %(k)s
"""

# Keyword search: plainto_tsquery stems the question and drops stop words, giving
# 'refund' & 'window'. Requiring every word ("&") usually matches nothing for a full
# question, so the ANDs become ORs ("|"): a chunk matches if it has any of the words, and
# ts_rank_cd ranks chunks with more (and closer together) matching words higher.
_KEYWORD_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, c.heading_path, c.text, c.effective_date,
       c.status, newer.doc_id AS superseded_by,
       ts_rank_cd(c.tsv, q.query) AS score
FROM chunks AS c
JOIN documents AS d ON d.doc_id = c.doc_id
LEFT JOIN documents AS newer ON newer.metadata->>'supersedes' = c.doc_id
CROSS JOIN (
    SELECT replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery AS query
) AS q
WHERE c.tsv @@ q.query
  AND c.allowed_roles && %(roles)s::text[]
  AND (c.status IS DISTINCT FROM 'superseded' OR %(include_superseded)s)
ORDER BY score DESC, c.chunk_id
LIMIT %(k)s
"""

RETRIEVAL_MODES = ("vector", "hybrid")
DEFAULT_RETRIEVAL_MODE = "vector"
RRF_K = 60  # the usual constant from the RRF paper: damps the weight of the very top ranks
HYBRID_CANDIDATES = 30  # how many results each search contributes before fusion
OUTDATED_PENALTY = 2  # places a "partially_outdated" chunk moves down in the final ranking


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
    status: str | None = None  # current / partially_outdated / superseded (metadata.json)
    superseded_by: str | None = None  # doc_id of the newer version, for superseded docs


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
    role: str,
    mode: str | None = None,
    include_superseded: bool | None = None,
    conn: psycopg.Connection | None = None,
    embedder: Embedder | None = None,
) -> list[SearchResult]:
    """The k best chunks for `query` that a user with `role` may see, best first.

    `role` is required (one of roles.ROLES). Mode defaults to RETRIEVAL_MODE.
    include_superseded: None (default) decides from the question's dates (history.decide);
    True/False forces it. Without `conn` / `embedder`, connects using the POSTGRES_*
    settings and loads the embedding model named by EMBEDDING_MODEL.
    """
    if not query.strip():
        raise ValueError("query is empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    roles = expand_role(role)  # before connecting: an unknown role fails fast
    mode = mode or retrieval_mode_from_env()

    own_conn = conn is None
    conn = conn or connect()  # connect first: fail fast before loading the model
    try:
        if include_superseded is None:
            include_superseded = decide(query, load_supersessions(conn)).include_superseded
        embedder = embedder or SentenceTransformerEmbedder()
        return search_embedded(
            conn, query, embedder.embed_query(query), k, mode, roles, include_superseded
        )
    finally:
        if own_conn:
            conn.close()


def vector_search(
    query: str,
    k: int = 5,
    *,
    role: str,
    include_superseded: bool | None = None,
    conn: psycopg.Connection | None = None,
    embedder: Embedder | None = None,
) -> list[SearchResult]:
    """Embed `query` and return the k most similar chunks `role` may see, best first."""
    return retrieve(
        query,
        k,
        role=role,
        mode="vector",
        include_superseded=include_superseded,
        conn=conn,
        embedder=embedder,
    )


def _check_roles(roles: Sequence[str]) -> list[str]:
    if isinstance(roles, str) or not roles:
        raise ValueError("roles must be a non-empty list of allowed_roles values")
    return list(roles)


def search_embedded(
    conn: psycopg.Connection,
    query: str,
    query_vector: np.ndarray,
    k: int,
    mode: str,
    roles: Sequence[str],
    include_superseded: bool = False,
) -> list[SearchResult]:
    """The database half of retrieve(), for a query that is already embedded.

    `roles` is the user's expanded role set (roles.expand_role). Fetches OUTDATED_PENALTY
    extra results so a demoted partially-outdated chunk can drop out of the top k.
    Separate from embedding so callers (e.g. `askfauxdesk ask`) can time the two stages.
    """
    n = k + OUTDATED_PENALTY
    if mode == "vector":
        results = search_by_vector(conn, query_vector, n, roles, include_superseded)
    elif mode == "hybrid":
        results = hybrid_search(conn, query, query_vector, n, roles, include_superseded)
    else:
        raise RetrievalConfigError(f"unknown retrieval mode {mode!r}")
    return demote_outdated(results)[:k]


def search_by_vector(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    k: int,
    roles: Sequence[str],
    include_superseded: bool = False,
) -> list[SearchResult]:
    """The k chunks closest to an already-embedded query, among those `roles` may see
    (and, unless include_superseded, not from superseded documents)."""
    roles = _check_roles(roles)
    with conn.transaction():
        register_vector(conn)  # send the numpy query vector as a pgvector `vector`
        # is_local=true: these settings only last for this transaction.
        conn.execute(
            "SELECT set_config('hnsw.ef_search', %s, true)", (str(max(_DEFAULT_EF_SEARCH, k)),)
        )
        conn.execute("SELECT set_config('hnsw.iterative_scan', %s, true)", (_ITERATIVE_SCAN,))
        params = {
            "query": query_vector,
            "k": k,
            "roles": roles,
            "include_superseded": include_superseded,
        }
        rows = conn.execute(_SEARCH_SQL, params).fetchall()
    return _to_results(rows)


def keyword_search(
    conn: psycopg.Connection,
    query: str,
    k: int,
    roles: Sequence[str],
    include_superseded: bool = False,
) -> list[SearchResult]:
    """The k chunks `roles` may see that best match the words of `query` (full-text search),
    excluding superseded documents unless include_superseded.

    Chunks containing none of the query's words are not returned, so there may be fewer
    than k results (none for a query made only of stop words like "what is it").
    """
    roles = _check_roles(roles)
    with conn.transaction():
        params = {"query": query, "k": k, "roles": roles, "include_superseded": include_superseded}
        rows = conn.execute(_KEYWORD_SQL, params).fetchall()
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
    roles: Sequence[str],
    include_superseded: bool = False,
    candidates: int = HYBRID_CANDIDATES,
) -> list[SearchResult]:
    """Vector and keyword search (`candidates` each, both filtered), RRF; top k."""
    n = max(candidates, k)
    vector_hits = search_by_vector(conn, query_vector, n, roles, include_superseded)
    keyword_hits = keyword_search(conn, query, n, roles, include_superseded)
    return reciprocal_rank_fusion([vector_hits, keyword_hits], k)


def demote_outdated(
    results: Sequence[SearchResult], places: int = OUTDATED_PENALTY
) -> list[SearchResult]:
    """Move each "partially_outdated" chunk down `places` positions; others keep their order.

    A rank shift, not a score change, so it behaves the same whatever the score means
    (cosine, RRF or reranker). At equal position the up-to-date chunk goes first.
    """
    keyed = [
        (
            i + (places if r.status == "partially_outdated" else 0),
            r.status == "partially_outdated",
            i,
        )
        for i, r in enumerate(results)
    ]
    return [results[i] for _, _, i in sorted(keyed)]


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
            status=status,
            superseded_by=superseded_by,
        )
        for (
            chunk_id,
            doc_id,
            title,
            heading_path,
            text,
            effective_date,
            status,
            superseded_by,
            score,
        ) in rows
    ]
