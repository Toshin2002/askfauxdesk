"""Turn a question into the most relevant chunks.

This step: plain vector search by cosine similarity. No role filtering or reranking yet,
so results can include chunks from restricted or superseded documents.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    title: str
    heading_path: list[str]
    text: str  # the stored chunk text (prefix line + body), as it was embedded
    score: float  # cosine similarity: 1 = vectors point the same way, ~0 = unrelated
    effective_date: date | None = None  # from metadata.json, via the chunks table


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
    if not query.strip():
        raise ValueError("query is empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    own_conn = conn is None
    conn = conn or connect()  # connect first: fail fast before loading the model
    try:
        embedder = embedder or SentenceTransformerEmbedder()
        return search_by_vector(conn, embedder.embed_query(query), k)
    finally:
        if own_conn:
            conn.close()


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
