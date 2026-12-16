"""Persist chunks, vectors and metadata in Postgres + pgvector.

- Schema: plain SQL migrations in `migrations/`, applied in order by `migrate()` and
  recorded in a `schema_migrations` table.
- Indexing: `index_corpus()` syncs the parsed corpus into the `documents` and `chunks`
  tables, re-embedding only documents whose content_hash changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from askfauxdesk.chunking import Chunk, ChunkConfig, chunk_document
from askfauxdesk.embeddings import Embedder
from askfauxdesk.ingest import ParsedDocument

# <repo>/migrations, next to src/ (the project is installed in editable mode by uv).
MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"

_MIGRATION_NAME = re.compile(r"^(\d+)_\w+\.sql$")

# Part of every content_hash. Bump it when the rows `index` writes change shape (e.g. a new
# column is filled), so the next `index` run re-writes every document.
# 2: chunks.heading_path is stored (migration 002).
INDEX_FORMAT_VERSION = 2


class DatabaseConfigError(RuntimeError):
    """A required POSTGRES_* setting is missing from the environment."""


def conninfo_from_env() -> str:
    """Build a Postgres connection string from the POSTGRES_* environment variables."""
    try:
        return make_conninfo(
            host=os.environ.get("POSTGRES_HOST", "localhost"),
            port=os.environ.get("POSTGRES_PORT", "5432"),
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            dbname=os.environ["POSTGRES_DB"],
        )
    except KeyError as missing:
        raise DatabaseConfigError(
            f"missing environment variable {missing}. "
            "Create .env from .env.example and run with `uv run --env-file .env ...`"
        ) from None


def connect(conninfo: str | None = None, **kwargs: Any) -> psycopg.Connection:
    """Open a connection (settings from the environment unless `conninfo` is given)."""
    return psycopg.connect(conninfo or conninfo_from_env(), connect_timeout=5, **kwargs)


# --------------------------------------------------------------------------- migrations


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """The .sql files in `directory`, ordered by their numeric prefix (001_, 002_, ...)."""
    files: dict[int, Path] = {}
    for path in Path(directory).glob("*.sql"):
        match = _MIGRATION_NAME.match(path.name)
        if match is None:
            raise ValueError(f"migration file {path.name!r} must be named like 001_description.sql")
        number = int(match.group(1))
        if number in files:
            raise ValueError(
                f"two migrations share number {number}: {files[number].name}, {path.name}"
            )
        files[number] = path
    return [files[number] for number in sorted(files)]


def migrate(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every migration not yet recorded; return the names of those applied now.

    Each file runs in its own transaction together with its `schema_migrations` row,
    so a failing file leaves no half-applied changes and is retried on the next run.
    """
    files = migration_files(directory)  # validate names before touching the database
    with conn.transaction():
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version text PRIMARY KEY,"
            " applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}

    applied: list[str] = []
    for path in files:
        if path.name in done:
            continue
        with conn.transaction():
            conn.execute(path.read_text(encoding="utf-8"))  # no parameters: multi-statement OK
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.name,))
        applied.append(path.name)
    return applied


# --------------------------------------------------------------------------- indexing


class EmptyCorpusError(RuntimeError):
    """The corpus loaded no documents; indexing it would delete everything stored."""


@dataclass
class IndexReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    chunks_written: int = 0


def document_metadata(doc: ParsedDocument) -> dict[str, Any]:
    """What goes in documents.metadata (JSONB): corpus metadata plus what the parser found."""
    return {
        "format": doc.format,
        "department": doc.department,
        "access_level": doc.access_level,
        "allowed_roles": list(doc.allowed_roles),
        "effective_date": doc.effective_date.isoformat() if doc.effective_date else None,
        "version": doc.version,
        "status": doc.status,
        "supersedes": doc.supersedes,
        "source": _json_safe(doc.metadata),
    }


def _json_safe(value: Any) -> Any:
    """Round-trip through JSON so dates etc. become strings, as they will in JSONB."""
    return json.loads(json.dumps(value, default=str))


def content_hash(doc: ParsedDocument, config: ChunkConfig, model_name: str) -> str:
    """Fingerprint of everything that decides a document's stored rows.

    Covers the parsed text, its metadata (roles, status, dates, ...), the chunking settings,
    the embedding model and INDEX_FORMAT_VERSION, so a change to any of them triggers
    re-indexing.
    """
    payload = {
        "title": doc.title,
        "path": doc.source_path,
        "sections": [[s.heading_path, s.text] for s in doc.sections],
        "metadata": document_metadata(doc),
        "chunking": [config.chunk_size, config.overlap],
        "model": model_name,
        "index_format": INDEX_FORMAT_VERSION,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def fetch_document_hashes(conn: psycopg.Connection) -> dict[str, str]:
    """{doc_id: content_hash} for every stored document."""
    with conn.transaction():
        return dict(conn.execute("SELECT doc_id, content_hash FROM documents").fetchall())


def delete_documents(conn: psycopg.Connection, doc_ids: Sequence[str]) -> None:
    """Delete documents; their chunks go with them (ON DELETE CASCADE)."""
    if not doc_ids:
        return
    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE doc_id = ANY(%s)", (list(doc_ids),))


def replace_document(
    conn: psycopg.Connection,
    doc: ParsedDocument,
    doc_hash: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
) -> None:
    """Upsert one document and swap its chunks, all in one transaction."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{doc.doc_id}: {len(chunks)} chunks but {len(vectors)} vectors")
    with conn.transaction():
        conn.execute(
            "INSERT INTO documents (doc_id, title, path, content_hash, metadata)"
            " VALUES (%s, %s, %s, %s, %s)"
            " ON CONFLICT (doc_id) DO UPDATE SET title = EXCLUDED.title, path = EXCLUDED.path,"
            " content_hash = EXCLUDED.content_hash, metadata = EXCLUDED.metadata",
            (doc.doc_id, doc.title, doc.source_path, doc_hash, Jsonb(document_metadata(doc))),
        )
        conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc.doc_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks"
                " (chunk_id, doc_id, text, heading_path, embedding, allowed_roles, status,"
                " effective_date)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.text,
                        c.heading_path,
                        vector,
                        c.allowed_roles,
                        c.status,
                        c.effective_date,
                    )
                    for c, vector in zip(chunks, vectors, strict=True)
                ],
            )


def index_corpus(
    conn: psycopg.Connection,
    documents: Sequence[ParsedDocument],
    model_name: str,
    make_embedder: Callable[[], Embedder],
    config: ChunkConfig | None = None,
) -> IndexReport:
    """Sync `documents` into the database and report what changed.

    Unchanged documents (same content_hash) are skipped, new or changed ones are chunked,
    embedded and written, and stored documents missing from `documents` are deleted.
    The embedder is created only if something needs embedding.
    """
    config = config or ChunkConfig()
    stored = fetch_document_hashes(conn)  # fails with UndefinedTable before `migrate`
    if not documents:
        raise EmptyCorpusError(
            f"the corpus has no documents; refusing to delete the {len(stored)} stored ones"
        )

    report = IndexReport()
    pending: list[tuple[ParsedDocument, str]] = []
    for doc in documents:
        doc_hash = content_hash(doc, config, model_name)
        if doc.doc_id not in stored:
            report.added.append(doc.doc_id)
        elif stored[doc.doc_id] != doc_hash:
            report.updated.append(doc.doc_id)
        else:
            report.unchanged.append(doc.doc_id)
            continue
        pending.append((doc, doc_hash))

    current = {doc.doc_id for doc in documents}
    report.deleted = sorted(doc_id for doc_id in stored if doc_id not in current)
    # Delete first, so a new document may reuse a path (UNIQUE) a deleted one had.
    delete_documents(conn, report.deleted)

    if pending:
        embedder = make_embedder()
        with conn.transaction():
            register_vector(conn)  # lets psycopg send numpy arrays as `vector` values
        for doc, doc_hash in pending:
            chunks = chunk_document(doc, config)
            vectors = embedder.embed_documents([c.text for c in chunks])
            replace_document(conn, doc, doc_hash, chunks, vectors)
            report.chunks_written += len(chunks)
    return report
