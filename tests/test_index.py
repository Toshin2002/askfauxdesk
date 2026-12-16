"""Tests for incremental indexing (store.index_corpus).

A tiny corpus in a temp folder plus a fake embedder keeps these fast: no model is loaded.
Tests marked `db` need Postgres (run: uv run --env-file .env pytest) and use the temporary
schema from the `conn` fixture in conftest.py.
"""

from pathlib import Path

import psycopg
import pytest
from fakes import MODEL, Corpus, FakeEmbedder

from askfauxdesk.chunking import ChunkConfig
from askfauxdesk.store import EmptyCorpusError, content_hash, index_corpus, migrate


@pytest.fixture
def corpus(tmp_path: Path) -> Corpus:
    c = Corpus(tmp_path)
    c.write("T1", "refunds.md", "# Refunds\n\nRefunds within 30 days.\n", ["support"])
    c.write("T2", "api.md", "# API\n\n## Auth\n\nUse a token.\n\n## Limits\n\n100/min.\n", ["*"])
    return c


class EmbedderFactory:
    """Counts how often the (expensive) embedder gets created."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> FakeEmbedder:
        self.calls += 1
        return FakeEmbedder()


def run_index(conn: psycopg.Connection, corpus: Corpus, factory: EmbedderFactory | None = None):
    return index_corpus(conn, corpus.load(), MODEL, factory or EmbedderFactory())


def chunk_rows(conn: psycopg.Connection, doc_id: str) -> list[tuple]:
    return conn.execute(
        "SELECT chunk_id, text, allowed_roles FROM chunks WHERE doc_id = %s ORDER BY chunk_id",
        (doc_id,),
    ).fetchall()


# --------------------------------------------------------------------------- content_hash


def test_content_hash_is_stable(corpus: Corpus) -> None:
    first, second = corpus.load()[0], corpus.load()[0]
    assert content_hash(first, ChunkConfig(), MODEL) == content_hash(second, ChunkConfig(), MODEL)


def test_content_hash_changes_with_text_roles_chunking_and_model(corpus: Corpus) -> None:
    doc = corpus.load()[0]
    base = content_hash(doc, ChunkConfig(), MODEL)

    corpus.write("T1", "refunds.md", "# Refunds\n\nRefunds within 14 days.\n", ["support"])
    assert content_hash(corpus.load()[0], ChunkConfig(), MODEL) != base

    corpus.write("T1", "refunds.md", "# Refunds\n\nRefunds within 30 days.\n", ["support", "hr"])
    assert content_hash(corpus.load()[0], ChunkConfig(), MODEL) != base

    assert content_hash(doc, ChunkConfig(chunk_size=200, overlap=20), MODEL) != base
    assert content_hash(doc, ChunkConfig(), "other-model") != base


# --------------------------------------------------------------------------- database


@pytest.mark.db
def test_first_run_adds_everything(conn: psycopg.Connection, corpus: Corpus) -> None:
    migrate(conn)
    report = run_index(conn, corpus)

    assert (report.added, report.updated, report.unchanged, report.deleted) == (
        ["T1", "T2"],
        [],
        [],
        [],
    )
    stored = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert stored == report.chunks_written > 0
    assert all(row[2] == ["support"] for row in chunk_rows(conn, "T1"))
    metadata = conn.execute("SELECT metadata FROM documents WHERE doc_id = 'T1'").fetchone()[0]
    assert metadata["allowed_roles"] == ["support"]


@pytest.mark.db
def test_second_run_is_all_unchanged_and_loads_no_model(
    conn: psycopg.Connection, corpus: Corpus
) -> None:
    migrate(conn)
    run_index(conn, corpus)

    factory = EmbedderFactory()
    report = run_index(conn, corpus, factory)
    assert report.unchanged == ["T1", "T2"]
    assert report.added == report.updated == report.deleted == []
    assert report.chunks_written == 0
    assert factory.calls == 0  # nothing to embed, so the model is never loaded


@pytest.mark.db
def test_changed_document_gets_its_chunks_replaced(
    conn: psycopg.Connection, corpus: Corpus
) -> None:
    migrate(conn)
    run_index(conn, corpus)
    old_t1, old_t2 = chunk_rows(conn, "T1"), chunk_rows(conn, "T2")

    corpus.write("T1", "refunds.md", "# Refunds\n\nRefunds within 14 days.\n", ["support"])
    report = run_index(conn, corpus)

    assert report.updated == ["T1"]
    assert report.unchanged == ["T2"]
    new_t1 = chunk_rows(conn, "T1")
    assert "14 days" in new_t1[0][1]
    assert not {row[0] for row in old_t1} & {row[0] for row in new_t1}  # old chunks gone
    assert chunk_rows(conn, "T2") == old_t2  # untouched


@pytest.mark.db
def test_role_change_in_metadata_updates_stored_roles(
    conn: psycopg.Connection, corpus: Corpus
) -> None:
    migrate(conn)
    run_index(conn, corpus)

    corpus.write("T1", "refunds.md", "# Refunds\n\nRefunds within 30 days.\n", ["support", "hr"])
    report = run_index(conn, corpus)

    assert report.updated == ["T1"]
    assert all(row[2] == ["support", "hr"] for row in chunk_rows(conn, "T1"))


@pytest.mark.db
def test_removed_document_is_deleted_with_its_chunks(
    conn: psycopg.Connection, corpus: Corpus
) -> None:
    migrate(conn)
    run_index(conn, corpus)

    corpus.remove("T2")
    report = run_index(conn, corpus)

    assert report.deleted == ["T2"]
    assert report.unchanged == ["T1"]
    assert conn.execute("SELECT doc_id FROM documents").fetchall() == [("T1",)]
    assert chunk_rows(conn, "T2") == []


@pytest.mark.db
def test_empty_corpus_deletes_nothing(conn: psycopg.Connection, corpus: Corpus) -> None:
    migrate(conn)
    run_index(conn, corpus)

    with pytest.raises(EmptyCorpusError):
        index_corpus(conn, [], MODEL, EmbedderFactory())
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (2,)
