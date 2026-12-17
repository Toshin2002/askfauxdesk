"""Tests for the schema migrations in store.py.

Tests marked `db` need Postgres: run `uv run --env-file .env pytest`. Each one runs in a
throwaway schema that is dropped afterwards, so the real tables are never touched.
Without database settings (plain `uv run pytest`) they are skipped.
"""

from pathlib import Path

import psycopg
import pytest

from askfauxdesk.store import (
    MIGRATIONS_DIR,
    DatabaseConfigError,
    conninfo_from_env,
    migrate,
    migration_files,
)

# --------------------------------------------------------------------------- no database


def test_migration_files_sorted_by_number(tmp_path: Path) -> None:
    for name in ("010_c.sql", "002_b.sql", "001_a.sql"):
        (tmp_path / name).write_text("SELECT 1;", encoding="utf-8")
    assert [p.name for p in migration_files(tmp_path)] == ["001_a.sql", "002_b.sql", "010_c.sql"]


@pytest.mark.parametrize("names", [["init.sql"], ["001_a.sql", "1_b.sql"]])
def test_migration_files_rejects_bad_or_duplicate_names(tmp_path: Path, names: list[str]) -> None:
    for name in names:
        (tmp_path / name).write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(ValueError):
        migration_files(tmp_path)


def test_repo_has_init_migration() -> None:
    assert [p.name for p in migration_files(MIGRATIONS_DIR)][0] == "001_init.sql"


def test_missing_settings_raise_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POSTGRES_USER", raising=False)
    with pytest.raises(DatabaseConfigError, match="POSTGRES_USER"):
        conninfo_from_env()


# --------------------------------------------------------------------------- database
# The `conn` fixture (a connection inside a temporary schema) is in conftest.py.


@pytest.mark.db
def test_migrate_creates_tables_and_indexes(conn: psycopg.Connection) -> None:
    assert migrate(conn) == [
        "001_init.sql",
        "002_chunk_heading_path.sql",
        "003_chunk_fts.sql",
    ]

    embedding_type = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
        " WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()
    assert embedding_type == ("vector(384)",)

    indexes = dict(
        conn.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema()"
        ).fetchall()
    )
    assert "USING hnsw (embedding vector_cosine_ops)" in indexes["chunks_embedding_hnsw"]
    assert "USING gin (allowed_roles)" in indexes["chunks_allowed_roles_gin"]
    assert "chunks_doc_id_idx" in indexes


@pytest.mark.db
def test_migrate_twice_applies_nothing_the_second_time(conn: psycopg.Connection) -> None:
    assert migrate(conn) == [
        "001_init.sql",
        "002_chunk_heading_path.sql",
        "003_chunk_fts.sql",
    ]
    assert migrate(conn) == []
    assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone() == (3,)


@pytest.mark.db
def test_deleting_a_document_deletes_its_chunks(conn: psycopg.Connection) -> None:
    migrate(conn)
    vector = "[" + ",".join(["0.1"] * 384) + "]"
    with conn.transaction():
        conn.execute(
            "INSERT INTO documents (doc_id, title, path, content_hash)"
            " VALUES ('T1', 'Test', 'corpus/t.md', 'abc')"
        )
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, text, embedding, allowed_roles)"
            " VALUES ('c1', 'T1', 'hello', %s::vector, ARRAY['support'])",
            (vector,),
        )
        conn.execute("DELETE FROM documents WHERE doc_id = 'T1'")
        assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


@pytest.mark.db
def test_failed_migration_is_rolled_back(conn: psycopg.Connection, tmp_path: Path) -> None:
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE ok_table (id int);", encoding="utf-8")
    (tmp_path / "002_bad.sql").write_text(
        "CREATE TABLE half_done (id int);\nTHIS IS NOT SQL;", encoding="utf-8"
    )

    with pytest.raises(psycopg.errors.SyntaxError):
        migrate(conn, tmp_path)

    recorded = [row[0] for row in conn.execute("SELECT version FROM schema_migrations")]
    assert recorded == ["001_ok.sql"]
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()"
        )
    }
    assert "ok_table" in tables
    assert "half_done" not in tables  # the failed file left nothing behind
