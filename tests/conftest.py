"""Shared test fixtures."""

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest

from askfauxdesk.store import DatabaseConfigError, connect


@pytest.fixture(autouse=True)
def no_real_llm_calls(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only tests marked `llm` may send requests to the LLM provider (free tier: 100/day).

    Blocks the Groq SDK's HTTP layer, so a test that forgets to fake a new LLM client
    (e.g. one a new pipeline step builds from .env) fails loudly instead of spending quota.
    Fakes and tests that replace the SDK client are unaffected.
    """
    if request.node.get_closest_marker("llm"):
        return
    from groq._base_client import SyncAPIClient

    def refuse(self, *args, **kwargs):
        raise AssertionError("test tried a real LLM request; fake it or mark the test `llm`")

    monkeypatch.setattr(SyncAPIClient, "request", refuse)


@pytest.fixture
def corpus_missing_metadata(tmp_path: Path) -> tuple[Path, Path]:
    """A tiny corpus with a.md and b.md, where metadata.json lists only a.md."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name in ("a.md", "b.md"):
        (corpus_dir / name).write_text(f"# {name}\n\nSome text.\n", encoding="utf-8")
    entries = [{"id": "T1", "path": "corpus/a.md", "allowed_roles": ["*"]}]
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"documents": entries}), encoding="utf-8")
    return corpus_dir, metadata


@contextmanager
def temp_schema_connection() -> Iterator[psycopg.Connection]:
    """A Postgres connection whose tables live in a fresh, temporary schema.

    Skips the test when no database is configured (run: uv run --env-file .env pytest).
    The schema is dropped afterwards, so the real tables are never touched.
    """
    try:
        admin = connect(autocommit=True)
    except (DatabaseConfigError, psycopg.OperationalError) as err:
        pytest.skip(f"Postgres not available ({err}); run: uv run --env-file .env pytest")

    schema = f"test_{uuid.uuid4().hex[:12]}"
    admin.execute(f"CREATE SCHEMA {schema}")
    try:
        # `public` stays on the path so the pgvector type and operators are found.
        with connect(options=f"-c search_path={schema},public") as test_conn:
            yield test_conn
    finally:
        admin.execute(f"DROP SCHEMA {schema} CASCADE")
        admin.close()


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection to a fresh, temporary schema (see temp_schema_connection)."""
    with temp_schema_connection() as test_conn:
        yield test_conn


@pytest.fixture(scope="module")
def real_index():
    """(connection, embedder): the real corpus indexed with the real embedding model into a
    temporary schema, shared by a module's tests (embedding ~150 chunks takes a while)."""
    from askfauxdesk.embeddings import SentenceTransformerEmbedder
    from askfauxdesk.ingest import load_corpus
    from askfauxdesk.store import index_corpus, migrate

    with temp_schema_connection() as test_conn:
        embedder = SentenceTransformerEmbedder()
        migrate(test_conn)
        documents = load_corpus("Context-folder/corpus", "Context-folder/metadata.json")
        index_corpus(test_conn, documents, embedder.model_name, lambda: embedder)
        yield test_conn, embedder
