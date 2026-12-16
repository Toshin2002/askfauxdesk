"""Tests for vector_search.

Database tests index a tiny corpus with a fake embedder into the temporary schema from
the `conn` fixture (conftest.py), so no model is loaded. Run them with:
uv run --env-file .env pytest
"""

from pathlib import Path

import psycopg
import pytest
from fakes import MODEL, Corpus, FakeEmbedder

from askfauxdesk.cli import main
from askfauxdesk.retrieval import vector_search
from askfauxdesk.store import index_corpus, migrate

# --------------------------------------------------------------------------- no database


@pytest.mark.parametrize(("query", "k"), [("   ", 5), ("refunds", 0)])
def test_rejects_empty_query_and_bad_k(query: str, k: int) -> None:
    with pytest.raises(ValueError):
        vector_search(query, k)  # validated before any connection or model load


@pytest.mark.parametrize("args", [["search", "refunds", "-k", "0"], ["search", "  "]])
def test_search_cli_rejects_bad_arguments(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(args)
    assert exit_info.value.code == 2


# --------------------------------------------------------------------------- database


@pytest.fixture
def indexed(conn: psycopg.Connection, tmp_path: Path) -> psycopg.Connection:
    """`conn` with a migrated schema and a 3-document corpus indexed into it."""
    corpus = Corpus(tmp_path)
    corpus.write("T1", "refunds.md", "# Refunds\n\nRefunds within 30 days.\n", ["support"])
    corpus.write(
        "T2", "api.md", "# API\n\n## Auth\n\nUse a token.\n\n## Limits\n\n100/min.\n", ["*"]
    )
    corpus.write("T3", "hr.md", "# Leave\n\n## Parental\n\n16 weeks paid.\n", ["hr"])
    migrate(conn)
    index_corpus(conn, corpus.load(), MODEL, FakeEmbedder)
    return conn


def stored_chunk(conn: psycopg.Connection, doc_id: str, heading: str) -> tuple[str, str]:
    """(chunk_id, text) of the chunk of `doc_id` whose heading path ends with `heading`."""
    row = conn.execute(
        "SELECT chunk_id, text FROM chunks WHERE doc_id = %s AND heading_path[cardinality("
        "heading_path)] = %s",
        (doc_id, heading),
    ).fetchone()
    assert row is not None
    return row


@pytest.mark.db
def test_exact_chunk_text_ranks_first_with_score_one(indexed: psycopg.Connection) -> None:
    chunk_id, text = stored_chunk(indexed, "T2", "Auth")

    results = vector_search(text, k=3, conn=indexed, embedder=FakeEmbedder())

    assert results[0].chunk_id == chunk_id
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.db
def test_returns_k_results_best_first(indexed: psycopg.Connection) -> None:
    results = vector_search("anything", k=3, conn=indexed, embedder=FakeEmbedder())

    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


@pytest.mark.db
def test_k_larger_than_corpus_returns_every_chunk(indexed: psycopg.Connection) -> None:
    total = indexed.execute("SELECT count(*) FROM chunks").fetchone()[0]

    results = vector_search("anything", k=100, conn=indexed, embedder=FakeEmbedder())

    assert len(results) == total
    assert len({r.chunk_id for r in results}) == total


@pytest.mark.db
def test_results_carry_doc_id_title_and_heading_path(indexed: psycopg.Connection) -> None:
    _, text = stored_chunk(indexed, "T2", "Limits")

    top = vector_search(text, k=1, conn=indexed, embedder=FakeEmbedder())[0]

    assert top.doc_id == "T2"
    assert top.title == "API"
    assert top.heading_path == ["API", "Limits"]
    assert "100/min." in top.text
