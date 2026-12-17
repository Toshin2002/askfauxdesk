"""Tests for retrieval: vector, keyword and hybrid (RRF) search.

Database tests index a tiny corpus with a fake embedder into the temporary schema from
the `conn` fixture (conftest.py), so no model is loaded. Run them with:
uv run --env-file .env pytest
"""

from pathlib import Path

import psycopg
import pytest
from fakes import MODEL, Corpus, FakeEmbedder

from askfauxdesk.cli import main
from askfauxdesk.retrieval import (
    RetrievalConfigError,
    SearchResult,
    hybrid_search,
    keyword_search,
    reciprocal_rank_fusion,
    retrieval_mode_from_env,
    retrieve,
    vector_search,
)
from askfauxdesk.store import index_corpus, migrate

# --------------------------------------------------------------------------- no database


@pytest.mark.parametrize(("query", "k"), [("   ", 5), ("refunds", 0)])
def test_rejects_empty_query_and_bad_k(query: str, k: int) -> None:
    with pytest.raises(ValueError):
        vector_search(query, k)  # validated before any connection or model load


def hit(chunk_id: str, score: float = 0.0) -> SearchResult:
    return SearchResult(chunk_id, chunk_id.split("#")[0], "T", [], "text", score)


def test_rrf_scores_are_sums_of_reciprocal_ranks() -> None:
    vector = [hit("a"), hit("b"), hit("c")]
    keyword = [hit("c"), hit("d")]

    fused = reciprocal_rank_fusion([vector, keyword], k=10, rrf_k=60)

    scores = {r.chunk_id: r.score for r in fused}
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)  # 3rd in vector, 1st in keyword
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    assert [r.chunk_id for r in fused] == ["c", "a", "b", "d"]  # b and d tie: b's rank 2 wins


def test_rrf_ignores_original_scores_and_keeps_top_k() -> None:
    vector = [hit("a", 0.99), hit("b", 0.98)]
    keyword = [hit("b", 0.01), hit("a", 50.0)]  # different scale; only ranks matter

    fused = reciprocal_rank_fusion([vector, keyword], k=1)

    assert len(fused) == 1
    assert fused[0].chunk_id == "a"  # a and b both 1/61 + 1/62; tie, both best rank 1 → id


def test_rrf_handles_empty_lists() -> None:
    assert reciprocal_rank_fusion([[], []], k=5) == []
    assert [r.chunk_id for r in reciprocal_rank_fusion([[hit("a")], []], k=5)] == ["a"]


@pytest.mark.parametrize(
    ("value", "mode"), [(None, "vector"), ("", "vector"), (" Hybrid ", "hybrid")]
)
def test_retrieval_mode_from_env(
    monkeypatch: pytest.MonkeyPatch, value: str | None, mode: str
) -> None:
    if value is None:
        monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    else:
        monkeypatch.setenv("RETRIEVAL_MODE", value)
    assert retrieval_mode_from_env() == mode


def test_unknown_retrieval_mode_fails_before_connecting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_MODE", "bm25")
    with pytest.raises(RetrievalConfigError, match="vector, hybrid"):
        retrieve("refunds", 5)  # no database needed to fail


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


@pytest.mark.db
def test_tsv_column_is_filled_for_every_chunk(indexed: psycopg.Connection) -> None:
    missing = indexed.execute("SELECT count(*) FROM chunks WHERE tsv IS NULL").fetchone()[0]
    assert missing == 0


@pytest.mark.db
def test_keyword_search_matches_stemmed_words(indexed: psycopg.Connection) -> None:
    # "refunded" and "Refunds" share the stem "refund"; "the" and "is" are stop words.
    results = keyword_search(indexed, "Is the order refunded?", k=5)

    assert [r.doc_id for r in results] == ["T1"]
    assert results[0].score > 0


@pytest.mark.db
def test_keyword_search_matches_any_word_and_ranks_more_matches_first(
    indexed: psycopg.Connection,
) -> None:
    results = keyword_search(indexed, "paid parental leave or refunds", k=5)

    doc_ids = [r.doc_id for r in results]
    assert set(doc_ids) == {"T1", "T3"}  # OR semantics: either document's words match
    assert doc_ids[0] == "T3"  # parental + paid + leave beats refunds alone


@pytest.mark.db
@pytest.mark.parametrize("query", ["what is it", "zebra"])
def test_keyword_search_returns_nothing_without_matching_words(
    indexed: psycopg.Connection, query: str
) -> None:
    assert keyword_search(indexed, query, k=5) == []


@pytest.mark.db
def test_hybrid_search_puts_a_keyword_only_match_in_the_top_k(
    indexed: psycopg.Connection,
) -> None:
    # The fake embedder gives this query a vector unrelated to the refund chunk, but its
    # words match it, so fusion lifts it to the top.
    embedder = FakeEmbedder()
    query = "refunds"
    vector_only = vector_search(query, k=100, conn=indexed, embedder=embedder)
    refund_rank = [r.doc_id for r in vector_only].index("T1") + 1

    fused = hybrid_search(indexed, query, embedder.embed_query(query), k=1)

    assert fused[0].doc_id == "T1"
    assert fused[0].score == pytest.approx(1 / 61 + 1 / (60 + refund_rank))


@pytest.mark.db
def test_retrieve_hybrid_mode_returns_k_distinct_chunks(indexed: psycopg.Connection) -> None:
    results = retrieve("token limits", k=3, mode="hybrid", conn=indexed, embedder=FakeEmbedder())

    assert len(results) == 3
    assert len({r.chunk_id for r in results}) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
