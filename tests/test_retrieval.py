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
    demote_outdated,
    hybrid_search,
    keyword_search,
    reciprocal_rank_fusion,
    retrieval_mode_from_env,
    retrieve,
    vector_search,
)
from askfauxdesk.roles import expand_role
from askfauxdesk.store import index_corpus, migrate

HR = expand_role("hr")  # sees all three test documents
PUBLIC = expand_role("public")

# --------------------------------------------------------------------------- no database


@pytest.mark.parametrize(("query", "k"), [("   ", 5), ("refunds", 0)])
def test_rejects_empty_query_and_bad_k(query: str, k: int) -> None:
    with pytest.raises(ValueError):
        vector_search(query, k, role="hr")  # validated before any connection or model load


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
        retrieve("refunds", 5, role="hr")  # no database needed to fail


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
    corpus.write("T1", "refunds.md", "# Refunds\n\nRefunds within 30 days.\n", ["*"])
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

    results = vector_search(text, k=3, role="hr", conn=indexed, embedder=FakeEmbedder())

    assert results[0].chunk_id == chunk_id
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.db
def test_returns_k_results_best_first(indexed: psycopg.Connection) -> None:
    results = vector_search("anything", k=3, role="hr", conn=indexed, embedder=FakeEmbedder())

    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


@pytest.mark.db
def test_k_larger_than_corpus_returns_every_chunk(indexed: psycopg.Connection) -> None:
    total = indexed.execute("SELECT count(*) FROM chunks").fetchone()[0]

    results = vector_search("anything", k=100, role="hr", conn=indexed, embedder=FakeEmbedder())

    assert len(results) == total
    assert len({r.chunk_id for r in results}) == total


@pytest.mark.db
def test_results_carry_doc_id_title_and_heading_path(indexed: psycopg.Connection) -> None:
    _, text = stored_chunk(indexed, "T2", "Limits")

    top = vector_search(text, k=1, role="hr", conn=indexed, embedder=FakeEmbedder())[0]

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
    results = keyword_search(indexed, "Is the order refunded?", k=5, roles=HR)

    assert [r.doc_id for r in results] == ["T1"]
    assert results[0].score > 0


@pytest.mark.db
def test_keyword_search_matches_any_word_and_ranks_more_matches_first(
    indexed: psycopg.Connection,
) -> None:
    results = keyword_search(indexed, "paid parental leave or refunds", k=5, roles=HR)

    doc_ids = [r.doc_id for r in results]
    assert set(doc_ids) == {"T1", "T3"}  # OR semantics: either document's words match
    assert doc_ids[0] == "T3"  # parental + paid + leave beats refunds alone


@pytest.mark.db
@pytest.mark.parametrize("query", ["what is it", "zebra"])
def test_keyword_search_returns_nothing_without_matching_words(
    indexed: psycopg.Connection, query: str
) -> None:
    assert keyword_search(indexed, query, k=5, roles=HR) == []


@pytest.mark.db
def test_hybrid_search_puts_a_keyword_only_match_in_the_top_k(
    indexed: psycopg.Connection,
) -> None:
    # The fake embedder gives this query a vector unrelated to the refund chunk, but its
    # words match it, so fusion lifts it to the top.
    embedder = FakeEmbedder()
    query = "refunds"
    vector_only = vector_search(query, k=100, role="hr", conn=indexed, embedder=embedder)
    refund_rank = [r.doc_id for r in vector_only].index("T1") + 1

    fused = hybrid_search(indexed, query, embedder.embed_query(query), k=1, roles=HR)

    assert fused[0].doc_id == "T1"
    assert fused[0].score == pytest.approx(1 / 61 + 1 / (60 + refund_rank))


@pytest.mark.db
def test_retrieve_hybrid_mode_returns_k_distinct_chunks(indexed: psycopg.Connection) -> None:
    results = retrieve(
        "token limits", k=3, mode="hybrid", role="hr", conn=indexed, embedder=FakeEmbedder()
    )

    assert len(results) == 3
    assert len({r.chunk_id for r in results}) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------------- roles


def test_retrieve_rejects_unknown_role_before_connecting() -> None:
    with pytest.raises(ValueError, match="unknown role 'intern'"):
        retrieve("refunds", 5, role="intern")


@pytest.mark.parametrize("roles", [[], "hr"])
def test_search_functions_reject_empty_or_unexpanded_roles(roles) -> None:
    with pytest.raises(ValueError, match="non-empty list"):
        keyword_search(None, "refunds", 5, roles)


@pytest.mark.db
def test_keyword_query_filters_by_role(indexed: psycopg.Connection) -> None:
    query = "paid parental leave or refunds"  # matches T1 (public) and T3 (hr only)
    assert {r.doc_id for r in keyword_search(indexed, query, 5, PUBLIC)} == {"T1"}
    assert {r.doc_id for r in keyword_search(indexed, query, 5, HR)} == {"T1", "T3"}


@pytest.mark.db
def test_vector_query_filters_by_role_and_still_returns_k(indexed: psycopg.Connection) -> None:
    _, text = stored_chunk(indexed, "T3", "Parental")  # the hr-only chunk, as the query
    embedder = FakeEmbedder()
    public_visible = indexed.execute(
        "SELECT count(*) FROM chunks WHERE allowed_roles && %s::text[]", (PUBLIC,)
    ).fetchone()[0]

    public = vector_search(text, k=100, role="public", conn=indexed, embedder=embedder)
    hr = vector_search(text, k=1, role="hr", conn=indexed, embedder=embedder)

    assert "T3" not in {r.doc_id for r in public}  # even its own exact text can't find it
    assert len(public) == public_visible  # filtered before LIMIT: every allowed chunk, no gap
    assert hr[0].doc_id == "T3"


@pytest.mark.db
def test_hybrid_never_fuses_a_disallowed_chunk(indexed: psycopg.Connection) -> None:
    results = retrieve(
        "parental leave paid",
        k=10,
        role="public",
        mode="hybrid",
        conn=indexed,
        embedder=FakeEmbedder(),
    )
    assert results and "T3" not in {r.doc_id for r in results}


# --------------------------------------------------------------------------- document status


def ranked(*statuses: str | None) -> list[SearchResult]:
    return [
        SearchResult(f"c{i}", f"D{i}", "T", [], "text", 1.0 - i / 10, status=status)
        for i, status in enumerate(statuses)
    ]


def test_partially_outdated_chunks_move_down_two_places() -> None:
    results = ranked("partially_outdated", "current", "current", "current", "current")
    assert [r.chunk_id for r in demote_outdated(results)] == ["c1", "c2", "c0", "c3", "c4"]


def test_demotion_keeps_order_of_several_outdated_chunks() -> None:
    results = ranked("partially_outdated", "partially_outdated", "current", None)
    assert [r.chunk_id for r in demote_outdated(results)] == ["c2", "c0", "c3", "c1"]


def test_demotion_near_the_end_and_without_outdated_chunks() -> None:
    assert [r.chunk_id for r in demote_outdated(ranked("current", "partially_outdated"))] == [
        "c0",
        "c1",
    ]
    plain = ranked("current", None, "current")
    assert demote_outdated(plain) == plain


@pytest.fixture
def versioned(conn: psycopg.Connection, tmp_path: Path) -> psycopg.Connection:
    """A refund policy in two versions (v1 superseded by v2) and a partially-outdated guide."""
    corpus = Corpus(tmp_path)
    corpus.write(
        "V1",
        "refund_v1.md",
        "# Refund policy v1\n\nRefund window: 14 days after purchase.\n",
        ["*"],
        status="superseded",
        effective_date="2024-02-01",
    )
    corpus.write(
        "V2",
        "refund_v2.md",
        "# Refund policy v2\n\nRefund window: 30 days after purchase.\n",
        ["*"],
        status="current",
        effective_date="2026-03-01",
        supersedes="V1",
    )
    corpus.write(
        "G1",
        "guide.md",
        "# Onboarding guide\n\nRefund window questions go to billing.\n",
        ["*"],
        status="partially_outdated",
        effective_date="2025-06-02",
    )
    migrate(conn)
    index_corpus(conn, corpus.load(), MODEL, FakeEmbedder)
    return conn


@pytest.mark.db
@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_superseded_chunks_are_excluded_by_default(versioned, mode: str) -> None:
    results = retrieve(
        "refund window", 10, role="public", mode=mode, conn=versioned, embedder=FakeEmbedder()
    )
    assert {r.doc_id for r in results} == {"V2", "G1"}


@pytest.mark.db
def test_keyword_query_excludes_superseded_unless_asked(versioned) -> None:
    public = expand_role("public")
    assert "V1" not in {r.doc_id for r in keyword_search(versioned, "refund window", 10, public)}
    with_history = keyword_search(versioned, "refund window", 10, public, include_superseded=True)
    v1 = next(r for r in with_history if r.doc_id == "V1")
    assert (v1.status, v1.superseded_by, str(v1.effective_date)) == (
        "superseded",
        "V2",
        "2024-02-01",
    )


@pytest.mark.db
@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_a_question_dated_before_v2_gets_the_superseded_version(versioned, mode: str) -> None:
    question = "I bought an annual plan on 10 November 2025, what is the refund window?"
    results = retrieve(
        question, 10, role="public", mode=mode, conn=versioned, embedder=FakeEmbedder()
    )
    assert {"V1", "V2"} <= {r.doc_id for r in results}


@pytest.mark.db
def test_partially_outdated_chunk_is_ranked_below_current_ones(versioned) -> None:
    results = retrieve(
        "refund window",
        10,
        role="public",
        mode="hybrid",
        conn=versioned,
        include_superseded=True,
        embedder=FakeEmbedder(),
    )
    assert [r.doc_id for r in results][-1] == "G1"  # 3 chunks: demoted 2 places = last
