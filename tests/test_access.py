"""Access control on the real corpus: restricted chunks never reach a user who may not see
them, in vector and in hybrid search.

Indexes the real corpus with the real embedding model into a temporary schema
(markers db + slow): run with `uv run --env-file .env pytest -m slow tests/test_access.py`.
"""

import pytest

from askfauxdesk.retrieval import retrieve

pytestmark = [pytest.mark.db, pytest.mark.slow]

SALARY_QUERY = "salary band Senior Software Engineer"
COMPENSATION_DOC = "D17"  # Compensation Bands 2026, allowed_roles ["hr"]


def search(real_index, role: str, mode: str, k: int = 10):
    conn, embedder = real_index
    return retrieve(SALARY_QUERY, k, role=role, mode=mode, conn=conn, embedder=embedder)


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_public_user_gets_no_compensation_chunks(real_index, mode: str) -> None:
    results = search(real_index, "public", mode)

    assert results  # public documents are still found
    assert COMPENSATION_DOC not in {r.doc_id for r in results}


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_hr_user_gets_compensation_bands(real_index, mode: str) -> None:
    results = search(real_index, "hr", mode, k=5)
    assert COMPENSATION_DOC in {r.doc_id for r in results}


@pytest.mark.parametrize("role", ["public", "employee", "sales", "engineering", "executive"])
def test_no_other_role_ever_sees_compensation_bands(real_index, role: str) -> None:
    # k=200 > all chunks: the whole visible corpus, so D17 can't be just ranked out.
    results = search(real_index, role, "vector", k=200)
    assert results and COMPENSATION_DOC not in {r.doc_id for r in results}


# --------------------------------------------------------------------------- document status


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_refund_question_gets_only_the_current_policy(real_index, mode: str) -> None:
    conn, embedder = real_index
    results = retrieve(
        "What is the refund window for annual plans?",
        10,
        role="public",
        mode=mode,
        conn=conn,
        embedder=embedder,
    )
    doc_ids = {r.doc_id for r in results}
    assert "D09" in doc_ids and "D08" not in doc_ids  # v1 is superseded by v2


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_purchase_before_v2_also_gets_the_superseded_policy(real_index, mode: str) -> None:
    conn, embedder = real_index
    results = retrieve(
        "I bought an annual plan on 10 November 2025. What was the refund window?",
        10,
        role="public",
        mode=mode,
        conn=conn,
        embedder=embedder,
    )
    old = [r for r in results if r.doc_id == "D08"]
    assert old and old[0].superseded_by == "D09" and str(old[0].effective_date) == "2024-02-01"
    assert "D09" in {r.doc_id for r in results}
