"""Tests for the embedder. Tests marked `slow` load the real model (~130 MB download once)."""

import numpy as np
import pytest

from askfauxdesk.embeddings import (
    DEFAULT_MODEL,
    Embedder,
    SentenceTransformerEmbedder,
    model_name_from_env,
    query_prefix_for,
)

REFUND = "Annual plans can be fully refunded within 30 days of purchase."
API = "Send requests to the REST API with a bearer token in the Authorization header."


# --------------------------------------------------------------------------- fast


def test_model_name_defaults_to_bge_small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert model_name_from_env() == DEFAULT_MODEL == "BAAI/bge-small-en-v1.5"


def test_model_name_is_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "some/other-model")
    assert model_name_from_env() == "some/other-model"


def test_query_prefix_rules() -> None:
    bge = "Represent this sentence for searching relevant passages: "
    assert query_prefix_for("BAAI/bge-small-en-v1.5", {"query": ""}) == bge  # empty -> known
    assert query_prefix_for("any/model", {"query": "query: "}) == "query: "  # declared wins
    assert query_prefix_for("unknown/model") == ""  # no known prefix -> none


# --------------------------------------------------------------------------- real model


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder()


@pytest.mark.slow
def test_refund_window_is_closer_to_refund_policy_than_to_api(
    embedder: SentenceTransformerEmbedder,
) -> None:
    query = embedder.embed_query("refund window")
    refund, api = embedder.embed_documents([REFUND, API])
    assert refund @ query > api @ query


@pytest.mark.slow
def test_vectors_are_normalized_with_the_right_shape(embedder: SentenceTransformerEmbedder) -> None:
    assert isinstance(embedder, Embedder)
    assert embedder.dimension == 384
    docs = embedder.embed_documents([REFUND, API, "third"])
    assert docs.shape == (3, 384) and docs.dtype == np.float32
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert embedder.embed_query("refund window").shape == (384,)


@pytest.mark.slow
def test_query_prefix_is_applied(embedder: SentenceTransformerEmbedder) -> None:
    assert embedder.query_prefix.startswith("Represent this sentence")
    query = embedder.embed_query("refund window")
    as_document = embedder.embed_documents([embedder.query_prefix + "refund window"])[0]
    plain = embedder.embed_documents(["refund window"])[0]
    assert np.allclose(query, as_document, atol=1e-5)
    assert not np.allclose(query, plain, atol=1e-3)


@pytest.mark.slow
def test_batch_size_does_not_change_vectors(embedder: SentenceTransformerEmbedder) -> None:
    texts = [REFUND, API, "Live chat is on Growth.", "SSO is Enterprise only.", "Hello"]
    small_batches = SentenceTransformerEmbedder(batch_size=2).embed_documents(texts)
    assert np.allclose(small_batches, embedder.embed_documents(texts), atol=1e-5)


@pytest.mark.slow
def test_empty_input_gives_empty_array(embedder: SentenceTransformerEmbedder) -> None:
    assert embedder.embed_documents([]).shape == (0, 384)
