"""Rescore retrieved chunks with a cross-encoder and keep the best few.

Retrieval (vector / hybrid) is fast because the query and each chunk are encoded
separately. A cross-encoder reads the question and one chunk *together*, so it judges
relevance much better, but it must run once per (question, chunk) pair. So: retrieve a
wide set of candidates cheaply, then rerank only those.

Turned on with RERANK=on in .env (default off).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Protocol

from askfauxdesk.retrieval import SearchResult, demote_outdated

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 30  # how many retrieved chunks the reranker rescores
RERANK_TOP_N = 6  # how many it keeps
RERANK_SETTINGS = {"on": True, "off": False}


class RerankConfigError(ValueError):
    """RERANK has a value we don't support."""


def rerank_enabled_from_env() -> bool:
    """RERANK from the environment: on / off (empty or unset means off)."""
    value = os.environ.get("RERANK", "").strip().lower() or "off"
    if value not in RERANK_SETTINGS:
        raise RerankConfigError(f"RERANK={value!r} is not supported; use on or off")
    return RERANK_SETTINGS[value]


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        """One relevance score per text (higher = more relevant to the query)."""
        ...


class CrossEncoderReranker:
    """Reranker backed by a local sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        # Imported here, not at module level: it pulls in PyTorch, which takes seconds.
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        # max_length 512: bge-reranker's limit; longer pairs are truncated.
        self._model: Any = CrossEncoder(model_name, max_length=512, device=device)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


def rerank(
    query: str, chunks: Sequence[SearchResult], reranker: Reranker, top_n: int = RERANK_TOP_N
) -> list[SearchResult]:
    """The top_n chunks by reranker score, best first; each chunk's score becomes that score.

    Ties keep the retrieval order (Python's sort is stable). Partially-outdated chunks are
    then moved down (retrieval.demote_outdated) before cutting to top_n.
    """
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}")
    scores = reranker.score(query, [c.text for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    reranked = [replace(chunks[i], score=scores[i]) for i in order]
    return demote_outdated(reranked)[:top_n]
