"""Turn text chunks and queries into vectors.

Code that needs embeddings depends on the small `Embedder` interface, not on a
specific library, so the model (or provider) can be swapped without touching it.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Retrieval prefixes that models were trained with for *queries* (documents get none).
# Used when the model's own config doesn't declare one; bge-*-en-v1.5 declares an
# empty prompt even though its model card recommends this prefix.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KNOWN_QUERY_PREFIXES = {
    "baai/bge-small-en-v1.5": _BGE_QUERY_PREFIX,
    "baai/bge-base-en-v1.5": _BGE_QUERY_PREFIX,
    "baai/bge-large-en-v1.5": _BGE_QUERY_PREFIX,
}


@runtime_checkable
class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """One normalized float32 vector per text: shape (len(texts), dimension)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """One normalized float32 vector, shape (dimension,), query prefix applied."""
        ...


def model_name_from_env() -> str:
    return os.environ.get("EMBEDDING_MODEL") or DEFAULT_MODEL


def query_prefix_for(model_name: str, declared_prompts: dict[str, str] | None = None) -> str:
    """The model's own non-empty 'query' prompt, else a known prefix, else none."""
    declared = (declared_prompts or {}).get("query")
    if declared:
        return declared
    return KNOWN_QUERY_PREFIXES.get(model_name.lower(), "")


class SentenceTransformerEmbedder:
    """Embedder backed by a local sentence-transformers model."""

    def __init__(
        self, model_name: str | None = None, batch_size: int = 32, device: str | None = None
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        # Imported here, not at module level: it pulls in PyTorch, which takes seconds.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or model_name_from_env()
        self.batch_size = batch_size
        self._model: Any = SentenceTransformer(self.model_name, device=device)
        self.query_prefix = query_prefix_for(self.model_name, self._model.prompts)

    @property
    def dimension(self) -> int:
        return int(self._model.get_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,  # length 1, so cosine similarity = dot product
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
