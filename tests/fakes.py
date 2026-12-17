"""Test helpers shared by the indexing and retrieval tests: a fake embedder and a tiny corpus."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from askfauxdesk.ingest import ParsedDocument, load_corpus

MODEL = "fake-model"
DIM = 384


class FakeEmbedder:
    """Deterministic 384-dim vectors derived from the text's hash."""

    dimension = DIM

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            vector = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
            rows.append(vector / np.linalg.norm(vector))
        return np.array(rows, dtype=np.float32).reshape(len(texts), DIM)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class Corpus:
    """A small on-disk corpus whose files and metadata.json the tests can change."""

    def __init__(self, root: Path) -> None:
        self.dir = root / "corpus"
        self.dir.mkdir()
        self.metadata = root / "metadata.json"
        self.entries: dict[str, dict] = {}

    def write(self, doc_id: str, name: str, text: str, roles: list[str], **extra) -> None:
        """Add a document; `extra` sets more metadata.json fields (status, supersedes, ...)."""
        (self.dir / name).write_text(text, encoding="utf-8")
        self.entries[doc_id] = {
            "id": doc_id,
            "path": f"corpus/{name}",
            "allowed_roles": roles,
            **extra,
        }
        self._save()

    def remove(self, doc_id: str) -> None:
        entry = self.entries.pop(doc_id)
        (self.metadata.parent / entry["path"]).unlink()
        self._save()

    def _save(self) -> None:
        payload = {"documents": list(self.entries.values())}
        self.metadata.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> list[ParsedDocument]:
        return load_corpus(self.dir, self.metadata)
