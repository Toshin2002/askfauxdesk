"""Shared test fixtures."""

import json
from pathlib import Path

import pytest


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
