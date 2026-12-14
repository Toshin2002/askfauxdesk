"""Tests for loading the whole corpus with metadata.json, and the `inspect` CLI."""

import json
from datetime import date
from pathlib import Path

import pytest

from askfauxdesk.cli import main
from askfauxdesk.ingest import MissingMetadataError, ParsedDocument, load_corpus

ROOT = Path(__file__).resolve().parents[1] / "Context-folder"
CORPUS_DIR = ROOT / "corpus"
METADATA = ROOT / "metadata.json"


@pytest.fixture(scope="module")
def corpus() -> dict[str, ParsedDocument]:
    return {doc.doc_id: doc for doc in load_corpus(CORPUS_DIR, METADATA)}


def test_every_corpus_file_is_loaded_with_its_id(corpus: dict[str, ParsedDocument]) -> None:
    assert sorted(corpus) == [f"D{n:02d}" for n in range(1, 18)]
    assert corpus["D07"].source_path.endswith("pdf/pricing_sheet_2026.pdf")
    assert all(doc.sections for doc in corpus.values())


def test_metadata_fields_are_attached(corpus: dict[str, ParsedDocument]) -> None:
    pricing = corpus["D07"]
    assert pricing.department == "Sales"
    assert pricing.access_level == "public"
    assert pricing.allowed_roles == ["*"]
    assert pricing.effective_date == date(2026, 1, 1)
    assert pricing.version == "2026"


def test_superseded_refund_policy(corpus: dict[str, ParsedDocument]) -> None:
    assert corpus["D08"].status == "superseded"
    assert corpus["D09"].status == "current"
    assert corpus["D09"].supersedes == "D08"


def test_restricted_document_roles(corpus: dict[str, ParsedDocument]) -> None:
    postmortem = corpus["D13"]
    assert postmortem.access_level == "restricted"
    assert postmortem.allowed_roles == ["engineering", "support_lead", "executive"]


def make_corpus(tmp_path: Path, listed: list[str], present: list[str]) -> tuple[Path, Path]:
    """A tiny corpus with `present` files, of which only `listed` are in metadata.json."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name in present:
        (corpus_dir / name).write_text(f"# {name}\n\nSome text.\n", encoding="utf-8")
    entries = [
        {"id": f"T{i}", "path": f"corpus/{name}", "allowed_roles": ["*"]}
        for i, name in enumerate(listed, start=1)
    ]
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"documents": entries}), encoding="utf-8")
    return corpus_dir, metadata


def test_file_without_metadata_fails_loudly(tmp_path: Path) -> None:
    corpus_dir, metadata = make_corpus(tmp_path, listed=["a.md"], present=["a.md", "b.md"])
    with pytest.raises(MissingMetadataError, match="b.md"):
        load_corpus(corpus_dir, metadata)


def test_inspect_prints_one_row_per_document(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["inspect", "--corpus-dir", str(CORPUS_DIR), "--metadata", str(METADATA)])
    out = capsys.readouterr().out
    assert code == 0
    assert out.splitlines()[0].split() == [
        "doc_id", "format", "sections", "chars", "status", "allowed_roles",
    ]  # fmt: skip
    for n in range(1, 18):
        assert f"D{n:02d}" in out
    assert "17 documents" in out


def test_inspect_exits_with_error_on_missing_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir, metadata = make_corpus(tmp_path, listed=["a.md"], present=["a.md", "b.md"])
    code = main(["inspect", "--corpus-dir", str(corpus_dir), "--metadata", str(metadata)])
    assert code == 1
    assert "b.md" in capsys.readouterr().err
