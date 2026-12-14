"""Tests for loading the whole corpus with metadata.json."""

from datetime import date
from pathlib import Path

import pytest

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


def test_file_without_metadata_fails_loudly(corpus_missing_metadata: tuple[Path, Path]) -> None:
    with pytest.raises(MissingMetadataError, match="b.md"):
        load_corpus(*corpus_missing_metadata)
