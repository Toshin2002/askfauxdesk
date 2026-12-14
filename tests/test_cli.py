"""Tests for the `askfauxdesk` command line: inspect and chunks."""

from pathlib import Path

import pytest

from askfauxdesk.cli import main

ROOT = Path(__file__).resolve().parents[1] / "Context-folder"
PATHS = ["--corpus-dir", str(ROOT / "corpus"), "--metadata", str(ROOT / "metadata.json")]


def run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --------------------------------------------------------------------------- inspect


def test_inspect_prints_one_row_per_document(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["inspect", *PATHS], capsys)
    assert code == 0
    assert out.splitlines()[0].split() == [
        "doc_id", "format", "sections", "chars", "status", "allowed_roles",
    ]  # fmt: skip
    for n in range(1, 18):
        assert f"D{n:02d}" in out
    assert "17 documents" in out


def test_inspect_exits_with_error_on_missing_metadata(
    corpus_missing_metadata: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir, metadata = corpus_missing_metadata
    code, _, err = run(
        ["inspect", "--corpus-dir", str(corpus_dir), "--metadata", str(metadata)], capsys
    )
    assert code == 1
    assert "b.md" in err


# --------------------------------------------------------------------------- chunks


def test_chunks_summary(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["chunks", *PATHS], capsys)
    lines = out.splitlines()
    assert code == 0
    assert lines[0].startswith("150 chunks from 17 documents (chunk_size=500, overlap=50)")
    assert lines[1].startswith("tokens per chunk: min ")
    assert any(line.split()[:2] == ["D07", "3"] for line in lines)  # D07 has 3 chunks
    assert "Small chunks (< 30 tokens):" in out


def test_chunks_summary_respects_chunk_size(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["chunks", *PATHS, "--chunk-size", "120", "--overlap", "20"], capsys)
    assert code == 0
    assert out.startswith("164 chunks from 17 documents (chunk_size=120, overlap=20)")


def test_chunks_for_one_document(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["chunks", *PATHS, "--doc", "d07"], capsys)  # case-insensitive
    assert code == 0
    assert out.startswith("D07: Fauxdesk Pricing Sheet 2026 (3 chunks)")
    assert out.count("=== D07 #") == 3
    assert "=== D0" not in out.replace("=== D07", "")  # nothing from other documents
    assert "| Growth | PLN-GRW-02 | $29 | $35 | Unlimited |" in out


def test_chunks_flags_small_chunks_in_doc_view(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(["chunks", *PATHS, "--doc", "D12"], capsys)
    assert "[SMALL]" in out  # the leave policy ends with a one-line "Questions" section


def test_chunks_unknown_doc_id(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(["chunks", *PATHS, "--doc", "D99"], capsys)
    assert code == 1
    assert out == ""
    assert "unknown doc_id 'D99'" in err
    assert "D01" in err and "D17" in err


def test_chunks_rejects_invalid_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["chunks", *PATHS, "--chunk-size", "50", "--overlap", "50"])
    assert exit_info.value.code == 2
    assert "overlap must be" in capsys.readouterr().err
