"""Tests for the chunker: size limits, overlap, prefixes, ids, and the table/code-block rules."""

from pathlib import Path

import pytest

from askfauxdesk.chunking import (
    ChunkConfig,
    approx_token_count,
    chunk_document,
    chunk_documents,
    split_units,
)
from askfauxdesk.ingest import ParsedDocument, Section, load_corpus

ROOT = Path(__file__).resolve().parents[1] / "Context-folder"


def make_doc(*sections: Section) -> ParsedDocument:
    return ParsedDocument(
        doc_id="T1",
        title="Doc",
        source_path="corpus/t1.md",
        format="md",
        sections=list(sections),
        allowed_roles=["sales"],
        status="current",
    )


def paragraph(i: int, words: int = 30) -> str:
    return f"Paragraph {i}: " + " ".join(f"w{i}_{j}" for j in range(words))


def body(chunk_text: str) -> str:
    """Chunk text without its prefix line."""
    return chunk_text.split("\n\n", 1)[1]


TABLE = "\n".join(["| Plan | Price |", "|---|---|", *[f"| Plan {n} | ${n} |" for n in range(30)]])

CODE = "\n".join(
    [
        "```bash",
        "# install step",
        "pip install thing",
        "",
        "# run step, after a blank line",
        *[f"echo line {n}" for n in range(30)],
        "```",
    ]
)


# --------------------------------------------------------------------------- basics


def test_small_section_stays_whole() -> None:
    doc = make_doc(Section(["Doc", "Intro"], "One short paragraph."))
    [chunk] = chunk_document(doc)
    assert chunk.text == "Doc > Intro\n\nOne short paragraph."
    assert chunk.token_count == approx_token_count(chunk.text)


def test_prefix_does_not_repeat_title() -> None:
    doc = make_doc(Section(["Doc", "Pricing", "Plans"], "x"), Section([], "y"))
    first, second = chunk_document(doc)
    assert first.text.startswith("Doc > Pricing > Plans\n\n")
    assert second.text.startswith("Doc\n\n")


def test_long_section_is_split_within_size_with_overlap() -> None:
    text = "\n\n".join(paragraph(i) for i in range(10))
    config = ChunkConfig(chunk_size=100, overlap=20)
    chunks = chunk_document(make_doc(Section(["Doc", "S"], text)), config)

    assert len(chunks) > 1
    assert all(c.token_count <= 100 for c in chunks)
    # The second chunk starts with the last 20 words of paragraph 1.
    assert body(chunks[1].text).startswith(" ".join(f"w1_{j}" for j in range(10, 30)))


def test_config_is_validated() -> None:
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=0)


# --------------------------------------------------------------------------- never split


def test_table_is_never_split() -> None:
    text = "\n\n".join([paragraph(1), paragraph(2), TABLE, paragraph(3)])
    chunks = chunk_document(make_doc(Section(["Doc", "S"], text)), ChunkConfig(80, 20))

    assert approx_token_count(TABLE) > 80  # the table alone is bigger than a chunk
    holders = [c for c in chunks if "| Plan | Price |" in c.text]
    assert len(holders) == 1
    assert TABLE in holders[0].text
    for row in TABLE.splitlines()[2:]:  # no row is repeated as overlap elsewhere
        assert sum(row in c.text for c in chunks) == 1


def test_code_block_is_never_split() -> None:
    text = "\n\n".join([paragraph(1), CODE, paragraph(2)])
    chunks = chunk_document(make_doc(Section(["Doc", "S"], text)), ChunkConfig(60, 10))

    holders = [c for c in chunks if "```bash" in c.text]
    assert len(holders) == 1
    assert CODE in holders[0].text  # blank line and "#" comment inside stay in the block
    assert sum("echo line 29" in c.text for c in chunks) == 1


def test_split_units_treats_tables_and_code_as_atomic() -> None:
    units = split_units("\n\n".join(["Intro text.", TABLE, CODE, "Outro text."]))
    assert [(u.atomic, u.text) for u in units] == [
        (False, "Intro text."),
        (True, TABLE),
        (True, CODE),
        (False, "Outro text."),
    ]


# --------------------------------------------------------------------------- ids + metadata


def test_chunk_ids_are_stable_and_unique() -> None:
    doc = make_doc(Section(["Doc", "S"], "\n\n".join(paragraph(i) for i in range(10))))
    config = ChunkConfig(100, 20)
    first = [c.chunk_id for c in chunk_document(doc, config)]
    second = [c.chunk_id for c in chunk_document(doc, config)]
    assert first == second
    assert len(set(first)) == len(first)


def test_chunks_carry_an_independent_copy_of_metadata() -> None:
    doc = make_doc(Section(["Doc", "S"], "text"))
    [chunk] = chunk_document(doc)
    assert (chunk.doc_id, chunk.title, chunk.status) == ("T1", "Doc", "current")
    assert chunk.allowed_roles == ["sales"]
    chunk.allowed_roles.append("hr")
    assert doc.allowed_roles == ["sales"]


# --------------------------------------------------------------------------- real corpus


def test_real_corpus_tables_and_code_blocks_survive_small_chunks() -> None:
    docs = load_corpus(ROOT / "corpus", ROOT / "metadata.json")
    chunks = chunk_documents(docs, ChunkConfig(chunk_size=120, overlap=20))

    atomic_blocks = [
        u.text for d in docs for s in d.sections for u in split_units(s.text) if u.atomic
    ]
    assert atomic_blocks  # the corpus does contain tables and code blocks
    for block in atomic_blocks:
        assert any(block in c.text for c in chunks), block[:60]

    for c in chunks:  # only a chunk holding a table or code block may exceed the limit
        if c.token_count > 120:
            assert any(u.atomic for u in split_units(body(c.text)))
