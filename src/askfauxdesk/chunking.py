"""Split ParsedDocument sections into retrievable chunks.

Rules:
- A section that fits in `chunk_size` tokens (prefix included) stays one chunk.
- Longer sections are split on paragraph boundaries, with ~`overlap` tokens of the
  previous chunk repeated at the start of the next one.
- Markdown tables and fenced code blocks are never split, even if that makes a chunk
  larger than `chunk_size`.
- Every chunk's text starts with "<doc title> > <heading path>".
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date

from askfauxdesk.ingest import ParsedDocument

TokenCounter = Callable[[str], int]

_APPROX_TOKEN = re.compile(r"\w+|[^\w\s]")
_FENCE = re.compile(r"^\s*(```|~~~)")


def approx_token_count(text: str) -> int:
    """Rough token count: one per word or punctuation mark.

    A stand-in until the embedding model is chosen; pass that model's tokenizer
    as `count_tokens` to get exact counts.
    """
    return len(_APPROX_TOKEN.findall(text))


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 500  # max tokens per chunk, prefix included
    overlap: int = 50  # tokens repeated from the end of the previous chunk

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    position: int  # order of the chunk within its document, from 0
    heading_path: list[str]
    text: str  # prefix line + body; this is what gets embedded
    token_count: int
    # Copy of the document's metadata, so each chunk can be filtered on its own.
    title: str
    source_path: str
    format: str
    department: str | None = None
    access_level: str | None = None
    allowed_roles: list[str] = field(default_factory=list)
    effective_date: date | None = None
    version: str | None = None
    status: str | None = None
    supersedes: str | None = None


@dataclass
class _Unit:
    text: str
    atomic: bool  # tables and code blocks: never split, never used as overlap


# --------------------------------------------------------------------------- splitting


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def split_units(text: str) -> list[_Unit]:
    """Break section text into paragraphs, tables and code blocks, in order."""
    units: list[_Unit] = []
    paragraph: list[str] = []
    lines = text.splitlines()

    def end_paragraph() -> None:
        if paragraph:
            units.append(_Unit("\n".join(paragraph), atomic=False))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        fence = _FENCE.match(line)
        if fence:  # code block: everything up to the closing fence, blank lines included
            end_paragraph()
            block = [line]
            i += 1
            while i < len(lines):
                block.append(lines[i])
                i += 1
                if lines[i - 1].strip().startswith(fence.group(1)):
                    break
            units.append(_Unit("\n".join(block), atomic=True))
            continue
        if _is_table_line(line):  # table: consecutive lines starting with "|"
            end_paragraph()
            block = []
            while i < len(lines) and _is_table_line(lines[i]):
                block.append(lines[i])
                i += 1
            units.append(_Unit("\n".join(block), atomic=True))
            continue
        if line.strip():
            paragraph.append(line)
        else:
            end_paragraph()
        i += 1
    end_paragraph()
    return units


def _word_groups(text: str, budget: int, count: TokenCounter) -> list[str]:
    """Split text into runs of whole words, each within `budget` tokens."""
    groups: list[str] = []
    current: list[str] = []
    used = 0
    for word in text.split():
        size = count(word)
        if current and used + size > budget:
            groups.append(" ".join(current))
            current, used = [], 0
        current.append(word)
        used += size
    if current:
        groups.append(" ".join(current))
    return groups


def _fit_units(units: list[_Unit], budget: int, count: TokenCounter) -> list[_Unit]:
    """Break plain paragraphs that exceed the budget into lines, then into words."""
    fitted: list[_Unit] = []
    for unit in units:
        if unit.atomic or count(unit.text) <= budget:
            fitted.append(unit)
            continue
        for line in unit.text.splitlines():
            if count(line) <= budget:
                fitted.append(_Unit(line, atomic=False))
            else:
                fitted.extend(_Unit(g, atomic=False) for g in _word_groups(line, budget, count))
    return fitted


def _overlap_tail(units: list[_Unit], overlap: int, count: TokenCounter) -> list[_Unit]:
    """The last ~`overlap` tokens of plain text at the end of a chunk (none after a table)."""
    if overlap == 0:
        return []
    words: list[str] = []
    used = 0
    for unit in reversed(units):
        if unit.atomic:
            break
        for word in reversed(unit.text.split()):
            size = count(word)
            if used + size > overlap:
                return [_Unit(" ".join(reversed(words)), atomic=False)] if words else []
            words.append(word)
            used += size
    return [_Unit(" ".join(reversed(words)), atomic=False)] if words else []


def _pack(units: list[_Unit], budget: int, overlap: int, count: TokenCounter) -> list[str]:
    """Greedily pack units into chunk bodies of at most `budget` tokens."""
    bodies: list[list[_Unit]] = []
    current: list[_Unit] = []
    used = 0
    for unit in units:
        size = count(unit.text)
        if current and used + size > budget:
            bodies.append(current)
            current = _overlap_tail(current, overlap, count)
            used = sum(count(u.text) for u in current)
            if current and used + size > budget:  # overlap doesn't fit next to this unit
                current, used = [], 0
        current.append(unit)
        used += size
    if current:
        bodies.append(current)
    return ["\n\n".join(u.text for u in body) for body in bodies]


# --------------------------------------------------------------------------- chunking


def _prefix(doc: ParsedDocument, heading_path: list[str]) -> str:
    path = heading_path[1:] if heading_path and heading_path[0] == doc.title else heading_path
    return " > ".join([doc.title, *path])


def _chunk_id(doc_id: str, position: int, text: str) -> str:
    return hashlib.sha256(f"{doc_id}|{position}|{text}".encode()).hexdigest()[:16]


def chunk_document(
    doc: ParsedDocument,
    config: ChunkConfig | None = None,
    count_tokens: TokenCounter = approx_token_count,
) -> list[Chunk]:
    config = config or ChunkConfig()
    chunks: list[Chunk] = []

    for section in doc.sections:
        prefix = _prefix(doc, section.heading_path)
        whole = f"{prefix}\n\n{section.text}"
        if count_tokens(whole) <= config.chunk_size:
            bodies = [section.text]
        else:
            budget = max(config.chunk_size - count_tokens(prefix), 1)
            units = _fit_units(split_units(section.text), budget, count_tokens)
            bodies = _pack(units, budget, config.overlap, count_tokens)

        for body in bodies:
            text = f"{prefix}\n\n{body}"
            position = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc.doc_id, position, text),
                    doc_id=doc.doc_id,
                    position=position,
                    heading_path=list(section.heading_path),
                    text=text,
                    token_count=count_tokens(text),
                    title=doc.title,
                    source_path=doc.source_path,
                    format=doc.format,
                    department=doc.department,
                    access_level=doc.access_level,
                    allowed_roles=list(doc.allowed_roles),
                    effective_date=doc.effective_date,
                    version=doc.version,
                    status=doc.status,
                    supersedes=doc.supersedes,
                )
            )
    return chunks


def chunk_documents(
    docs: Iterable[ParsedDocument],
    config: ChunkConfig | None = None,
    count_tokens: TokenCounter = approx_token_count,
) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, config, count_tokens)]
