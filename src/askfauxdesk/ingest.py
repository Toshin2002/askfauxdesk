"""Load raw documents from the corpus into a common ParsedDocument structure.

Each parser turns one file into a ParsedDocument: a title, some document-level
metadata, and a list of Sections. A Section is a piece of text plus the path of
headings it sits under, e.g. ["API Reference", "Tickets", "Create a ticket"].
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import docx
import pdfplumber
import yaml
from bs4 import BeautifulSoup, NavigableString, Tag
from docx.table import Table
from docx.text.paragraph import Paragraph


@dataclass
class Section:
    heading_path: list[str]
    text: str


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    source_path: str
    format: str
    sections: list[Section] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)  # what the parser found in the file
    # Corpus-level metadata from metadata.json (see attach_metadata).
    department: str | None = None
    access_level: str | None = None
    allowed_roles: list[str] = field(default_factory=list)  # empty = visible to nobody
    effective_date: date | None = None
    version: str | None = None
    status: str | None = None
    supersedes: str | None = None


# --------------------------------------------------------------------------- Markdown

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_HORIZONTAL_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")


def _split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Return (front matter as a dict, the rest of the document)."""
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    return yaml.safe_load(match.group(1)) or {}, text[match.end() :]


def parse_markdown(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    metadata, body = _split_front_matter(path.read_text(encoding="utf-8"))

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (heading level, heading text), outermost first
    buffer: list[str] = []
    first_h1: str | None = None
    in_fence = False

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section([title for _, title in stack], text))
        buffer.clear()

    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue
        if not in_fence:
            heading = _HEADING.match(line)
            if heading:
                flush()
                level, title = len(heading.group(1)), heading.group(2)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                if level == 1 and first_h1 is None:
                    first_h1 = title
                continue
            if _HORIZONTAL_RULE.match(line):
                continue
        buffer.append(line)
    flush()

    return ParsedDocument(
        doc_id=doc_id or path.stem,
        title=metadata.get("title") or first_h1 or path.stem,
        source_path=path.as_posix(),
        format="md",
        sections=sections,
        metadata=metadata,
    )


# --------------------------------------------------------------------------- HTML

_DROP_TAGS = ["head", "nav", "footer", "style", "script", "noscript"]
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_TAGS = {"p", "ul", "ol", "pre", "table", "blockquote"}


def _clean(text: str) -> str:
    """Collapse runs of whitespace into single spaces."""
    return " ".join(text.split())


def _block_text(tag: Tag) -> str:
    """Text of a block element; list items and paragraphs go on separate lines."""
    if tag.name == "pre":
        return tag.get_text().strip()
    items = tag.find_all(["p", "li"])
    if items:
        return "\n".join(_clean(item.get_text()) for item in items)
    return _clean(tag.get_text())


def parse_html(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")

    title = _clean(soup.title.get_text()) if soup.title else ""
    metadata = {
        meta["name"]: meta["content"]
        for meta in soup.find_all("meta")
        if meta.get("name") and meta.get("content")
    }
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def path_now() -> list[str]:
        return [heading for _, heading in stack]

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section(path_now(), text))
        buffer.clear()

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                if child.strip():
                    buffer.append(_clean(child))
                continue
            if not isinstance(child, Tag):
                continue
            if child.name in _HEADING_TAGS:
                flush()
                level = int(child.name[1])
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, _clean(child.get_text())))
            elif child.name == "details":
                # FAQ entry: keep question and answer together in one section.
                flush()
                summary = child.find("summary")
                question = _clean(summary.get_text()) if summary else ""
                if summary:
                    summary.extract()
                answer = _block_text(child)
                sections.append(Section(path_now() + [question], f"Q: {question}\nA: {answer}"))
            elif child.name in _BLOCK_TAGS:
                buffer.append(_block_text(child))
            else:
                walk(child)  # containers such as div, main, section, article

    walk(soup.body or soup)
    flush()

    return ParsedDocument(
        doc_id=doc_id or path.stem,
        title=title or path.stem,
        source_path=path.as_posix(),
        format="html",
        sections=sections,
        metadata=metadata,
    )


# --------------------------------------------------------------------------- PDF

_CID_GLYPH = re.compile(r"\(cid:\d+\)")  # glyphs the PDF font has no character for


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Render table rows as a Markdown table; the first row is the header."""
    if not rows:
        return ""
    width = max(len(row) for row in rows)

    def cell(value: str | None) -> str:
        return "" if value is None else _clean(str(value)).replace("|", "\\|")

    grid = [[cell(value) for value in row] + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(grid[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in grid[1:]]
    return "\n".join(lines)


def _outside(bboxes: list[tuple[float, float, float, float]]):
    """Return a filter that keeps PDF objects whose centre is outside every bbox."""

    def keep(obj: dict[str, Any]) -> bool:
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in bboxes)

    return keep


def parse_pdf(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    pages: list[tuple[int, str, list[str]]] = []  # (page number, text, tables as Markdown)

    with pdfplumber.open(path) as pdf:
        info = {
            key: value
            for key, value in (pdf.metadata or {}).items()
            if isinstance(value, str) and value.strip()
        }
        for number, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            # Extract text only from outside the tables, so table content is not duplicated.
            text = page.filter(_outside([t.bbox for t in tables])).extract_text() or ""
            text = _CID_GLYPH.sub("•", text).strip()
            pages.append((number, text, [table_to_markdown(t.extract()) for t in tables]))

    first_line = next((line.strip() for _, text, _ in pages for line in text.splitlines()), "")
    title = info.get("Title") or first_line or path.stem

    sections: list[Section] = []
    for number, text, tables in pages:
        page_path = [title, f"Page {number}"]
        if text:
            sections.append(Section(page_path, text))
        for index, table in enumerate(tables, start=1):
            if table:
                sections.append(Section(page_path + [f"Table {index}"], table))

    return ParsedDocument(
        doc_id=doc_id or path.stem,
        title=title,
        source_path=path.as_posix(),
        format="pdf",
        sections=sections,
        metadata={**info, "page_count": len(pages)},
    )


# --------------------------------------------------------------------------- DOCX

_DOCX_HEADING_STYLE = re.compile(r"^Heading (\d)$")


def _docx_heading_level(style_name: str) -> int | None:
    """0 for the Title style, N for 'Heading N', None for anything else."""
    if style_name == "Title":
        return 0
    match = _DOCX_HEADING_STYLE.match(style_name)
    return int(match.group(1)) if match else None


def parse_docx(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    document = docx.Document(str(path))
    props = document.core_properties
    metadata = {
        name: getattr(props, name)
        for name in ("title", "subject", "author", "created", "modified")
        if getattr(props, name)
    }

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    title_paragraph: str | None = None

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section([heading for _, heading in stack], text))
        buffer.clear()

    # Walk the body in document order so tables stay under the heading they follow.
    for element in document.element.body.iterchildren():
        kind = element.tag.rsplit("}", 1)[-1]
        if kind == "tbl":
            rows = [[cell.text for cell in row.cells] for row in Table(element, document).rows]
            buffer.append(table_to_markdown(rows))
            continue
        if kind != "p":
            continue

        paragraph = Paragraph(element, document)
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style is not None else ""

        level = _docx_heading_level(style)
        if level is not None:
            flush()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
            if level == 0 and title_paragraph is None:
                title_paragraph = text
            continue

        numbered = element.pPr is not None and element.pPr.numPr is not None
        buffer.append(f"- {text}" if numbered or style.startswith("List") else text)
    flush()

    return ParsedDocument(
        doc_id=doc_id or path.stem,
        title=title_paragraph or props.title or path.stem,
        source_path=path.as_posix(),
        format="docx",
        sections=sections,
        metadata=metadata,
    )


# --------------------------------------------------------------------------- CSV

# CSVs with fewer data rows than this become one Markdown table; larger ones, one record per row.
SMALL_CSV_ROW_LIMIT = 20


def parse_csv(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as file:  # utf-8-sig drops an Excel BOM
        rows = [row for row in csv.reader(file) if any(cell.strip() for cell in row)]
    header, records = (rows[0], rows[1:]) if rows else ([], [])
    title = path.stem.replace("_", " ")

    sections: list[Section] = []
    if header and len(records) < SMALL_CSV_ROW_LIMIT:
        sections.append(Section([title], table_to_markdown([header, *records])))
    else:
        for record in records:
            pairs = [
                f"{name.replace('_', ' ')}: {value.strip()}"
                for name, value in zip(header, record, strict=False)
                if value.strip()
            ]
            sections.append(Section([title, record[0].strip()], "; ".join(pairs)))

    return ParsedDocument(
        doc_id=doc_id or path.stem,
        title=title,
        source_path=path.as_posix(),
        format="csv",
        sections=sections,
        metadata={"row_count": len(records), "columns": header},
    )


# --------------------------------------------------------------------------- Corpus

PARSERS: dict[str, Callable[..., ParsedDocument]] = {
    ".md": parse_markdown,
    ".html": parse_html,
    ".htm": parse_html,
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".csv": parse_csv,
}


class MissingMetadataError(Exception):
    """A corpus file has no entry in metadata.json."""


def parse_file(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    """Parse one file with the parser that matches its extension."""
    path = Path(path)
    parser = PARSERS.get(path.suffix.lower())
    if parser is None:
        raise ValueError(f"No parser for file type {path.suffix!r}: {path}")
    return parser(path, doc_id)


def load_metadata(metadata_path: str | Path) -> dict[Path, dict[str, Any]]:
    """Read metadata.json into {absolute file path: entry}.

    Entry paths in metadata.json are relative to the folder that holds metadata.json.
    """
    metadata_path = Path(metadata_path)
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    base = metadata_path.parent
    return {(base / entry["path"]).resolve(): entry for entry in data["documents"]}


def attach_metadata(doc: ParsedDocument, entry: dict[str, Any]) -> None:
    """Copy a metadata.json entry onto a parsed document."""
    doc.doc_id = entry["id"]
    doc.department = entry.get("department")
    doc.access_level = entry.get("access_level")
    doc.allowed_roles = list(entry.get("allowed_roles") or [])
    effective = entry.get("effective_date")
    doc.effective_date = date.fromisoformat(effective) if effective else None
    doc.version = None if entry.get("version") is None else str(entry["version"])
    doc.status = entry.get("status")
    doc.supersedes = entry.get("supersedes")


def load_corpus(corpus_dir: str | Path, metadata_path: str | Path) -> list[ParsedDocument]:
    """Parse every file under corpus_dir and attach its metadata.json entry.

    Raises MissingMetadataError, naming every offending file, if any file has no entry.
    """
    entries = load_metadata(metadata_path)
    files = sorted(p for p in Path(corpus_dir).rglob("*") if p.is_file())

    missing = [p for p in files if p.resolve() not in entries]
    if missing:
        names = "\n  ".join(p.as_posix() for p in missing)
        raise MissingMetadataError(
            f"{len(missing)} file(s) have no metadata.json entry:\n  {names}"
        )

    documents = []
    for path in files:
        entry = entries[path.resolve()]
        doc = parse_file(path, doc_id=entry["id"])
        attach_metadata(doc, entry)
        documents.append(doc)
    return sorted(documents, key=lambda doc: doc.doc_id)
