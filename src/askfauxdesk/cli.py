"""Command-line interface: `askfauxdesk <command>`."""

from __future__ import annotations

import argparse
import os
import sys

from askfauxdesk.ingest import MissingMetadataError, load_corpus

DEFAULT_CORPUS_DIR = "Context-folder/corpus"
DEFAULT_METADATA_PATH = "Context-folder/metadata.json"


def inspect_corpus(corpus_dir: str, metadata_path: str) -> int:
    """Parse the whole corpus and print one summary row per document."""
    try:
        documents = load_corpus(corpus_dir, metadata_path)
    except MissingMetadataError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    header = ["doc_id", "format", "sections", "chars", "status", "allowed_roles"]
    rows = [
        [
            doc.doc_id,
            doc.format,
            str(len(doc.sections)),
            f"{sum(len(s.text) for s in doc.sections):,}",
            doc.status or "-",
            ", ".join(doc.allowed_roles) or "-",
        ]
        for doc in documents
    ]
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    numeric = {2, 3}  # right-align the number columns

    def line(cells: list[str]) -> str:
        return "  ".join(
            cell.rjust(width) if i in numeric else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()

    print(line(header))
    print(line(["-" * width for width in widths]))
    for row in rows:
        print(line(row))

    sections = sum(len(doc.sections) for doc in documents)
    chars = sum(len(s.text) for doc in documents for s in doc.sections)
    print(f"\n{len(documents)} documents, {sections} sections, {chars:,} characters")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="askfauxdesk", description="AskFauxdesk RAG assistant")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="parse the whole corpus and print a summary")
    inspect.add_argument(
        "--corpus-dir",
        default=os.environ.get("CORPUS_DIR", DEFAULT_CORPUS_DIR),
        help="folder of documents to parse (env: CORPUS_DIR)",
    )
    inspect.add_argument(
        "--metadata",
        default=os.environ.get("METADATA_PATH", DEFAULT_METADATA_PATH),
        help="path to metadata.json (env: METADATA_PATH)",
    )

    args = parser.parse_args(argv)
    if args.command == "inspect":
        return inspect_corpus(args.corpus_dir, args.metadata)
    return 2  # unreachable: argparse rejects unknown commands


if __name__ == "__main__":
    sys.exit(main())
