"""Tests for the document parsers, using real files from the corpus."""

from datetime import date
from pathlib import Path

import pytest

from askfauxdesk.ingest import (
    ParsedDocument,
    parse_csv,
    parse_docx,
    parse_html,
    parse_markdown,
    parse_pdf,
    table_to_markdown,
)

CORPUS = Path(__file__).resolve().parents[1] / "Context-folder" / "corpus"
API_REFERENCE = CORPUS / "markdown" / "api_reference.md"
FAQ = CORPUS / "html" / "help_center_faq.html"
PRICING = CORPUS / "pdf" / "pricing_sheet_2026.pdf"
PLAYBOOK = CORPUS / "docx" / "sales_playbook.docx"
SLA = CORPUS / "csv" / "sla_by_plan.csv"
TICKETS = CORPUS / "csv" / "support_tickets_export.csv"


def all_text(doc: ParsedDocument) -> str:
    return "\n".join(section.text for section in doc.sections)


def find_section(doc: ParsedDocument, heading_path: list[str]):
    matches = [s for s in doc.sections if s.heading_path == heading_path]
    assert matches, f"no section with heading path {heading_path}"
    return matches[0]


# --------------------------------------------------------------------------- Markdown


@pytest.fixture(scope="module")
def api_doc() -> ParsedDocument:
    return parse_markdown(API_REFERENCE)


def test_markdown_basic_fields(api_doc: ParsedDocument) -> None:
    assert api_doc.doc_id == "api_reference"
    assert api_doc.format == "md"
    assert api_doc.title == "Fauxdesk REST API Reference (v2)"
    assert api_doc.source_path.endswith("corpus/markdown/api_reference.md")


def test_markdown_front_matter_goes_to_metadata(api_doc: ParsedDocument) -> None:
    assert api_doc.metadata["version"] == "v2"
    assert api_doc.metadata["department"] == "Engineering"
    assert api_doc.metadata["last_updated"] == date(2026, 9, 8)


def test_markdown_front_matter_not_in_text(api_doc: ParsedDocument) -> None:
    text = all_text(api_doc)
    assert "department:" not in text
    assert "last_updated:" not in text


def test_markdown_nested_heading_path(api_doc: ParsedDocument) -> None:
    section = find_section(api_doc, [api_doc.title, "Tickets", "Create a ticket"])
    assert section.text


def test_markdown_keeps_code_blocks(api_doc: ParsedDocument) -> None:
    section = find_section(api_doc, [api_doc.title, "Base URL"])
    assert "```" in section.text
    assert "https://api.fauxdesk.example/v2" in section.text


def test_markdown_no_empty_sections(api_doc: ParsedDocument) -> None:
    assert all(section.text.strip() for section in api_doc.sections)


def test_markdown_doc_id_override() -> None:
    assert parse_markdown(API_REFERENCE, doc_id="D02").doc_id == "D02"


def test_markdown_hash_inside_code_fence_is_not_a_heading(tmp_path: Path) -> None:
    md = tmp_path / "fence.md"
    md.write_text("# Title\n\n```bash\n# just a comment\necho hi\n```\n", encoding="utf-8")
    doc = parse_markdown(md)
    assert [s.heading_path for s in doc.sections] == [["Title"]]
    assert "# just a comment" in doc.sections[0].text


# --------------------------------------------------------------------------- HTML


@pytest.fixture(scope="module")
def faq_doc() -> ParsedDocument:
    return parse_html(FAQ)


def test_html_basic_fields(faq_doc: ParsedDocument) -> None:
    assert faq_doc.doc_id == "help_center_faq"
    assert faq_doc.format == "html"
    assert faq_doc.title == "Fauxdesk Help Center — Frequently Asked Questions"
    assert faq_doc.metadata["last-updated"] == "2026-09-20"


def test_html_drops_nav_footer_and_style(faq_doc: ParsedDocument) -> None:
    text = all_text(faq_doc)
    assert "Sign in" not in text  # nav
    assert "©" not in text  # footer
    assert "font-family" not in text  # style


def test_html_extracts_every_faq_pair(faq_doc: ParsedDocument) -> None:
    qa = [s for s in faq_doc.sections if s.text.startswith("Q: ")]
    assert len(qa) == 11


def test_html_faq_heading_path_and_answer(faq_doc: ParsedDocument) -> None:
    path = ["Frequently Asked Questions", "Plans & billing", "Can I get a refund?"]
    section = find_section(faq_doc, path)  # also checks &amp; was decoded
    assert section.text.startswith("Q: Can I get a refund?\nA: ")
    assert "within 30 days of purchase" in section.text


def test_html_keeps_intro_paragraph(faq_doc: ParsedDocument) -> None:
    section = find_section(faq_doc, ["Frequently Asked Questions"])
    assert "support@fauxdesk.example" in section.text


# --------------------------------------------------------------------------- PDF


@pytest.fixture(scope="module")
def pricing_doc() -> ParsedDocument:
    return parse_pdf(PRICING)


def tables(doc: ParsedDocument) -> list[str]:
    return [s.text for s in doc.sections if s.heading_path[-1].startswith("Table ")]


def test_pdf_basic_fields(pricing_doc: ParsedDocument) -> None:
    assert pricing_doc.doc_id == "pricing_sheet_2026"
    assert pricing_doc.format == "pdf"
    assert pricing_doc.title == "Fauxdesk Pricing Sheet 2026"
    assert pricing_doc.metadata["page_count"] == 1


def test_pdf_growth_row_keeps_annual_and_monthly_together(pricing_doc: ParsedDocument) -> None:
    rows = tables(pricing_doc)[0].splitlines()
    assert rows[0] == "| Plan | SKU | Annual billing | Monthly billing | Agents |"
    assert "| Growth | PLN-GRW-02 | $29 | $35 | Unlimited |" in rows


def test_pdf_finds_both_tables(pricing_doc: ParsedDocument) -> None:
    found = tables(pricing_doc)
    assert len(found) == 2
    assert "| ReplyAssist AI drafts | No | 500 / agent / month | Unlimited |" in found[1]


def test_pdf_tables_not_duplicated_in_page_text(pricing_doc: ParsedDocument) -> None:
    page_text = find_section(pricing_doc, [pricing_doc.title, "Page 1"]).text
    assert "PLN-GRW-02" not in page_text
    assert "Plan prices" in page_text  # text around the tables is kept


def test_pdf_replaces_unmapped_glyphs(pricing_doc: ParsedDocument) -> None:
    assert "(cid:" not in all_text(pricing_doc)
    assert "• Free trial: 14 days" in all_text(pricing_doc)


def test_table_to_markdown_handles_empty_cells_and_pipes() -> None:
    md = table_to_markdown([["A", "B"], ["x|y", None], ["short"]])
    assert md.splitlines() == ["| A | B |", "|---|---|", "| x\\|y |  |", "| short |  |"]


# --------------------------------------------------------------------------- DOCX


@pytest.fixture(scope="module")
def playbook_doc() -> ParsedDocument:
    return parse_docx(PLAYBOOK)


def test_docx_basic_fields(playbook_doc: ParsedDocument) -> None:
    assert playbook_doc.doc_id == "sales_playbook"
    assert playbook_doc.format == "docx"
    assert playbook_doc.title == "Sales Playbook 2026"
    assert playbook_doc.metadata["title"] == "Sales Playbook 2026"


def test_docx_table_stays_under_its_heading(playbook_doc: ParsedDocument) -> None:
    section = find_section(playbook_doc, [playbook_doc.title, "3. Discount approvals"])
    assert "| Discount on list price | Who can approve |" in section.text
    assert "| Up to 15% | Account Executive |" in section.text
    assert "Never discount monthly billing" in section.text  # paragraph after the table


def test_docx_list_items_become_markdown_bullets(playbook_doc: ParsedDocument) -> None:
    section = find_section(playbook_doc, [playbook_doc.title, "4. Enterprise deals"])
    assert "- Enterprise has a minimum of 10 agents and is billed annually." in section.text


def test_docx_nested_heading_path(playbook_doc: ParsedDocument) -> None:
    path = [
        playbook_doc.title,
        "5. Handling common objections",
        '"Do you support single sign-on?"',
    ]
    assert "SAML 2.0" in find_section(playbook_doc, path).text


# --------------------------------------------------------------------------- CSV


def test_small_csv_becomes_one_markdown_table() -> None:
    doc = parse_csv(SLA)
    assert doc.format == "csv"
    assert doc.metadata["row_count"] == 3
    assert len(doc.sections) == 1
    rows = doc.sections[0].text.splitlines()
    assert rows[0].startswith("| plan | sku | monthly_uptime_commitment |")
    assert "| Growth | PLN-GRW-02 | 99.9% | 4 hours | 12 hours |" in rows[3]


def test_large_csv_becomes_one_record_per_row() -> None:
    doc = parse_csv(TICKETS)
    assert doc.metadata["row_count"] == 50
    assert len(doc.sections) == 50
    record = find_section(doc, ["support tickets export", "TCK-10501"])
    assert record.text.startswith("ticket id: TCK-10501; created date: 2026-11-07;")
    assert "error code: E-4290" in record.text
    assert "csat score" not in record.text  # empty cells are left out
