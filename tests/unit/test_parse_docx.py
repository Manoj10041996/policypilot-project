"""DOCX parser: headings, paragraphs, Word list numbering, tables, headers/footers and failures.

Documents are built in memory with python-docx, so every expected value is written out here.
"""

import io
import zipfile

import pytest
from docx import Document
from docx.document import Document as DocumentType
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.text.paragraph import Paragraph

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.docx_parser import PARSER_NAME, PARSER_VERSION, parse_docx


def to_bytes(document: DocumentType) -> bytes:
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def kinds(doc: ParsedDocument) -> list[tuple[str, str]]:
    return [(block.kind.value, block.text) for block in doc.blocks]


def only(doc: ParsedDocument, kind: BlockKind) -> list[TextBlock]:
    return [block for block in doc.blocks if block.kind is kind]


def list_number_id(document: DocumentType) -> int:
    """The numbering instance that the template's List Number style points at."""
    style = document.styles["List Number"].element
    num_id = style.find(f"{qn('w:pPr')}/{qn('w:numPr')}/{qn('w:numId')}")
    assert num_id is not None
    return int(num_id.get(qn("w:val")))


def set_numbering(paragraph: Paragraph, num_id: int, level: int) -> None:
    paragraph._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{level}"/>'
            f'<w:numId w:val="{num_id}"/></w:numPr>'
        )
    )


# --- Headings, paragraphs and sections ------------------------------------------------------------


def policy() -> DocumentType:
    document = Document()
    document.add_heading("CPS-SOP-231 Provisional Credit", level=1)
    document.add_heading("1 Purpose", level=2)
    document.add_paragraph("  Credit within 10 business days.  ")
    document.add_paragraph("")  # empty paragraphs are layout, not content
    document.add_heading("1.1 Exceptions", level=3)
    document.add_paragraph("New accounts: 20 business days.")
    document.add_heading("2 Scope", level=2)
    document.add_paragraph("All consumer accounts.")
    return document


def test_headings_and_paragraphs_in_document_order() -> None:
    doc = parse_docx(to_bytes(policy()))
    assert (doc.source_format, doc.parser, doc.parser_version) == (
        SourceFormat.DOCX,
        PARSER_NAME,
        PARSER_VERSION,
    )
    assert kinds(doc) == [
        ("heading", "CPS-SOP-231 Provisional Credit"),
        ("heading", "1 Purpose"),
        ("paragraph", "Credit within 10 business days."),  # surrounding spaces trimmed
        ("heading", "1.1 Exceptions"),
        ("paragraph", "New accounts: 20 business days."),
        ("heading", "2 Scope"),
        ("paragraph", "All consumer accounts."),
    ]
    assert [b.heading_level for b in only(doc, BlockKind.HEADING)] == [1, 2, 3, 2]


def test_section_paths_follow_heading_levels() -> None:
    doc = parse_docx(to_bytes(policy()))
    paths = {b.text: b.locator.section_path for b in doc.blocks}
    assert paths["New accounts: 20 business days."] == (
        "CPS-SOP-231 Provisional Credit",
        "1 Purpose",
        "1.1 Exceptions",
    )
    assert paths["All consumer accounts."] == ("CPS-SOP-231 Provisional Credit", "2 Scope")


def test_docx_blocks_have_no_page_numbers_and_valid_offsets() -> None:
    doc = parse_docx(to_bytes(policy()))
    assert all(b.locator.page is None for b in doc.blocks)  # Word computes pages when it renders
    for block in doc.blocks:
        assert doc.canonical_text[block.char_start : block.char_end] == block.text


def test_tabs_and_line_breaks_inside_a_paragraph_are_kept() -> None:
    document = Document()
    run = document.add_paragraph().add_run("Step 1")
    run.add_tab()
    run.add_text("Notify")
    run.add_break()
    run.add_text("in writing")
    assert parse_docx(to_bytes(document)).blocks[0].text == "Step 1\tNotify\nin writing"


# --- Lists ----------------------------------------------------------------------------------------


def test_bullets_and_numbered_items_with_word_continuous_numbering() -> None:
    document = Document()
    document.add_paragraph("Acknowledge.", style="List Number")
    document.add_paragraph("Investigate.", style="List Number")
    document.add_paragraph("Notes between the lists.")
    document.add_paragraph("ATM claims", style="List Bullet")
    document.add_paragraph("Decide.", style="List Number")  # same numbering instance: continues
    doc = parse_docx(to_bytes(document))
    assert [(b.kind.value, b.text, b.list_depth, b.list_ordinal) for b in doc.blocks] == [
        ("list_item", "Acknowledge.", 1, 1),
        ("list_item", "Investigate.", 1, 2),
        ("paragraph", "Notes between the lists.", None, None),
        ("list_item", "ATM claims", 1, None),
        ("list_item", "Decide.", 1, 3),
    ]


def test_deeper_levels_count_separately_and_restart_under_a_new_parent() -> None:
    document = Document()
    num_id = list_number_id(document)
    document.add_paragraph("Parent one", style="List Number")
    set_numbering(document.add_paragraph("Child a"), num_id, 1)
    set_numbering(document.add_paragraph("Child b"), num_id, 1)
    document.add_paragraph("Parent two", style="List Number")
    set_numbering(document.add_paragraph("Child again"), num_id, 1)
    doc = parse_docx(to_bytes(document))
    assert [(b.text, b.list_depth, b.list_ordinal) for b in doc.blocks] == [
        ("Parent one", 1, 1),
        ("Child a", 2, 1),
        ("Child b", 2, 2),
        ("Parent two", 1, 2),
        ("Child again", 2, 1),
    ]


def test_a_start_override_restarts_numbering() -> None:
    document = Document()
    num_id = list_number_id(document)
    document.add_paragraph("First list", style="List Number")
    document.add_paragraph("Second item", style="List Number")
    numbering = document.part.numbering_part.element
    abstract_id = next(
        num.find(qn("w:abstractNumId")).get(qn("w:val"))
        for num in numbering.findall(qn("w:num"))
        if num.get(qn("w:numId")) == str(num_id)
    )
    numbering.append(
        parse_xml(
            f'<w:num {nsdecls("w")} w:numId="900"><w:abstractNumId w:val="{abstract_id}"/>'
            '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'
        )
    )
    set_numbering(document.add_paragraph("Restarted"), 900, 0)
    doc = parse_docx(to_bytes(document))
    assert [b.list_ordinal for b in doc.blocks] == [1, 2, 1]


# --- Tables ---------------------------------------------------------------------------------------


def approval_table(document: DocumentType, bold: bool = True) -> None:
    document.add_heading("Approval limits", level=2)
    table = document.add_table(rows=4, cols=2)
    values = [("Amount", "Approver"), ("$500", "Team lead"), ("", ""), ("$5,000", "Senior manager")]
    for index, (row, (left, right)) in enumerate(zip(table.rows, values, strict=True)):
        for cell, text in zip(row.cells, (left, right), strict=True):
            run = cell.paragraphs[0].add_run(text)
            run.bold = bold and index == 0


def test_table_rows_keep_cells_and_bold_header_relationships() -> None:
    document = Document()
    approval_table(document)
    document.add_paragraph("After the table.")
    doc = parse_docx(to_bytes(document))
    rows = only(doc, BlockKind.TABLE_ROW)
    assert [(r.text, r.is_header_row, r.locator.row_index) for r in rows] == [
        ("Amount | Approver", True, 0),
        ("$500 | Team lead", False, 1),
        ("$5,000 | Senior manager", False, 3),  # the empty row is skipped, its index kept
    ]
    assert [(c.header, c.text) for c in rows[2].cells] == [
        ("Amount", "$5,000"),
        ("Approver", "Senior manager"),
    ]
    assert {r.locator.table_index for r in rows} == {0}
    assert {r.locator.section_path for r in rows} == {("Approval limits",)}
    assert doc.blocks[-1].text == "After the table."


def test_a_first_row_that_is_not_bold_is_not_a_header() -> None:
    document = Document()
    approval_table(document, bold=False)
    rows = only(parse_docx(to_bytes(document)), BlockKind.TABLE_ROW)
    assert not any(r.is_header_row for r in rows)
    assert all(c.header is None for r in rows for c in r.cells)


def test_merged_cells_are_reported() -> None:
    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Merged heading"
    table.cell(1, 0).text = "a"
    table.cell(1, 1).text = "b"
    doc = parse_docx(to_bytes(document))
    assert [r.text for r in only(doc, BlockKind.TABLE_ROW)] == ["Merged heading", "a | b"]
    assert doc.warnings == ("table 0 has merged cells; each merged value is kept once",)


def test_nested_tables_are_reported() -> None:
    document = Document()
    outer = document.add_table(rows=1, cols=1)
    outer.cell(0, 0).paragraphs[0].text = "Outer"
    outer.cell(0, 0).add_table(rows=1, cols=1).cell(0, 0).text = "Inner"
    doc = parse_docx(to_bytes(document))
    assert [r.text for r in only(doc, BlockKind.TABLE_ROW)] == ["Outer"]
    assert doc.warnings == ("table 0 contains nested tables; their text is not extracted",)


# --- Headers, footers and properties --------------------------------------------------------------


def test_headers_and_footers_are_kept_out_of_the_body_with_their_part() -> None:
    document = policy()
    section = document.sections[0]
    section.header.paragraphs[0].text = "Harborline Bank, N.A. · Internal Use Only · CPS-SOP-231"
    section.footer.paragraphs[0].text = "CPS-SOP-231 v2 · Uncontrolled when printed"
    section.different_first_page_header_footer = True
    section.first_page_header.paragraphs[0].text = "Cover page header"
    doc = parse_docx(to_bytes(document))
    assert "Internal Use Only" not in doc.canonical_text
    furniture = [(f.name, f.value, f.part) for f in doc.headers if "page_" in f.name]
    assert furniture == [
        (
            "page_header",
            "Harborline Bank, N.A. · Internal Use Only · CPS-SOP-231",
            "word/header1.xml",
        ),
        ("first_page_header", "Cover page header", "word/header2.xml"),
        ("page_footer", "CPS-SOP-231 v2 · Uncontrolled when printed", "word/footer1.xml"),
    ]


def test_core_properties_are_raw_headers_and_give_the_title() -> None:
    document = policy()
    document.core_properties.title = "Provisional Credit SOP"
    doc = parse_docx(to_bytes(document))
    fields = {f.name: f.value for f in doc.headers}
    assert fields["dc:title"] == "Provisional Credit SOP"
    assert doc.title == "Provisional Credit SOP"
    assert doc.warnings == ()


# --- Unsupported content and failures -------------------------------------------------------------


def test_tracked_changes_and_content_controls_are_reported() -> None:
    document = Document()
    paragraph = document.add_paragraph("Kept text.")
    paragraph._p.append(
        parse_xml(
            f'<w:ins {nsdecls("w")} w:id="1" w:author="a" w:date="2026-01-01T00:00:00Z">'
            "<w:r><w:t>Inserted</w:t></w:r></w:ins>"
        )
    )
    document.element.body.insert(
        0,
        parse_xml(
            f"<w:sdt {nsdecls('w')}><w:sdtContent><w:p><w:r><w:t>Control</w:t></w:r></w:p>"
            "</w:sdtContent></w:sdt>"
        ),
    )
    doc = parse_docx(to_bytes(document))
    assert doc.warnings == (
        "tracked changes present (1 insertions, 0 deletions); inserted and deleted text are "
        "not extracted",
        "1 content controls present; their text is not extracted",
    )


@pytest.mark.parametrize(
    ("element", "warning"),
    [
        (
            "<w:r><w:pict><w:txbxContent/></w:pict></w:r>",
            "1 text boxes present; their text is not extracted",
        ),
        (
            '<w:r><w:footnoteReference w:id="1"/></w:r>',
            "1 footnote or endnote references present; the notes are not extracted",
        ),
        ('<w:r><w:commentReference w:id="1"/></w:r>', "1 comments present; they are not extracted"),
        ("<w:r><w:drawing/></w:r>", "1 images or embedded objects present; they are not extracted"),
    ],
)
def test_other_unextracted_content_is_reported(element: str, warning: str) -> None:
    document = Document()
    paragraph = document.add_paragraph("Visible.")
    paragraph._p.append(parse_xml(element.replace("<w:r>", f"<w:r {nsdecls('w')}>", 1)))
    doc = parse_docx(to_bytes(document))
    assert doc.blocks[0].text == "Visible."
    assert doc.warnings == (warning,)


def test_document_without_text_is_rejected() -> None:
    document = Document()
    document.add_paragraph("   ")
    with pytest.raises(DocumentParseError, match="no text content in the document body"):
        parse_docx(to_bytes(document))


def test_not_a_package_is_rejected_with_the_structural_reason() -> None:
    with pytest.raises(DocumentParseError) as error:
        parse_docx(b"plain text")
    assert error.value.source_format is SourceFormat.DOCX
    assert "ZIP" in error.value.reason


def test_malformed_document_xml_names_the_error_type_only() -> None:
    source = zipfile.ZipFile(io.BytesIO(to_bytes(policy())))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as target:
        for name in source.namelist():
            body = source.read(name)
            target.writestr(name, b"<w:document" if name == "word/document.xml" else body)
    with pytest.raises(DocumentParseError, match=r"could not be opened \(\w+\)"):
        parse_docx(buffer.getvalue())
