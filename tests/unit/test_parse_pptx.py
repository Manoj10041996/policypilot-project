"""PPTX parser: slide numbers, titles, body text, tables, speaker notes and failures.

Decks are built in memory with python-pptx, so every expected value is written out here.
"""

import io
import zipfile

import pytest
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.presentation import Presentation as PresentationType
from pptx.slide import Slide
from pptx.util import Inches

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.pptx_parser import PARSER_NAME, PARSER_VERSION, parse_pptx

TITLE_ONLY = 5
TITLE_AND_CONTENT = 1
TITLE_SLIDE = 0
BLANK = 6


def to_bytes(deck: PresentationType) -> bytes:
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


def add_slide(deck: PresentationType, layout: int, title: str | None = None) -> Slide:
    slide = deck.slides.add_slide(deck.slide_layouts[layout])
    if title is not None:
        assert slide.shapes.title is not None
        slide.shapes.title.text = title
    return slide


def set_body(slide: Slide, *paragraphs: str) -> None:
    frame = slide.placeholders[1].text_frame
    frame.text = paragraphs[0]
    for text in paragraphs[1:]:
        frame.add_paragraph().text = text


def set_notes(slide: Slide, *paragraphs: str) -> None:
    frame = slide.notes_slide.notes_text_frame
    assert frame is not None
    frame.text = paragraphs[0]
    for text in paragraphs[1:]:
        frame.add_paragraph().text = text


def training_deck() -> bytes:
    deck = Presentation()
    first = add_slide(deck, TITLE_SLIDE, "TRN-07 | 2025 Annual Refresher: What Changed")
    first.placeholders[1].text_frame.text = "Harborline Bank · Operations Training"
    set_notes(first, "Open by framing the session.")
    second = add_slide(deck, TITLE_AND_CONTENT, "What changed in 2025")
    set_body(second, "High-value approval routing was reinforced", "Notices go out on time")
    set_notes(second, "Stress the new routing.", "Take questions at the end.")
    return to_bytes(deck)


def kinds_and_texts(doc: ParsedDocument, slide: int) -> list[tuple[str, str]]:
    return [(b.kind.value, b.text) for b in doc.blocks if b.locator.slide == slide]


def rows(doc: ParsedDocument) -> list[TextBlock]:
    return [block for block in doc.blocks if block.kind is BlockKind.TABLE_ROW]


# --- Slides, titles, body text and notes ---------------------------------------------------------


def test_slides_keep_order_numbers_titles_body_and_notes() -> None:
    doc = parse_pptx(training_deck())
    assert kinds_and_texts(doc, 1) == [
        ("heading", "TRN-07 | 2025 Annual Refresher: What Changed"),
        ("paragraph", "Harborline Bank · Operations Training"),
        ("speaker_notes", "Open by framing the session."),
    ]
    assert kinds_and_texts(doc, 2) == [
        ("heading", "What changed in 2025"),
        ("paragraph", "High-value approval routing was reinforced"),
        ("paragraph", "Notices go out on time"),
        ("speaker_notes", "Stress the new routing."),
        ("speaker_notes", "Take questions at the end."),
    ]
    assert [b.locator.slide for b in doc.blocks] == [1, 1, 1, 2, 2, 2, 2, 2]


def test_title_is_a_heading_and_sets_the_section_path_for_body_and_notes() -> None:
    doc = parse_pptx(training_deck())
    title = doc.blocks[3]
    assert (title.kind, title.heading_level) == (BlockKind.HEADING, 1)
    assert {b.locator.section_path for b in doc.blocks if b.locator.slide == 2} == {
        ("What changed in 2025",)
    }


def test_slide_without_a_title_has_an_empty_section_path() -> None:
    deck = Presentation()
    slide = add_slide(deck, BLANK)
    slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text_frame.text = "Loose"
    doc = parse_pptx(to_bytes(deck))
    (block,) = doc.blocks
    assert (block.kind, block.text, block.locator.section_path) == (
        BlockKind.PARAGRAPH,
        "Loose",
        (),
    )


def test_line_breaks_become_newlines_and_surrounding_whitespace_is_trimmed() -> None:
    deck = Presentation()
    slide = add_slide(deck, TITLE_AND_CONTENT, "Breaks")
    frame = slide.placeholders[1].text_frame
    frame.text = "  first line"
    paragraph = frame.paragraphs[0]
    paragraph.add_line_break()
    paragraph.add_run().text = "second line  "
    frame.add_paragraph().text = "   "  # whitespace only: skipped
    doc = parse_pptx(to_bytes(deck))
    assert kinds_and_texts(doc, 1) == [
        ("heading", "Breaks"),
        ("paragraph", "first line\nsecond line"),
    ]


def test_text_inside_groups_is_extracted_in_order() -> None:
    deck = Presentation()
    slide = add_slide(deck, TITLE_ONLY, "Grouped")
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(1), Inches(2), Inches(3), Inches(1)).text_frame.text = "inner"
    slide.shapes.add_textbox(Inches(1), Inches(4), Inches(3), Inches(1)).text_frame.text = "after"
    doc = parse_pptx(to_bytes(deck))
    assert [b.text for b in doc.blocks] == ["Grouped", "inner", "after"]


# --- Tables ------------------------------------------------------------------------------------


def add_table(slide: Slide, values: list[list[str]], first_row: bool = True) -> None:
    shape = slide.shapes.add_table(
        len(values), len(values[0]), Inches(1), Inches(2), Inches(6), Inches(2)
    )
    table = shape.table
    table.first_row = first_row
    for r, row in enumerate(values):
        for c, text in enumerate(row):
            table.cell(r, c).text = text


def test_table_rows_keep_header_relationships_and_numbering() -> None:
    deck = Presentation()
    slide = add_slide(deck, TITLE_ONLY, "Limits")
    add_table(slide, [["Notice", "Liability"], ["Within 2 business days", "$50"]])
    second = add_slide(deck, TITLE_ONLY, "More")
    add_table(second, [["a", "b"], ["c", ""]], first_row=False)
    doc = parse_pptx(to_bytes(deck))
    header, data, plain_first, plain_second = rows(doc)
    assert header.is_header_row
    assert [(c.header, c.text) for c in header.cells] == [(None, "Notice"), (None, "Liability")]
    assert data.text == "Within 2 business days | $50"
    assert [(c.header, c.text) for c in data.cells] == [
        ("Notice", "Within 2 business days"),
        ("Liability", "$50"),
    ]
    assert (data.locator.slide, data.locator.table_index, data.locator.row_index) == (1, 0, 1)
    assert data.locator.section_path == ("Limits",)
    assert not plain_first.is_header_row
    assert [c.header for c in plain_second.cells] == [None, None]
    assert plain_second.text == "c | "
    assert (plain_second.locator.slide, plain_second.locator.table_index) == (2, 1)
    assert all(cell.ref is None for row in rows(doc) for cell in row.cells)


def test_merged_table_cells_are_reported() -> None:
    deck = Presentation()
    slide = add_slide(deck, TITLE_ONLY, "Merged")
    add_table(slide, [["Wide", ""], ["x", "y"]])
    table = next(shape for shape in slide.shapes if shape.has_table).table  # type: ignore[attr-defined]
    table.cell(0, 0).merge(table.cell(0, 1))
    doc = parse_pptx(to_bytes(deck))
    header, data = rows(doc)
    assert [c.text for c in header.cells] == ["Wide"]
    assert [c.header for c in data.cells] == ["Wide", "Wide"]
    assert any("slide 1" in w and "merged" in w for w in doc.warnings)


# --- Partial extraction warnings ---------------------------------------------------------------


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_pictures_charts_and_hidden_slides_are_reported() -> None:
    deck = Presentation()
    slide = add_slide(deck, TITLE_ONLY, "Visuals")
    slide.shapes.add_picture(io.BytesIO(png_bytes()), Inches(1), Inches(2))
    chart_data = CategoryChartData()
    chart_data.categories = ["2024", "2025"]
    chart_data.add_series("Claims", (10, 12))
    slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(4), Inches(2), Inches(4), Inches(3), chart_data
    )
    hidden = add_slide(deck, TITLE_ONLY, "Backup slide")
    hidden.element.set("show", "0")
    doc = parse_pptx(to_bytes(deck))
    assert "Backup slide" in doc.canonical_text  # hidden content is included, not dropped
    joined = "\n".join(doc.warnings)
    assert "slide 1: picture not extracted" in joined
    assert "slide 1: chart not extracted" in joined
    assert "slide 2 is hidden" in joined


# --- Document properties -------------------------------------------------------------------


def test_core_properties_are_kept_as_written() -> None:
    deck = Presentation()
    add_slide(deck, TITLE_ONLY, "x")
    deck.core_properties.title = "Regulation E Fundamentals"
    doc = parse_pptx(to_bytes(deck))
    headers = {field.name: field.value for field in doc.headers}
    assert headers["dc:title"] == "Regulation E Fundamentals"
    assert "dcterms:created" in headers
    assert doc.title == "Regulation E Fundamentals"


def test_template_properties_without_title_give_no_title() -> None:
    doc = parse_pptx(training_deck())
    headers = {field.name: field.value for field in doc.headers}
    assert headers["cp:lastModifiedBy"] == "Steve Canny"  # python-pptx template leftover, kept raw
    assert "dc:title" not in headers  # empty element: not invented
    assert doc.title is None


# --- Failures --------------------------------------------------------------------------------


def test_not_a_zip_file_fails_explicitly() -> None:
    with pytest.raises(DocumentParseError) as error:
        parse_pptx(b"%PDF-1.7 not a deck")
    assert error.value.source_format is SourceFormat.PPTX
    assert "ZIP" in error.value.reason


def test_missing_presentation_part_fails_explicitly() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
    with pytest.raises(DocumentParseError, match="ppt/presentation.xml"):
        parse_pptx(buffer.getvalue())


def test_corrupt_presentation_fails_explicitly() -> None:
    data = training_deck()
    source = zipfile.ZipFile(io.BytesIO(data))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as target:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == "ppt/presentation.xml":
                content = content[: len(content) // 2]
            target.writestr(item, content)
    with pytest.raises(DocumentParseError) as error:
        parse_pptx(buffer.getvalue())
    assert "could not be opened" in error.value.reason


def test_deck_without_text_fails_explicitly() -> None:
    deck = Presentation()
    add_slide(deck, BLANK)
    with pytest.raises(DocumentParseError, match="no text"):
        parse_pptx(to_bytes(deck))


# --- Contract --------------------------------------------------------------------------------


def test_offsets_provenance_and_determinism() -> None:
    data = training_deck()
    doc = parse_pptx(data)
    assert doc.source_format is SourceFormat.PPTX
    assert (
        (doc.parser, doc.parser_version)
        == (PARSER_NAME, PARSER_VERSION)
        == (
            "pptx",
            "1+python-pptx-1.0.2",
        )
    )
    for block in doc.blocks:
        assert doc.canonical_text[block.char_start : block.char_end] == block.text
    assert doc.canonical_text.startswith(
        "TRN-07 | 2025 Annual Refresher: What Changed\nHarborline Bank · Operations Training\n"
    )
    assert parse_pptx(data) == doc
