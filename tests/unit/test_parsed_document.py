"""The shared parsed-document contract: offsets, ordering and kind-specific fields."""

import hashlib

import pytest
from pydantic import ValidationError

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import (
    BlockKind,
    EmailMessage,
    HeaderField,
    ParsedDocument,
    SourceLocator,
    TableCell,
    TextBlock,
)
from app.ingestion.parsers.base import PendingBlock, assemble

TEXT = "Purpose\nUse this page."
SHA = hashlib.sha256(b"synthetic").hexdigest()


def heading(start: int = 0, end: int = 7, index: int = 0, text: str = "Purpose") -> TextBlock:
    return TextBlock(
        kind=BlockKind.HEADING,
        text=text,
        char_start=start,
        char_end=end,
        heading_level=2,
        locator=SourceLocator(block_index=index, section_path=("Purpose",)),
    )


def paragraph(start: int = 8, end: int = 22, index: int = 1) -> TextBlock:
    return TextBlock(
        kind=BlockKind.PARAGRAPH,
        text=TEXT[start:end],
        char_start=start,
        char_end=end,
        locator=SourceLocator(block_index=index, section_path=("Purpose",)),
    )


def document(blocks: tuple[TextBlock, ...], **overrides: object) -> ParsedDocument:
    fields: dict[str, object] = {
        "source_format": SourceFormat.HTML,
        "input_sha256": SHA,
        "parser": "test",
        "parser_version": "1",
        "title": None,
        "canonical_text": TEXT,
        "blocks": blocks,
    }
    fields.update(overrides)
    return ParsedDocument.model_validate(fields)


def test_valid_document_round_trips() -> None:
    doc = document((heading(), paragraph()))
    assert [doc.canonical_text[b.char_start : b.char_end] for b in doc.blocks] == [
        "Purpose",
        "Use this page.",
    ]
    assert ParsedDocument.model_validate_json(doc.model_dump_json()) == doc


def test_block_text_must_equal_its_canonical_slice() -> None:
    wrong = TextBlock(
        kind=BlockKind.PARAGRAPH,
        text="Use this PAGE.",
        char_start=8,
        char_end=22,
        locator=SourceLocator(block_index=1),
    )
    with pytest.raises(ValidationError, match="canonical_text"):
        document((heading(), wrong))


def test_offsets_must_lie_within_canonical_text() -> None:
    beyond = TextBlock(
        kind=BlockKind.PARAGRAPH,
        text="x" * 20,
        char_start=8,
        char_end=28,
        locator=SourceLocator(block_index=1),
    )
    with pytest.raises(ValidationError, match="outside"):
        document((heading(), beyond))


def test_blocks_must_be_in_order_and_not_overlap() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        document((paragraph(index=0), heading(index=1)))


def test_block_index_must_match_position() -> None:
    with pytest.raises(ValidationError, match="block_index"):
        document((heading(index=0), paragraph(index=5)))


def test_document_needs_at_least_one_block() -> None:
    with pytest.raises(ValidationError):
        document(())


def test_input_hash_must_be_sha256_hex() -> None:
    with pytest.raises(ValidationError):
        document((heading(), paragraph()), input_sha256="not-a-hash")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"kind": BlockKind.HEADING}, "heading_level"),
        ({"kind": BlockKind.PARAGRAPH, "heading_level": 2}, "heading_level"),
        ({"kind": BlockKind.TABLE_ROW}, "cells"),
        ({"kind": BlockKind.LIST_ITEM}, "list_depth"),
        ({"kind": BlockKind.PARAGRAPH, "is_header_row": True}, "is_header_row"),
    ],
)
def test_kind_specific_fields_are_consistent(fields: dict[str, object], message: str) -> None:
    base: dict[str, object] = {
        "text": "x",
        "char_start": 0,
        "char_end": 1,
        "locator": SourceLocator(block_index=0),
    }
    with pytest.raises(ValidationError, match=message):
        TextBlock.model_validate({**base, **fields})


def test_table_row_keeps_header_to_cell_pairs() -> None:
    row = TextBlock(
        kind=BlockKind.TABLE_ROW,
        text="$500 | Team lead",
        char_start=0,
        char_end=16,
        cells=(
            TableCell(header="Amount", text="$500"),
            TableCell(header="Approver", text="Team lead"),
        ),
        locator=SourceLocator(block_index=0, table_index=0, row_index=1),
    )
    assert [(cell.header, cell.text) for cell in row.cells] == [
        ("Amount", "$500"),
        ("Approver", "Team lead"),
    ]


def test_reserved_locator_fields_default_to_none() -> None:
    locator = SourceLocator(block_index=0)
    assert (locator.page, locator.page_end, locator.sheet) == (None,) * 3
    assert (locator.cell_range, locator.slide) == (None,) * 2
    assert locator.section_path == ()
    assert (locator.table_index, locator.row_index, locator.message_index) == (None,) * 3


def test_spreadsheet_locators_and_cell_refs() -> None:
    row = TextBlock(
        kind=BlockKind.TABLE_ROW,
        text="Effective | 2021-09-01",
        char_start=0,
        char_end=22,
        cells=(
            TableCell(header=None, text="Effective", ref="A4"),
            TableCell(header=None, text="2021-09-01", ref="B4"),
        ),
        locator=SourceLocator(
            block_index=0, sheet="About", cell_range="A4:B4", table_index=1, row_index=3
        ),
    )
    assert [cell.ref for cell in row.cells] == ["A4", "B4"]
    assert (row.locator.sheet, row.locator.cell_range) == ("About", "A4:B4")
    assert TableCell(header="H", text="x").ref is None  # HTML cells have no coordinate
    assert SourceLocator(block_index=0, sheet="S", cell_range="XFD1048576").cell_range


@pytest.mark.parametrize("ref", ["b4", "A0", "4B", "A4:B4", "ABCD1", ""])
def test_cell_ref_must_be_a_single_coordinate(ref: str) -> None:
    with pytest.raises(ValidationError):
        TableCell(header=None, text="x", ref=ref)


@pytest.mark.parametrize("cell_range", ["A4:", "a4:b4", "A4-B4", "A0:B1", ""])
def test_cell_range_must_be_a_coordinate_or_range(cell_range: str) -> None:
    with pytest.raises(ValidationError):
        SourceLocator(block_index=0, sheet="S", cell_range=cell_range)


def test_cell_range_requires_a_sheet() -> None:
    with pytest.raises(ValidationError, match="sheet"):
        SourceLocator(block_index=0, cell_range="A1:B1")


def test_speaker_notes_block_with_slide_locator() -> None:
    notes = TextBlock(
        kind=BlockKind.SPEAKER_NOTES,
        text="Open by framing the course.",
        char_start=0,
        char_end=27,
        locator=SourceLocator(block_index=0, section_path=("Objectives",), slide=2),
    )
    assert notes.kind == "speaker_notes"
    assert notes.locator.slide == 2
    with pytest.raises(ValidationError):
        SourceLocator(block_index=0, slide=0)  # slides are numbered from 1


def test_pdf_page_range_locator() -> None:
    spanning = SourceLocator(block_index=0, page=3, page_end=4)  # a paragraph crossing a page break
    assert (spanning.page, spanning.page_end) == (3, 4)
    assert SourceLocator(block_index=0, page=3).page_end is None  # a block on one page


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"page_end": 2}, "page_end requires page"),
        ({"page": 2, "page_end": 2}, "page_end must be after page"),
        ({"page": 3, "page_end": 2}, "page_end must be after page"),
        ({"page": 0}, "greater than or equal to 1"),
    ],
)
def test_page_range_is_validated(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        SourceLocator.model_validate({"block_index": 0, **fields})


def test_header_field_provenance() -> None:
    plain = HeaderField(name="dc:title", value="Policy")
    assert (plain.pages, plain.part) == ((), None)
    footer = HeaderField(name="page_footer", value="POL-001 v3 · Uncontrolled", pages=(1, 2, 5))
    assert footer.pages == (1, 2, 5)  # the PDF pages on which this exact text is printed
    header = HeaderField(name="page_header", value="Harborline Bank", part="word/header1.xml")
    assert header.part == "word/header1.xml"  # the DOCX package part that holds it


@pytest.mark.parametrize("pages", [(2, 1), (1, 1), (0,)])
def test_header_field_pages_are_increasing_page_numbers(pages: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError):
        HeaderField(name="page_header", value="x", pages=pages)


def test_models_are_frozen() -> None:
    doc = document((heading(), paragraph()))
    with pytest.raises(ValidationError):
        doc.canonical_text = "changed"  # type: ignore[misc]


# --- Email messages ------------------------------------------------------------------------------

EMAIL_TEXT = "From: A\n\nHello.\n---\nFrom: B\n\nHi."


def email_doc(messages: tuple[EmailMessage, ...], blocks: tuple[TextBlock, ...]) -> ParsedDocument:
    return document(
        blocks,
        source_format=SourceFormat.EML,
        canonical_text=EMAIL_TEXT,
        messages=messages,
        headers=(HeaderField(name="Subject", value="s"),),
    )


def message(index: int, start: int, end: int) -> EmailMessage:
    return EmailMessage(
        index=index,
        headers=(HeaderField(name="From", value="A" if index == 0 else "B"),),
        char_start=start,
        char_end=end,
        header_start=start,
        header_end=start + 7,
        body_start=start + 9,
        body_end=end,
    )


def body_block(index: int, start: int, end: int, message_index: int) -> TextBlock:
    return TextBlock(
        kind=BlockKind.PARAGRAPH,
        text=EMAIL_TEXT[start:end],
        char_start=start,
        char_end=end,
        locator=SourceLocator(block_index=index, message_index=message_index),
    )


def test_email_messages_and_blocks_validate() -> None:
    doc = email_doc(
        (message(0, 0, 15), message(1, 20, 32)),
        (body_block(0, 9, 15, 0), body_block(1, 29, 32, 1)),
    )
    assert [m.headers[0].value for m in doc.messages] == ["A", "B"]


def test_block_must_lie_inside_its_message() -> None:
    with pytest.raises(ValidationError, match="message"):
        email_doc((message(0, 0, 15), message(1, 20, 32)), (body_block(0, 29, 32, 0),))


def test_message_index_must_match_position() -> None:
    with pytest.raises(ValidationError, match="index"):
        email_doc((message(1, 0, 15),), (body_block(0, 9, 15, 0),))


def test_block_message_index_requires_messages() -> None:
    with pytest.raises(ValidationError, match="message"):
        document((body_block(0, 9, 15, 0),), canonical_text=EMAIL_TEXT)


# --- Assembly of parser output --------------------------------------------------------------------


def test_assemble_carries_page_ranges_into_locators() -> None:
    text, blocks = assemble(
        [
            PendingBlock(BlockKind.HEADING, "Scope", heading_level=1, page=1),
            PendingBlock(
                BlockKind.PARAGRAPH, "Across a break.", section_path=("Scope",), page=1, page_end=2
            ),
        ]
    )
    assert text == "Scope\nAcross a break."
    assert [(b.locator.page, b.locator.page_end) for b in blocks] == [(1, None), (1, 2)]
    assert [(b.char_start, b.char_end) for b in blocks] == [(0, 5), (6, 21)]
