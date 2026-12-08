"""One entry point for every format; formats without a parser fail explicitly."""

import io

from docx import Document
from openpyxl import Workbook
from pptx import Presentation

from app.ingestion.inventory import SourceFormat
from app.ingestion.parsers import PARSERS, parse_document
from app.ingestion.parsers.base import DocumentParseError, ParserNotAvailableError
from tests.unit.pdf_builder import Elem, Ref, Run, build_pdf

HTML = b"<html><head><title>t</title></head><body><h1>Heading</h1><p>Body.</p></body></html>"
EML = b"From: a@example.test\nDate: Mon, 07 Jan 2030 22:18:00 -0000\nSubject: s\n\nHello.\n"


def xlsx_bytes() -> bytes:
    workbook = Workbook()
    workbook.active["A1"] = "Cell"  # type: ignore[index]
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def pptx_bytes() -> bytes:
    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[5]).shapes.title.text = "Slide"  # type: ignore[union-attr]
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


def docx_bytes() -> bytes:
    document = Document()
    document.add_paragraph("Paragraph")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_formats_are_routed_to_their_parsers() -> None:
    assert parse_document(SourceFormat.HTML, HTML).parser == "html"
    assert parse_document(SourceFormat.EML, EML).parser == "eml"
    assert parse_document(SourceFormat.XLSX, xlsx_bytes()).parser == "xlsx"
    assert parse_document(SourceFormat.PPTX, pptx_bytes()).parser == "pptx"
    pdf = build_pdf([[Run("Text.", mcid=0)]], [Elem("P", [Ref(0, 0)])])
    assert parse_document(SourceFormat.PDF, pdf).parser == "pdf"
    assert parse_document(SourceFormat.DOCX, docx_bytes()).parser == "docx"
    assert set(PARSERS) == set(SourceFormat)  # every supplied format now has a parser


def test_missing_parser_error_is_a_parse_error() -> None:
    error = ParserNotAvailableError(SourceFormat.PDF)
    assert (error.source_format, error.reason) == (
        SourceFormat.PDF,
        "no parser for this format yet",
    )
    assert isinstance(error, DocumentParseError)  # one exception type for callers to report


def test_parse_error_message_names_format_and_reason() -> None:
    error = DocumentParseError(SourceFormat.HTML, "no <body> element")
    assert str(error) == "html: no <body> element"
