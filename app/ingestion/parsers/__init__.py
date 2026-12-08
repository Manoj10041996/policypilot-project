"""Format parsers. ``parse_document`` is the single entry point; it returns a ``ParsedDocument``
or raises ``DocumentParseError`` (including ``ParserNotAvailableError`` for formats without a
parser yet), so callers can record every failure explicitly."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import ParsedDocument
from app.ingestion.parsers.base import ParserNotAvailableError
from app.ingestion.parsers.docx_parser import parse_docx
from app.ingestion.parsers.email_parser import parse_email
from app.ingestion.parsers.html_parser import parse_html
from app.ingestion.parsers.pdf_parser import parse_pdf
from app.ingestion.parsers.pptx_parser import parse_pptx
from app.ingestion.parsers.xlsx_parser import parse_xlsx

PARSERS: Final[Mapping[SourceFormat, Callable[[bytes], ParsedDocument]]] = MappingProxyType(
    {
        SourceFormat.HTML: parse_html,
        SourceFormat.EML: parse_email,
        SourceFormat.XLSX: parse_xlsx,
        SourceFormat.PPTX: parse_pptx,
        SourceFormat.PDF: parse_pdf,
        SourceFormat.DOCX: parse_docx,
    }
)


def parse_document(source_format: SourceFormat, data: bytes) -> ParsedDocument:
    parser = PARSERS.get(source_format)
    if parser is None:
        raise ParserNotAvailableError(source_format)
    return parser(data)
