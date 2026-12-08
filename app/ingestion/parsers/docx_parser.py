"""DOCX parser (python-docx): body paragraphs and tables in document order.

Paragraphs styled "Heading 1"–"Heading 6" (directly or through the style they are based on) are
headings and set the section path. Numbered and bulleted paragraphs are list items; their number is
counted the way Word displays it: one counter per abstract numbering definition and level, deeper
levels reset when a shallower item appears, and a ``startOverride`` restarts the count. List labels
are not part of item text. Empty paragraphs are skipped and surrounding whitespace is trimmed; tabs
and line breaks inside a paragraph are kept as ``\\t`` and ``\\n``.

A table's first row is a header row when all its non-empty cells are explicitly bold, or when it is
marked to repeat as a header row; data cells then carry their column's header text. Word computes
pages only when it renders a document, so DOCX blocks have no page numbers: the section path is the
locator. Running headers and footers stay out of the body and are kept as ``page_header``,
``first_page_header``, ``even_page_header`` (and ``..._footer``) fields with their package part.
Core properties are kept as written and never used as dates. Content that is not extracted (tracked
changes, content controls, text boxes, notes, comments, images, merged cells) is reported in
``warnings``.
"""

import io
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Final

from docx import Document
from docx.document import Document as DocumentType
from docx.oxml.ns import qn
from docx.oxml.xmlchemy import BaseOxmlElement
from docx.styles.style import CharacterStyle
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, HeaderField, ParsedDocument, TableCell
from app.ingestion.parsers.base import (
    CELL_SEPARATOR,
    DocumentParseError,
    PendingBlock,
    assemble,
    sha256_hex,
)
from app.ingestion.parsers.ooxml import check_package, core_properties, load_error, title_from

PARSER_NAME: Final = "docx"
PARSER_VERSION: Final = f"1+python-docx-{version('python-docx')}"
SOURCE_FORMAT: Final = SourceFormat.DOCX
HEADING_STYLE: Final = re.compile(r"Heading ([1-6])")
UNNUMBERED_FORMATS: Final = frozenset({"bullet", "none"})
MAX_STYLE_DEPTH: Final = 20
FURNITURE: Final = (
    ("page_header", "header"),
    ("first_page_header", "first_page_header"),
    ("even_page_header", "even_page_header"),
    ("page_footer", "footer"),
    ("first_page_footer", "first_page_footer"),
    ("even_page_footer", "even_page_footer"),
)
UNEXTRACTED: Final = (  # (elements counted in the body, warning template)
    (("w:sdt",), "{} content controls present; their text is not extracted"),
    (("w:txbxContent",), "{} text boxes present; their text is not extracted"),
    (
        ("w:footnoteReference", "w:endnoteReference"),
        "{} footnote or endnote references present; the notes are not extracted",
    ),
    (("w:commentReference",), "{} comments present; they are not extracted"),
    (("w:drawing", "w:object"), "{} images or embedded objects present; they are not extracted"),
)


def _val(element: BaseOxmlElement | None, child: str) -> str | None:
    found = element.find(qn(child)) if element is not None else None
    return found.get(qn("w:val")) if found is not None else None


def _styles(style: CharacterStyle | None) -> Iterator[CharacterStyle]:
    """The style and the styles it is based on, nearest first."""
    for _ in range(MAX_STYLE_DEPTH):
        if style is None:
            return
        yield style
        style = style.base_style


def _heading_level(paragraph: Paragraph) -> int | None:
    for style in _styles(paragraph.style):
        match = HEADING_STYLE.fullmatch(style.name or "")
        if match:
            return int(match.group(1))
    return None


@dataclass
class _Numbering:
    """Word list numbering: which paragraphs are list items and the number Word shows for them."""

    formats: dict[tuple[str, int], tuple[str, int]] = field(default_factory=dict)  # (abstract, lvl)
    instances: dict[str, str] = field(default_factory=dict)  # numId -> abstractNumId
    overrides: dict[tuple[str, int], int] = field(default_factory=dict)  # (numId, lvl) -> start
    counters: dict[str, dict[int, int]] = field(default_factory=dict)  # abstractNumId -> lvl -> n
    restarted: set[tuple[str, int]] = field(default_factory=set)

    @classmethod
    def of(cls, document: DocumentType) -> "_Numbering":
        numbering = cls()
        try:
            root = document.part.numbering_part.element
        except NotImplementedError:  # python-docx raises this when the part is absent
            return numbering
        for abstract in root.findall(qn("w:abstractNum")):
            abstract_id = abstract.get(qn("w:abstractNumId")) or ""
            for level in abstract.findall(qn("w:lvl")):
                start = _val(level, "w:start")
                numbering.formats[(abstract_id, int(level.get(qn("w:ilvl")) or 0))] = (
                    _val(level, "w:numFmt") or "decimal",
                    int(start) if start else 1,
                )
        for num in root.findall(qn("w:num")):
            num_id = num.get(qn("w:numId")) or ""
            numbering.instances[num_id] = _val(num, "w:abstractNumId") or ""
            for override in num.findall(qn("w:lvlOverride")):
                start = _val(override, "w:startOverride")
                if start is not None:
                    level = int(override.get(qn("w:ilvl")) or 0)
                    numbering.overrides[(num_id, level)] = int(start)
        return numbering

    def _properties(self, paragraph: Paragraph) -> tuple[str, int] | None:
        num_id: str | None = None
        level: str | None = None
        sources = [paragraph._p.pPr, *(s.element.pPr for s in _styles(paragraph.style))]
        for properties in sources:
            numbering = properties.find(qn("w:numPr")) if properties is not None else None
            num_id = num_id or _val(numbering, "w:numId")
            level = level or _val(numbering, "w:ilvl")
        if num_id is None or num_id == "0" or num_id not in self.instances:
            return None
        return num_id, int(level or 0)

    def item(self, paragraph: Paragraph) -> tuple[int, int | None] | None:
        """(list depth, ordinal or None for bullets) if the paragraph is a list item."""
        found = self._properties(paragraph)
        if found is None:
            return None
        num_id, level = found
        abstract_id = self.instances[num_id]
        number_format, start = self.formats.get((abstract_id, level), ("decimal", 1))
        counters = self.counters.setdefault(abstract_id, {})
        if (num_id, level) in self.overrides and (num_id, level) not in self.restarted:
            self.restarted.add((num_id, level))
            counters[level] = self.overrides[(num_id, level)]
        else:
            counters[level] = counters[level] + 1 if level in counters else start
        for deeper in [lvl for lvl in counters if lvl > level]:
            del counters[deeper]
        ordinal = counters[level]
        unnumbered = number_format in UNNUMBERED_FORMATS or ordinal < 1
        return level + 1, None if unnumbered else ordinal


def _cell_text(cell: _Cell) -> str:
    return "\n".join(text for text in (p.text.strip() for p in cell.paragraphs) if text)


def _is_bold(cell: _Cell) -> bool:
    runs = [run for p in cell.paragraphs for run in p.runs if run.text.strip()]
    return bool(runs) and all(run.bold is True for run in runs)


class _BodyReader:
    def __init__(self, document: DocumentType) -> None:
        self.pending: list[PendingBlock] = []
        self.warnings: list[str] = []
        self._numbering = _Numbering.of(document)
        self._headings: list[tuple[int, str]] = []
        self._tables = 0

    @property
    def _path(self) -> tuple[str, ...]:
        return tuple(text for _, text in self._headings)

    def paragraph(self, paragraph: Paragraph) -> None:
        text = paragraph.text.strip()
        item = self._numbering.item(paragraph)  # counted even when empty, as Word does
        if not text:
            return
        level = _heading_level(paragraph)
        if level is not None:
            while self._headings and self._headings[-1][0] >= level:
                self._headings.pop()
            self._headings.append((level, text))
            self.pending.append(
                PendingBlock(BlockKind.HEADING, text, section_path=self._path, heading_level=level)
            )
        elif item is not None:
            depth, ordinal = item
            self.pending.append(
                PendingBlock(
                    BlockKind.LIST_ITEM,
                    text,
                    section_path=self._path,
                    list_depth=depth,
                    list_ordinal=ordinal,
                )
            )
        else:
            self.pending.append(PendingBlock(BlockKind.PARAGRAPH, text, section_path=self._path))

    def table(self, table: Table) -> None:
        index = self._tables
        self._tables += 1
        if table._tbl.find(f".//{qn('w:tbl')}") is not None:
            self.warnings.append(
                f"table {index} contains nested tables; their text is not extracted"
            )
        merged = False
        headers: dict[int, str | None] = {}
        has_header = False
        for row_index, row in enumerate(table.rows):
            cells: list[tuple[int, str, _Cell]] = []
            column = 0
            for tc in row._tr.tc_lst:
                cell = _Cell(tc, table)
                span = tc.grid_span
                continued = tc.vMerge == "continue"
                merged = merged or span > 1 or tc.vMerge is not None
                cells.append((column, "" if continued else _cell_text(cell), cell))
                column += span
            texts = [text for _, text, _ in cells]
            if row_index == 0 and any(texts):
                repeat = (
                    row._tr.trPr is not None and row._tr.trPr.find(qn("w:tblHeader")) is not None
                )
                has_header = repeat or all(_is_bold(cell) for _, text, cell in cells if text)
                if has_header:
                    headers = {col: text or None for col, text, _ in cells}
            if not any(texts):
                continue
            is_header = has_header and row_index == 0
            self.pending.append(
                PendingBlock(
                    BlockKind.TABLE_ROW,
                    CELL_SEPARATOR.join(texts),
                    section_path=self._path,
                    cells=tuple(
                        TableCell(
                            header=None if is_header or not has_header else headers.get(col),
                            text=text,
                        )
                        for col, text, _ in cells
                    ),
                    is_header_row=is_header,
                    table_index=index,
                    row_index=row_index,
                )
            )
        if merged:
            self.warnings.append(f"table {index} has merged cells; each merged value is kept once")


def _content_warnings(document: DocumentType) -> list[str]:
    body = document.element.body
    warnings: list[str] = []
    insertions = len(body.findall(f".//{qn('w:ins')}"))
    deletions = len(body.findall(f".//{qn('w:del')}"))
    if insertions or deletions:
        warnings.append(
            f"tracked changes present ({insertions} insertions, {deletions} deletions); "
            "inserted and deleted text are not extracted"
        )
    for tags, template in UNEXTRACTED:
        count = sum(len(body.findall(f".//{qn(tag)}")) for tag in tags)
        if count:
            warnings.append(template.format(count))
    return warnings


def _furniture(document: DocumentType) -> list[HeaderField]:
    fields: list[HeaderField] = []
    seen: set[str] = set()
    for section in document.sections:
        for name, attribute in FURNITURE:
            part_owner = getattr(section, attribute)
            if part_owner.is_linked_to_previous:  # no definition of its own in this section
                continue
            part = str(part_owner.part.partname).lstrip("/")
            if part in seen:
                continue
            seen.add(part)
            text = "\n".join(t for t in (p.text.strip() for p in part_owner.paragraphs) if t)
            if text:
                fields.append(HeaderField(name=name, value=text, part=part))
    return fields


def parse_docx(data: bytes) -> ParsedDocument:
    """Parse the bytes of one Word document. Raises ``DocumentParseError`` with a reason."""
    check_package(SOURCE_FORMAT, data)
    try:
        document = Document(io.BytesIO(data))
        reader = _BodyReader(document)
        for content in document.iter_inner_content():
            if isinstance(content, Paragraph):
                reader.paragraph(content)
            else:
                reader.table(content)
        furniture = _furniture(document)
        content_warnings = _content_warnings(document)
    except Exception as error:  # the library raises many undocumented exception types
        raise load_error(SOURCE_FORMAT, error) from error
    if not reader.pending:
        raise DocumentParseError(SOURCE_FORMAT, "no text content in the document body")
    properties, property_warnings = core_properties(data)
    canonical_text, blocks = assemble(reader.pending)
    return ParsedDocument(
        source_format=SOURCE_FORMAT,
        input_sha256=sha256_hex(data),
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=title_from(properties),
        canonical_text=canonical_text,
        blocks=blocks,
        headers=(*properties, *furniture),
        warnings=tuple(dict.fromkeys([*content_warnings, *reader.warnings, *property_warnings])),
    )
