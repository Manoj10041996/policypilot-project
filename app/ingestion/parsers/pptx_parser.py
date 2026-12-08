"""PPTX parser (python-pptx): slides in presentation order, then each slide's speaker notes.

Every block carries its slide number (1 = first slide in presentation order). A title placeholder
becomes a heading and is the section path for everything on that slide and in its notes. Other text
is read shape by shape in file order (groups included): each non-empty paragraph is one paragraph
block, with line breaks as newlines and surrounding whitespace trimmed. Table rows become table-row
blocks; when the table marks its first row as a header, data cells carry their column's header text.
Speaker-notes paragraphs follow the slide's content as ``speaker_notes`` blocks.

Pictures, charts, SmartArt and embedded objects are not extracted, and hidden slides are included;
each case is reported in ``warnings``. Slide-number placeholders are skipped.
"""

import io
from collections.abc import Iterable, Iterator
from importlib.metadata import version
from typing import Final

from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.shapes.autoshape import Shape
from pptx.shapes.base import BaseShape
from pptx.shapes.graphfrm import GraphicFrame
from pptx.shapes.group import GroupShape
from pptx.shapes.picture import Picture
from pptx.slide import Slide
from pptx.table import Table
from pptx.text.text import TextFrame

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TableCell
from app.ingestion.parsers.base import (
    CELL_SEPARATOR,
    DocumentParseError,
    PendingBlock,
    assemble,
    sha256_hex,
)
from app.ingestion.parsers.ooxml import check_package, core_properties, load_error, title_from

PARSER_NAME: Final = "pptx"
PARSER_VERSION: Final = f"1+python-pptx-{version('python-pptx')}"
SOURCE_FORMAT: Final = SourceFormat.PPTX
TITLE_PLACEHOLDERS: Final = frozenset({PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE})
SKIPPED_PLACEHOLDERS: Final = frozenset({PP_PLACEHOLDER.SLIDE_NUMBER})
LINE_BREAK: Final = "\v"  # python-pptx reports <a:br/> inside a paragraph as a vertical tab


def _clean(text: str) -> str:
    return text.replace(LINE_BREAK, "\n").strip()


def _paragraphs(frame: TextFrame) -> list[str]:
    return [text for text in (_clean(p.text) for p in frame.paragraphs) if text]


def _placeholder_type(shape: BaseShape) -> PP_PLACEHOLDER | None:
    return shape.placeholder_format.type if shape.is_placeholder else None


def _shapes(shapes: Iterable[BaseShape]) -> Iterator[BaseShape]:
    """Shapes in file order, with the members of groups in place of the group."""
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _shapes(shape.shapes)
        else:
            yield shape


class _DeckReader:
    def __init__(self) -> None:
        self.pending: list[PendingBlock] = []
        self.warnings: list[str] = []
        self._tables = 0

    def _add(self, kind: BlockKind, text: str, path: tuple[str, ...], slide: int) -> None:
        self.pending.append(
            PendingBlock(
                kind=kind,
                text=text,
                section_path=path,
                heading_level=1 if kind is BlockKind.HEADING else None,
                slide=slide,
            )
        )

    def slide(self, slide: Slide, number: int) -> None:
        if slide.element.get("show") == "0":
            self.warnings.append(f"slide {number} is hidden; its content is included")
        shapes = list(_shapes(slide.shapes))
        titles = [
            "\n".join(_paragraphs(shape.text_frame))
            for shape in shapes
            if isinstance(shape, Shape) and _placeholder_type(shape) in TITLE_PLACEHOLDERS
        ]
        path = next(((title,) for title in titles if title), ())
        for shape in shapes:
            kind = _placeholder_type(shape)
            if kind in SKIPPED_PLACEHOLDERS:
                continue
            if isinstance(shape, Picture):
                self.warnings.append(f"slide {number}: picture not extracted")
            elif isinstance(shape, GraphicFrame):
                if shape.has_table:
                    self._table(shape.table, path, number)
                elif shape.has_chart:
                    self.warnings.append(f"slide {number}: chart not extracted")
                else:
                    self.warnings.append(
                        f"slide {number}: graphic object (SmartArt or embedded object) "
                        "not extracted"
                    )
            elif isinstance(shape, Shape):  # text boxes, auto shapes and text placeholders
                paragraphs = _paragraphs(shape.text_frame)
                if kind in TITLE_PLACEHOLDERS:
                    if paragraphs:
                        self._add(BlockKind.HEADING, "\n".join(paragraphs), path, number)
                else:
                    for text in paragraphs:
                        self._add(BlockKind.PARAGRAPH, text, path, number)
        if slide.has_notes_slide:
            frame = slide.notes_slide.notes_text_frame
            for text in _paragraphs(frame) if frame is not None else []:
                self._add(BlockKind.SPEAKER_NOTES, text, path, number)

    def _table(self, table: Table, path: tuple[str, ...], number: int) -> None:
        table_index = self._tables
        self._tables += 1
        has_header = table.first_row
        headers: dict[int, str | None] = {}
        merged = False
        for row_index, row in enumerate(table.rows):
            is_header = has_header and row_index == 0
            cells: list[TableCell] = []
            for column, cell in enumerate(row.cells):
                if cell.is_merge_origin or cell.is_spanned:
                    merged = True
                if cell.is_spanned:  # covered by a merged cell to its left or above
                    if is_header:
                        headers[column] = headers.get(column - 1)
                    continue
                text = _clean(cell.text)
                if is_header:
                    headers[column] = text or None
                header = None if is_header or not has_header else headers.get(column)
                cells.append(TableCell(header=header, text=text))
            if not any(cell.text for cell in cells):
                continue
            self.pending.append(
                PendingBlock(
                    kind=BlockKind.TABLE_ROW,
                    text=CELL_SEPARATOR.join(cell.text for cell in cells),
                    section_path=path,
                    cells=tuple(cells),
                    is_header_row=is_header,
                    table_index=table_index,
                    row_index=row_index,
                    slide=number,
                )
            )
        if merged:
            self.warnings.append(
                f"slide {number}: table {table_index} has merged cells; each value is kept once"
            )


def parse_pptx(data: bytes) -> ParsedDocument:
    """Parse the bytes of one presentation. Raises ``DocumentParseError`` with a reason."""
    check_package(SOURCE_FORMAT, data)
    reader = _DeckReader()
    try:
        deck = Presentation(io.BytesIO(data))
        for number, slide in enumerate(deck.slides, start=1):
            reader.slide(slide, number)
    except Exception as error:  # the library raises many undocumented exception types
        raise load_error(SOURCE_FORMAT, error) from error
    if not reader.pending:
        raise DocumentParseError(SOURCE_FORMAT, "no text content on any slide")
    headers, property_warnings = core_properties(data)
    canonical_text, blocks = assemble(reader.pending)
    return ParsedDocument(
        source_format=SOURCE_FORMAT,
        input_sha256=sha256_hex(data),
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=title_from(headers),
        canonical_text=canonical_text,
        blocks=blocks,
        headers=headers,
        warnings=tuple(dict.fromkeys([*reader.warnings, *property_warnings])),
    )
