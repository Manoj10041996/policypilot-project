"""Turn recognised words into page furniture, headings, paragraphs, list items and table rows.

Pure geometry over an ``OcrTranscript`` (no image access), in preprocessed (deskewed) pixels:

- Words in the top or bottom ``FURNITURE_BAND`` of a page are running headers and footers.
- Words whose centre lies inside a ruled table go to the cell between its rules; cell lines are
  joined in reading order. A first row set in bold (``dark_fraction`` clearly above the other rows)
  is the header row and names the cells below it. A table that opens a page directly after a table
  that closed the previous page, with the same columns, continues that table.
- Words much smaller than the page's text (``SPECK``) are dust or rule remnants, not text.
- Other words form visual lines (Tesseract lines that overlap vertically are one line). A line
  whose ink is grey (``ink`` at or above ``HEADING_INK``) is a heading, unless it sits close below
  a paragraph or list item at its indent (a short wrapped tail can measure grey); its level comes
  from its height relative to body text. A line that starts with a bullet or "N." followed by a
  wide gap, or that has a list mark (a bullet blob found left of it at recognition, for bullets
  Tesseract did not read), is a list item; the label is not part of the item text and a number
  becomes ``list_ordinal``. Following lines that start at the item's text indent continue it;
  otherwise close lines continue a paragraph and a wide vertical gap starts a new one.
- Lines are joined with a space, except after a line-end hyphen, which joins directly (the corpus
  documents do not hyphenate words; a line-end hyphen belongs to a compound such as
  "foreign-initiated").

The thresholds were set on the development pages only.
"""

import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Final

from app.ingestion.models import BlockKind, TableCell
from app.ingestion.ocr.models import Box, OcrPage, OcrTranscript, OcrWord, RuledTable
from app.ingestion.parsers.base import CELL_SEPARATOR

FURNITURE_BAND: Final = 0.07  # top and bottom share of the page height
HEADING_INK: Final = 90.0  # median word ink of a line at or above this (grey) is a heading
LINE_OVERLAP: Final = 0.5  # share of the smaller height two lines overlap to be one line
PARAGRAPH_GAP: Final = 0.6  # vertical gap, in body line heights, that starts a new block
HEADING_HEIGHT_MATCH: Final = 0.15  # wrapped heading lines differ in height by at most this
INDENT_TOLERANCE: Final = 0.8  # in body line heights
LABEL_GAP: Final = 0.6  # gap after a list label, in line heights (word gaps are <= 0.35)
SPECK: Final = 0.2  # words whose longest side is below this share of the median word height
HEADING_LEVEL_RATIOS: Final = ((1.6, 1), (1.2, 2))  # height / body height -> level; else 3
HEADER_BOLD_RATIO: Final = 1.25  # first-row dark_fraction / other rows' for a header row
COLUMN_MATCH: Final = 0.02  # of page width: column rules of a continued table
BULLET_LABEL: Final = re.compile(r"[^\w\s]{1,2}")  # a bullet read as any 1-2 symbols
NUMBER_LABEL: Final = re.compile(r"\(?([0-9]{1,3})[.)]")


@dataclass(frozen=True, slots=True)
class Furniture:
    name: str  # page_header or page_footer
    text: str
    page: int


@dataclass(frozen=True, slots=True)
class LayoutBlock:
    kind: BlockKind
    text: str
    page: int
    words: tuple[OcrWord, ...]
    section_path: tuple[str, ...] = ()
    heading_level: int | None = None
    list_ordinal: int | None = None
    cells: tuple[TableCell, ...] = ()
    is_header_row: bool = False
    table_index: int | None = None
    row_index: int | None = None


@dataclass(frozen=True, slots=True)
class DocumentLayout:
    blocks: tuple[LayoutBlock, ...]
    furniture: tuple[Furniture, ...]


@dataclass(slots=True)
class _Line:
    words: list[OcrWord]

    @property
    def top(self) -> float:
        return min(w.box.y0 for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w.box.y1 for w in self.words)

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def left(self) -> float:
        return self.words[0].box.x0

    @property
    def ink(self) -> float:
        return statistics.median(w.ink for w in self.words)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def join_lines(texts: Iterable[str]) -> str:
    """Join line texts with spaces; a line-end hyphen after a letter or digit joins directly."""
    result = ""
    for text in texts:
        if not result:
            result = text
        elif result.endswith("-") and len(result) > 1 and result[-2].isalnum():
            result += text
        else:
            result += " " + text
    return result


def _visual_lines(words: Sequence[OcrWord]) -> list[_Line]:
    """Group words into lines: Tesseract lines first, then lines that overlap vertically."""
    grouped: dict[tuple[int, int, int], list[OcrWord]] = {}
    for found in words:
        grouped.setdefault((found.block, found.paragraph, found.line), []).append(found)
    lines = sorted((_Line(list(group)) for group in grouped.values()), key=lambda ln: ln.top)
    merged: list[_Line] = []
    for line in lines:
        if merged:
            last = merged[-1]
            overlap = min(last.bottom, line.bottom) - max(last.top, line.top)
            if overlap >= LINE_OVERLAP * min(last.height, line.height):
                last.words.extend(line.words)
                continue
        merged.append(line)
    for line in merged:
        line.words.sort(key=lambda w: w.box.x0)
    return merged


def _cell_lines(words: Sequence[OcrWord]) -> list[_Line]:
    lines: list[_Line] = []
    for found in sorted(words, key=lambda w: w.box.centre[1]):
        if lines:
            last = lines[-1]
            overlap = min(last.bottom, found.box.y1) - max(last.top, found.box.y0)
            if overlap >= LINE_OVERLAP * min(last.height, found.box.height):
                last.words.append(found)
                continue
        lines.append(_Line([found]))
    for line in lines:
        line.words.sort(key=lambda w: w.box.x0)
    return lines


def _inside(table: RuledTable, found: OcrWord) -> bool:
    x, y = found.box.centre
    return (
        table.row_lines[0] <= y <= table.row_lines[-1]
        and table.column_lines[0] <= x <= table.column_lines[-1]
    )


def _slot(lines: Sequence[float], value: float) -> int:
    return max(i for i, position in enumerate(lines[:-1]) if value >= position)


@dataclass(slots=True)
class _Grid:
    table: RuledTable
    page: int
    cells: dict[tuple[int, int], list[OcrWord]] = field(default_factory=dict)

    @property
    def top(self) -> float:
        return self.table.row_lines[0]

    def add(self, found: OcrWord) -> None:
        x, y = found.box.centre
        key = (_slot(self.table.row_lines, y), _slot(self.table.column_lines, x))
        self.cells.setdefault(key, []).append(found)

    def rows(self) -> list[tuple[list[str], list[OcrWord]]]:
        out = []
        for row in range(len(self.table.row_lines) - 1):
            texts: list[str] = []
            words: list[OcrWord] = []
            for column in range(len(self.table.column_lines) - 1):
                cell_words = self.cells.get((row, column), [])
                lines = _cell_lines(cell_words)
                texts.append(join_lines(line.text for line in lines))
                words.extend(w for line in lines for w in line.words)
            out.append((texts, words))
        return out


@dataclass(slots=True)
class _OpenTable:
    """The last table emitted, in case the next page continues it."""

    index: int
    columns: tuple[float, ...]
    width: float
    next_row: int
    headers: list[str] | None


class _Builder:
    def __init__(self, body_height: float) -> None:
        self.body_height = body_height
        self.blocks: list[LayoutBlock] = []
        self.headings: list[tuple[int, str]] = []
        self.tables = 0
        self.open_table: _OpenTable | None = None
        # the block being built from lines
        self.kind: BlockKind | None = None
        self.lines: list[_Line] = []
        self.texts: list[str] = []
        self.ordinal: int | None = None
        self.labelled = False  # the item's first word is its label
        self.indent = 0.0
        self.page = 0

    # -- text blocks --

    def flush(self) -> None:
        if self.kind is None or not self.texts:
            self.kind, self.lines, self.texts = None, [], []
            return
        text = join_lines(self.texts)
        words = tuple(w for line in self.lines for w in line.words if w.text)
        level = None
        if self.kind is BlockKind.HEADING:
            height = max(line.height for line in self.lines) / self.body_height
            level = next((lv for ratio, lv in HEADING_LEVEL_RATIOS if height >= ratio), 3)
            while self.headings and self.headings[-1][0] >= level:
                self.headings.pop()
            self.headings.append((level, text))
        self.blocks.append(
            LayoutBlock(
                kind=self.kind,
                text=text,
                page=self.page,
                words=words if self.kind is not BlockKind.LIST_ITEM else self._item_words(),
                section_path=tuple(t for _, t in self.headings),
                heading_level=level,
                list_ordinal=self.ordinal,
            )
        )
        self.kind, self.lines, self.texts, self.ordinal = None, [], [], None
        self.labelled = False

    def _item_words(self) -> tuple[OcrWord, ...]:
        words = tuple(w for line in self.lines for w in line.words)
        return words[1:] if self.labelled else words

    def _start(self, kind: BlockKind, line: _Line, text: str, indent: float) -> None:
        self.flush()
        self.kind, self.lines, self.texts, self.indent = kind, [line], [text], indent

    def line(self, line: _Line, page: int, previous: _Line | None, marked: bool = False) -> None:
        self.page = page
        self.open_table = None
        gap = line.top - previous.bottom if previous is not None else float("inf")
        close = gap <= PARAGRAPH_GAP * self.body_height
        tolerance = INDENT_TOLERANCE * self.body_height
        continues = (
            self.kind in (BlockKind.LIST_ITEM, BlockKind.PARAGRAPH)
            and close
            and abs(line.left - self.indent) <= tolerance
        )
        label = self._label(line)
        if label is None and marked:
            label = None, line.words
        if line.ink >= HEADING_INK and not (continues and label is None):
            last = self.lines[-1] if self.lines else None
            if (
                self.kind is BlockKind.HEADING
                and last is not None
                and gap <= PARAGRAPH_GAP * line.height
                and abs(line.height - last.height) <= HEADING_HEIGHT_MATCH * last.height
            ):
                self.lines.append(line)
                self.texts.append(line.text)
            else:
                self._start(BlockKind.HEADING, line, line.text, line.left)
            return
        if label is not None:
            ordinal, rest = label
            self._start(BlockKind.LIST_ITEM, line, " ".join(w.text for w in rest), rest[0].box.x0)
            self.ordinal, self.labelled = ordinal, rest is not line.words
            return
        if continues:
            self.lines.append(line)
            self.texts.append(line.text)
            return
        self._start(BlockKind.PARAGRAPH, line, line.text, line.left)

    def _label(self, line: _Line) -> tuple[int | None, list[OcrWord]] | None:
        if len(line.words) < 2:
            return None
        first, second = line.words[0], line.words[1]
        if second.box.x0 - first.box.x1 < LABEL_GAP * line.height:
            return None
        number = NUMBER_LABEL.fullmatch(first.text)
        if number is not None:
            value = int(number.group(1))
            return (value if value > 0 else None), line.words[1:]
        if BULLET_LABEL.fullmatch(first.text):
            return None, line.words[1:]
        return None

    # -- tables --

    def table(self, grid: _Grid, page: int, first_on_page: bool, page_width: float) -> None:
        self.flush()
        self.page = page
        columns = grid.table.column_lines
        rows = grid.rows()
        previous = self.open_table
        continues = (
            first_on_page
            and previous is not None
            and len(previous.columns) == len(columns)
            and all(
                abs(a - b) <= COLUMN_MATCH * page_width
                for a, b in zip(previous.columns, columns, strict=True)
            )
        )
        if continues and previous is not None:
            index, offset, headers = previous.index, previous.next_row, previous.headers
            repeated = headers is not None and rows and rows[0][0] == headers
        else:
            index, offset, headers = self.tables, 0, self._header(rows)
            self.tables += 1
            repeated = headers is not None
        for position, (texts, words) in enumerate(rows):
            if not any(texts):
                continue
            is_header = bool(repeated) and position == 0
            self.blocks.append(
                LayoutBlock(
                    kind=BlockKind.TABLE_ROW,
                    text=CELL_SEPARATOR.join(texts),
                    page=page,
                    words=tuple(words),
                    section_path=tuple(t for _, t in self.headings),
                    cells=tuple(
                        TableCell(
                            header=None
                            if is_header or headers is None
                            else (headers[column] if column < len(headers) else None) or None,
                            text=text,
                        )
                        for column, text in enumerate(texts)
                    ),
                    is_header_row=is_header,
                    table_index=index,
                    row_index=offset + position,
                )
            )
        self.open_table = _OpenTable(index, columns, page_width, offset + len(rows), headers)

    @staticmethod
    def _header(rows: Sequence[tuple[list[str], list[OcrWord]]]) -> list[str] | None:
        filled = [(texts, words) for texts, words in rows if any(texts)]
        if len(filled) < 2 or not rows[0][1]:
            return None
        first = statistics.mean(w.dark_fraction for w in rows[0][1])
        rest = [w.dark_fraction for _, words in filled[1:] for w in words]
        if not rest:
            return None
        baseline = statistics.mean(rest)
        if baseline <= 0 or first / baseline < HEADER_BOLD_RATIO:
            return None
        return rows[0][0]


def _split_page(page: OcrPage) -> tuple[list[OcrWord], list[OcrWord], list[OcrWord], list[_Grid]]:
    height = page.transform.output_height
    grids = [_Grid(table, page.number) for table in page.tables]
    header, footer, body = [], [], []
    heights = [w.box.height for w in page.words]
    speck = SPECK * statistics.median(heights) if heights else 0.0
    for found in page.words:
        if max(found.box.x1 - found.box.x0, found.box.height) < speck:
            continue
        grid = next((g for g in grids if _inside(g.table, found)), None)
        if grid is not None:
            grid.add(found)
        elif found.box.y1 < FURNITURE_BAND * height:
            header.append(found)
        elif found.box.y0 > (1 - FURNITURE_BAND) * height:
            footer.append(found)
        else:
            body.append(found)
    return header, footer, body, grids


def _marked(line: _Line, marks: Sequence[Box]) -> bool:
    """A list mark left of the line's first word, vertically within the line."""
    return any(mark.x1 <= line.left and line.top <= mark.centre[1] <= line.bottom for mark in marks)


def layout_document(transcript: OcrTranscript) -> DocumentLayout:
    pages = [(page, *_split_page(page)) for page in transcript.pages]
    body_lines = [
        line for _, _, _, body, _ in pages for line in _visual_lines(body) if line.ink < HEADING_INK
    ]
    body_height = statistics.median(line.height for line in body_lines) if body_lines else 1.0
    builder = _Builder(body_height)
    furniture: list[Furniture] = []
    for page, header, footer, body, grids in pages:
        for name, words in (("page_header", header), ("page_footer", footer)):
            furniture.extend(
                Furniture(name, line.text, page.number) for line in _visual_lines(words)
            )
        elements: list[tuple[float, _Line | _Grid]] = [
            (line.top, line) for line in _visual_lines(body)
        ]
        elements.extend((grid.top, grid) for grid in grids)
        elements.sort(key=lambda item: item[0])
        previous: _Line | None = None
        for position, (_, element) in enumerate(elements):
            if isinstance(element, _Grid):
                builder.table(element, page.number, position == 0, page.transform.output_width)
                previous = None
            else:
                builder.line(element, page.number, previous, _marked(element, page.marks))
                previous = element
        builder.flush()
    return DocumentLayout(blocks=tuple(builder.blocks), furniture=tuple(furniture))
