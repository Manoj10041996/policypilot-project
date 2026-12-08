"""HTML parser (BeautifulSoup with the standard-library ``html.parser`` backend).

The page body is walked once, in document order, and turned into blocks: headings, paragraphs,
list items and table rows. Text follows browser rendering rules: runs of ASCII whitespace become one
space, ``<br>`` becomes a newline, entities are decoded, and non-breaking spaces, typographic quotes
and dashes are kept. Nothing else is changed. ``<head>``, ``<script>``, ``<style>``, ``<template>``,
``<noscript>`` and comments produce no text; the ``<title>`` becomes ``ParsedDocument.title`` only.
Links keep their text and are never followed.

Each piece of text is added to exactly one block: a block element ends the text collected so far,
so nested containers (a ``<p>`` inside a ``<blockquote>`` inside a ``<div>``) cannot repeat it.
Paragraphs inside a list item stay part of that list item.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from importlib.metadata import version
from typing import Final

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PageElement, PreformattedString, Tag
from bs4.exceptions import ParserRejectedMarkup

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TableCell
from app.ingestion.parsers.base import (
    CELL_SEPARATOR,
    DocumentParseError,
    PendingBlock,
    assemble,
    sha256_hex,
)

PARSER_NAME: Final = "html"
PARSER_VERSION: Final = f"1+beautifulsoup4-{version('beautifulsoup4')}"
TREE_BUILDER: Final = "html.parser"

SKIPPED_TAGS: Final = frozenset({"head", "title", "script", "style", "template", "noscript"})
HEADING_LEVELS: Final = {f"h{level}": level for level in range(1, 7)}
LIST_TAGS: Final = frozenset({"ul", "ol"})
BLOCK_TAGS: Final = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details",
        "dialog", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
        "header", "hgroup", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "summary",
        "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }
)  # fmt: skip
ASCII_WHITESPACE: Final = re.compile(r"[ \t\n\r\f]+")


class _Break(Enum):
    HARD = auto()  # <br>: always starts a new line
    SOFT = auto()  # block boundary inside a heading or cell: new line only after text


_Segment = str | _Break


def _collapse(text: str) -> str:
    return ASCII_WHITESPACE.sub(" ", text).strip(" ")


def _render(segments: Sequence[_Segment]) -> str:
    """Render collected text like a browser: collapse whitespace per line, keep <br> lines."""
    lines: list[str] = []
    current: list[str] = []
    for segment in segments:
        if isinstance(segment, str):
            current.append(segment)
        elif segment is _Break.HARD or _collapse("".join(current)):
            lines.append(_collapse("".join(current)))
            current = []
    lines.append(_collapse("".join(current)))
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _render_preformatted(segments: Sequence[_Segment]) -> str:
    """Keep whitespace exactly; drop the newline that directly follows <pre> and trailing space."""
    text = "".join(segment if isinstance(segment, str) else "\n" for segment in segments)
    text = text.removeprefix("\r\n").removeprefix("\n")
    return text.rstrip(" \t\n\r\f")


def _is_text(node: PageElement) -> bool:
    # Comments, doctype, CDATA and processing instructions are PreformattedString subclasses.
    return isinstance(node, NavigableString) and not isinstance(node, PreformattedString)


def _inline_segments(node: Tag) -> list[_Segment]:
    """All text below ``node``, with <br> as hard breaks and nested blocks as soft breaks."""
    segments: list[_Segment] = []
    for child in node.children:
        if _is_text(child):
            segments.append(str(child))
        elif isinstance(child, Tag) and child.name not in SKIPPED_TAGS:
            if child.name == "br":
                segments.append(_Break.HARD)
            elif child.name in BLOCK_TAGS or child.name in HEADING_LEVELS:
                segments.extend((_Break.SOFT, *_inline_segments(child), _Break.SOFT))
            else:
                segments.extend(_inline_segments(child))
    return segments


def _positive_int(value: object) -> int | None:
    if isinstance(value, str) and value.strip().isdigit():
        number = int(value.strip())
        return number if number >= 1 else None
    return None


@dataclass(frozen=True, slots=True)
class _ListContext:
    depth: int
    ordinal: int | None


class _Extractor:
    """Walks the body once and collects pending blocks in document order."""

    def __init__(self) -> None:
        self.pending: list[PendingBlock] = []
        self.warnings: list[str] = []
        self._buffer: list[_Segment] = []
        self._headings: list[tuple[int, str]] = []
        self._list_items: list[_ListContext] = []  # innermost list item last
        self._list_depth = 0
        self._table_count = 0

    @property
    def _section_path(self) -> tuple[str, ...]:
        return tuple(text for _, text in self._headings)

    def _add_text(self, text: str) -> None:
        """Add a paragraph, or a list item when inside one (its paragraphs belong to the item)."""
        if not self._list_items:
            self.pending.append(
                PendingBlock(BlockKind.PARAGRAPH, text, section_path=self._section_path)
            )
            return
        item = self._list_items[-1]
        self.pending.append(
            PendingBlock(
                BlockKind.LIST_ITEM,
                text,
                section_path=self._section_path,
                list_depth=item.depth,
                list_ordinal=item.ordinal,
            )
        )

    def flush(self) -> None:
        text = _render(self._buffer)
        self._buffer = []
        if text:
            self._add_text(text)

    def walk_children(self, node: Tag) -> None:
        for child in node.children:
            self.walk(child)

    def walk(self, node: PageElement) -> None:
        if _is_text(node):
            self._buffer.append(str(node))
            return
        if not isinstance(node, Tag) or node.name in SKIPPED_TAGS:
            return
        name = node.name
        if name == "br":
            self._buffer.append(_Break.HARD)
        elif name in HEADING_LEVELS:
            self._heading(node, HEADING_LEVELS[name])
        elif name in LIST_TAGS:
            self._list(node)
        elif name == "li":  # a list item outside <ul>/<ol>
            self._list_item(node, _ListContext(max(self._list_depth, 1), None))
        elif name == "table":
            self._table(node)
        elif name == "pre":
            self.flush()
            text = _render_preformatted(_inline_segments(node))
            if text:
                self._add_text(text)
        elif name in BLOCK_TAGS:
            self.flush()
            self.walk_children(node)
            self.flush()
        else:
            self.walk_children(node)  # inline element: its text joins the current block

    def _heading(self, node: Tag, level: int) -> None:
        self.flush()
        text = _render(_inline_segments(node))
        if not text:
            return
        while self._headings and self._headings[-1][0] >= level:
            self._headings.pop()
        self._headings.append((level, text))
        self.pending.append(
            PendingBlock(
                kind=BlockKind.HEADING,
                text=text,
                section_path=self._section_path,
                heading_level=level,
            )
        )

    def _list(self, node: Tag) -> None:
        self.flush()
        ordered = node.name == "ol"
        start = _positive_int(node.get("start")) if node.has_attr("start") else 1
        if ordered and start is None:
            self.warnings.append("ordered list with a start below 1: item numbers not recorded")
        ordinal = start if ordered else None
        self._list_depth += 1
        for child in node.children:
            if isinstance(child, Tag) and child.name == "li":
                self._list_item(child, _ListContext(self._list_depth, ordinal))
                if ordinal is not None:
                    ordinal += 1
            else:
                self.walk(child)
        self.flush()
        self._list_depth -= 1

    def _list_item(self, node: Tag, context: _ListContext) -> None:
        self.flush()
        self._list_items.append(context)
        self.walk_children(node)
        self.flush()
        self._list_items.pop()

    def _table(self, table: Tag) -> None:
        self.flush()
        index = self._table_count
        self._table_count += 1
        caption = table.find("caption", recursive=False)
        if isinstance(caption, Tag):
            text = _render(_inline_segments(caption))
            if text:
                self._add_text(text)
        headers: list[str] = []
        for row_index, (row, in_head) in enumerate(_table_rows(table)):
            cells = [c for c in row.children if isinstance(c, Tag) and c.name in ("td", "th")]
            if any(c.has_attr("rowspan") for c in cells):
                self.warnings.append(f"table {index}: rowspan not expanded; headers may shift")
            if any(c.find("table") is not None for c in cells):
                self.warnings.append(f"table {index}: nested table flattened into cell text")
            texts = [_render(_inline_segments(c)) for c in cells]
            spans = [_positive_int(c.get("colspan")) or 1 for c in cells]
            is_header = in_head or (bool(cells) and all(c.name == "th" for c in cells))
            if is_header:
                headers = [
                    text for text, span in zip(texts, spans, strict=True) for _ in range(span)
                ]
                row_cells = tuple(TableCell(header=None, text=text) for text in texts)
            else:
                row_cells = tuple(_data_cells(texts, spans, headers))
            if not any(texts):
                continue  # an empty row produces no block; row numbering still counts it
            self.pending.append(
                PendingBlock(
                    kind=BlockKind.TABLE_ROW,
                    text=CELL_SEPARATOR.join(texts),
                    section_path=self._section_path,
                    cells=row_cells,
                    is_header_row=is_header,
                    table_index=index,
                    row_index=row_index,
                )
            )


def _table_rows(table: Tag) -> Iterator[tuple[Tag, bool]]:
    """The table's own rows in order (rows of nested tables excluded), flagged when in <thead>."""
    for child in table.children:
        if not isinstance(child, Tag):
            continue
        if child.name in ("thead", "tbody", "tfoot"):
            for row in child.children:
                if isinstance(row, Tag) and row.name == "tr":
                    yield row, child.name == "thead"
        elif child.name == "tr":
            yield child, False


def _data_cells(texts: list[str], spans: list[int], headers: list[str]) -> Iterator[TableCell]:
    column = 0
    for text, span in zip(texts, spans, strict=True):
        yield TableCell(header=headers[column] if column < len(headers) else None, text=text)
        column += span


def parse_html(data: bytes) -> ParsedDocument:
    """Parse one HTML file. Raises ``DocumentParseError`` with a reason when it cannot."""
    try:
        markup = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentParseError(
            SourceFormat.HTML, f"not valid UTF-8 (first bad byte at offset {error.start})"
        ) from None
    try:
        soup = BeautifulSoup(markup, TREE_BUILDER)
    except ParserRejectedMarkup as error:
        raise DocumentParseError(SourceFormat.HTML, f"markup rejected ({error})") from None
    if soup.body is None:
        raise DocumentParseError(SourceFormat.HTML, "no <body> element")

    extractor = _Extractor()
    extractor.walk_children(soup.body)
    extractor.flush()
    if not extractor.pending:
        raise DocumentParseError(SourceFormat.HTML, "no text content in <body>")

    canonical_text, blocks = assemble(extractor.pending)
    title = _render(_inline_segments(soup.title)) if soup.title is not None else ""
    return ParsedDocument(
        source_format=SourceFormat.HTML,
        input_sha256=sha256_hex(data),
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=title or None,
        canonical_text=canonical_text,
        blocks=blocks,
        warnings=tuple(dict.fromkeys(extractor.warnings)),  # de-duplicated, order kept
    )
