"""PDF parser (pdfplumber over pdfminer.six) for PDFs with a text layer.

Tagged PDFs (the corpus PDFs are tagged by LibreOffice) are read through their own structure tree:
H1–H6 become headings, P (and roles mapped to P) paragraphs, L/LI list items, Table/TR/TD rows.
The tree is walked here, with each marked-content reference resolved to the page it names, because
text of one paragraph can continue on the next page. Block text is the characters of its marked
content exactly as the PDF encodes them, concatenated in tree order; no spaces are inserted (the
PDF already contains the spaces between words, and a line that ends in "post-" continues as
"implementation"). Surrounding whitespace of a block is trimmed.

List labels (bullets, "3.") are not part of item text; a numeric label gives ``list_ordinal``. A
table's first row is a header row when all its cells are TH, or all its non-empty cells are set in a
bold font. Text marked ``/Artifact`` (running headers and footers) stays out of the body and is kept
as ``page_header``/``page_footer`` fields with the pages it appears on. Document information
(``/Info``) is kept as written in ``pdf:`` fields and never parsed as dates.

A PDF without structure tags falls back to paragraphs per page split by line spacing, with a
warning. A PDF with no text on any page is an error (OCR is a separate, approved increment); pages
without text in an otherwise readable PDF are reported in ``warnings``.
"""

import io
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any, Final

import pdfplumber
from pdfminer.pdftypes import PDFObjRef, resolve1
from pdfminer.psparser import PSLiteral
from pdfplumber.page import Page
from pdfplumber.pdf import PDF
from pdfplumber.utils.exceptions import PdfminerException

from app.ingestion.inventory import SourceFormat, check_structure
from app.ingestion.models import BlockKind, HeaderField, ParsedDocument, TableCell
from app.ingestion.parsers.base import (
    CELL_SEPARATOR,
    DocumentParseError,
    PendingBlock,
    assemble,
    load_error,
    sha256_hex,
)

PARSER_NAME: Final = "pdf"
PARSER_VERSION: Final = (
    f"1+pdfplumber-{version('pdfplumber')}+pdfminer.six-{version('pdfminer.six')}"
)
SOURCE_FORMAT: Final = SourceFormat.PDF

HEADING_LEVELS: Final = {"H": 1, "H1": 1, "H2": 2, "H3": 3, "H4": 4, "H5": 5, "H6": 6}
CONTAINER_ROLES: Final = frozenset(
    {
        "Document",
        "DocumentFragment",
        "Part",
        "Art",
        "Sect",
        "Div",
        "BlockQuote",
        "NonStruct",
        "Private",
        "TOC",
        "TOCI",
        "Index",
        "Aside",
    }
)
ROW_GROUP_ROLES: Final = frozenset({"THead", "TBody", "TFoot"})
CELL_ROLES: Final = frozenset({"TD", "TH"})
MAX_ROLE_MAP_STEPS: Final = 10
MAX_TREE_DEPTH: Final = 200
NUMBER_LABEL: Final = re.compile(r"\(?([0-9]+)[.)]?")
BOLD_FONT: Final = re.compile("bold", re.IGNORECASE)
LINE_TOLERANCE: Final = 2.0  # points; characters this close vertically are on one line
PARAGRAPH_GAP: Final = 0.5  # untagged fallback: a gap above this fraction of line height
NO_TAGS_WARNING: Final = (
    "no structure tags: headings, lists and tables are not detected; "
    "paragraphs are split by line spacing"
)


@dataclass(frozen=True, slots=True)
class _Ref:
    """One marked-content sequence: an MCID on a page (pages counted from 1)."""

    page: int
    mcid: int


@dataclass(slots=True)
class _Node:
    role: str  # after RoleMap resolution
    kids: list["_Node | _Ref"]


@dataclass(frozen=True, slots=True)
class _Char:
    text: str
    bold: bool


@dataclass(slots=True)
class _PageText:
    """What the parser keeps of one page after reading its characters."""

    number: int
    runs: dict[int, list[_Char]]  # MCID -> characters in content order
    loose: int  # characters in no marked content and not marked as artifact
    furniture: list[tuple[str, str]]  # (field name, line text) of artifact lines, in order
    has_text: bool
    has_images: bool


# --- Reading pages --------------------------------------------------------------------------------


def _furniture(page: Page, chars: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    lines: list[tuple[float, str]] = []
    for char in chars:
        if lines and abs(lines[-1][0] - char["top"]) <= LINE_TOLERANCE:
            lines[-1] = (lines[-1][0], lines[-1][1] + char["text"])
        else:
            lines.append((char["top"], char["text"]))
    middle = float(page.height) / 2
    return [
        ("page_header" if top < middle else "page_footer", text.strip())
        for top, text in lines
        if text.strip()
    ]


def _read_page(page: Page) -> _PageText:
    runs: dict[int, list[_Char]] = defaultdict(list)
    artifacts: list[dict[str, Any]] = []
    loose = 0
    for char in page.chars:
        if char.get("tag") == "Artifact":
            artifacts.append(char)
        elif char.get("mcid") is not None:
            runs[int(char["mcid"])].append(
                _Char(char["text"], bool(BOLD_FONT.search(char.get("fontname", ""))))
            )
        else:
            loose += 1
    return _PageText(
        number=page.page_number,
        runs=dict(runs),
        loose=loose,
        furniture=_furniture(page, artifacts),
        has_text=any(char["text"].strip() for char in page.chars),
        has_images=bool(page.images),
    )


# --- Structure tree -------------------------------------------------------------------------------


def _name(value: object) -> str:
    if isinstance(value, PSLiteral):
        name = value.name
        return name.decode("latin-1") if isinstance(name, bytes) else str(name)
    return str(value)


def _items(value: object) -> list[object]:
    resolved = resolve1(value)
    if resolved is None:
        return []
    return list(resolved) if isinstance(resolved, list) else [value]


class _TreeReader:
    """Turns the PDF structure tree into ``_Node`` objects with page-resolved references."""

    def __init__(self, pdf: PDF, root: dict[str, Any]) -> None:
        self._pages = {page.page_obj.pageid: page.page_number for page in pdf.pages}
        role_map = resolve1(root.get("RoleMap"))
        self._role_map: dict[str, object] = role_map if isinstance(role_map, dict) else {}
        self._seen: set[int] = set()

    def _role(self, value: object) -> str:
        role = _name(value)
        for _ in range(MAX_ROLE_MAP_STEPS):
            mapped = self._role_map.get(role)
            if mapped is None or _name(mapped) == role:
                break
            role = _name(mapped)
        return role

    def _page(self, ref: object, inherited: int | None) -> int | None:
        if isinstance(ref, PDFObjRef):
            return self._pages.get(ref.objid, inherited)
        return inherited

    def elements(
        self, kids: object, page: int | None = None, depth: int = 0
    ) -> list["_Node | _Ref"]:
        if depth > MAX_TREE_DEPTH:
            raise DocumentParseError(SOURCE_FORMAT, "structure tree is nested too deeply")
        result: list[_Node | _Ref] = []
        for kid in _items(kids):
            if isinstance(kid, PDFObjRef):
                if kid.objid in self._seen:
                    raise DocumentParseError(SOURCE_FORMAT, "structure tree contains a cycle")
                self._seen.add(kid.objid)
            obj = resolve1(kid)
            if isinstance(obj, int) and page is not None:
                result.append(_Ref(page, obj))
            elif isinstance(obj, dict) and "MCID" in obj:
                target = self._page(obj.get("Pg"), page)
                if target is not None:
                    result.append(_Ref(target, int(obj["MCID"])))
            elif isinstance(obj, dict) and "S" in obj:
                own_page = self._page(obj.get("Pg"), page)
                children = self.elements(obj.get("K"), own_page, depth + 1)
                result.append(_Node(self._role(obj["S"]), children))
            # object references (/OBJR, e.g. link annotations) carry no page text
        return result


def _structure(pdf: PDF) -> list["_Node | _Ref"] | None:
    root = resolve1(pdf.doc.catalog.get("StructTreeRoot"))
    if not isinstance(root, dict):
        return None
    return _TreeReader(pdf, root).elements(root.get("K"))


def _all_refs(kids: Sequence["_Node | _Ref"]) -> Iterator[_Ref]:
    for kid in kids:
        if isinstance(kid, _Ref):
            yield kid
        else:
            yield from _all_refs(kid.kids)


# --- Turning the tree into blocks -----------------------------------------------------------------


class _Emitter:
    def __init__(self, pages: dict[int, _PageText]) -> None:
        self._pages = pages
        self.pending: list[PendingBlock] = []
        self.warnings: list[str] = []
        self._headings: list[tuple[int, str]] = []
        self._tables = 0

    @property
    def _path(self) -> tuple[str, ...]:
        return tuple(text for _, text in self._headings)

    def _chars(self, ref: _Ref) -> list[_Char]:
        page = self._pages.get(ref.page)
        return page.runs.get(ref.mcid, []) if page is not None else []

    def _refs(self, kids: Sequence["_Node | _Ref"], skip: frozenset[str]) -> Iterator[_Ref]:
        for kid in kids:
            if isinstance(kid, _Ref):
                yield kid
            elif kid.role not in skip:
                yield from self._refs(kid.kids, skip)

    def _text(self, kids: Sequence["_Node | _Ref"], skip: frozenset[str] = frozenset()) -> str:
        return "".join(c.text for ref in self._refs(kids, skip) for c in self._chars(ref))

    def _pieces(
        self, kids: Sequence["_Node | _Ref"], skip: frozenset[str] = frozenset()
    ) -> list[str]:
        """Text of each block-level child (adjacent references form one piece), non-empty only."""
        pieces: list[str] = []
        loose: list[_Node | _Ref] = []
        for kid in [*kids, None]:
            if isinstance(kid, _Ref):
                loose.append(kid)
                continue
            if loose:
                pieces.append(self._text(loose).strip())
                loose = []
            if kid is not None and kid.role not in skip:
                pieces.append(self._text([kid], skip).strip())
        return [piece for piece in pieces if piece]

    def _pages_of(self, kids: Sequence["_Node | _Ref"]) -> tuple[int | None, int | None]:
        pages = [
            ref.page
            for ref in self._refs(kids, frozenset())
            if any(not c.text.isspace() for c in self._chars(ref))
        ]
        if not pages:
            return None, None
        first, last = min(pages), max(pages)
        return first, (last if last > first else None)

    def _add(
        self, kind: BlockKind, text: str, kids: Sequence["_Node | _Ref"], **fields: Any
    ) -> None:
        page, page_end = self._pages_of(kids)
        self.pending.append(
            PendingBlock(
                kind, text, section_path=self._path, page=page, page_end=page_end, **fields
            )
        )

    def node(self, kid: "_Node | _Ref") -> None:
        if isinstance(kid, _Ref):
            self._paragraph([kid])
        elif kid.role in HEADING_LEVELS:
            self._heading(kid, HEADING_LEVELS[kid.role])
        elif kid.role == "L":
            self._list(kid, depth=1)
        elif kid.role == "Table":
            self._table(kid)
        elif kid.role in CONTAINER_ROLES:
            self.walk(kid.kids)
        else:  # P and any other element is one paragraph with all text inside it
            self._paragraph([kid])

    def walk(self, kids: Sequence["_Node | _Ref"]) -> None:
        """Emit blocks for a sequence of elements; adjacent loose references form a paragraph."""
        loose: list[_Node | _Ref] = []
        for kid in kids:
            if isinstance(kid, _Ref):
                loose.append(kid)
                continue
            if loose:
                self._paragraph(loose)
                loose = []
            self.node(kid)
        if loose:
            self._paragraph(loose)

    def _paragraph(self, kids: Sequence["_Node | _Ref"]) -> None:
        text = self._text(kids).strip()
        if text:
            self._add(BlockKind.PARAGRAPH, text, kids)

    def _heading(self, node: _Node, level: int) -> None:
        text = self._text(node.kids).strip()
        if not text:
            return
        while self._headings and self._headings[-1][0] >= level:
            self._headings.pop()
        self._headings.append((level, text))
        self._add(BlockKind.HEADING, text, node.kids, heading_level=level)

    def _list(self, node: _Node, depth: int) -> None:
        for kid in node.kids:
            if isinstance(kid, _Node) and kid.role == "LI":
                self._item(kid, depth)
            elif isinstance(kid, _Node) and kid.role == "L":
                self._list(kid, depth + 1)
            elif isinstance(kid, _Node) and kid.role == "Lbl":
                continue  # a label outside an item labels nothing
            else:
                self._item(_Node("LI", [kid]), depth)

    def _item(self, item: _Node, depth: int) -> None:
        labels = [k for k in item.kids if isinstance(k, _Node) and k.role == "Lbl"]
        label = self._text(labels).strip()
        match = NUMBER_LABEL.fullmatch(label)
        ordinal = int(match.group(1)) if match and int(match.group(1)) > 0 else None
        body = [k for k in item.kids if not (isinstance(k, _Node) and k.role == "Lbl")]
        content = [
            part
            for k in body
            for part in (k.kids if isinstance(k, _Node) and k.role == "LBody" else [k])
        ]
        text = "\n".join(self._pieces(content, skip=frozenset({"L"})))
        if text:
            self._add(BlockKind.LIST_ITEM, text, content, list_depth=depth, list_ordinal=ordinal)
        for part in content:
            if isinstance(part, _Node) and part.role == "L":
                self._list(part, depth + 1)

    def _is_bold(self, cell: _Node) -> bool:
        chars = [c for ref in self._refs(cell.kids, frozenset()) for c in self._chars(ref)]
        visible = [c for c in chars if not c.text.isspace()]
        return bool(visible) and all(c.bold for c in visible)

    def _table(self, node: _Node) -> None:
        index = self._tables
        self._tables += 1
        rows: list[_Node] = []
        for kid in node.kids:
            if isinstance(kid, _Node) and kid.role == "TR":
                rows.append(kid)
            elif isinstance(kid, _Node) and kid.role in ROW_GROUP_ROLES:
                rows.extend(k for k in kid.kids if isinstance(k, _Node) and k.role == "TR")
            else:
                self.node(kid)  # e.g. a caption
        headers: dict[int, str | None] = {}
        has_header = False
        widths: set[int] = set()
        for row_index, row in enumerate(rows):
            cells = [k for k in row.kids if isinstance(k, _Node) and k.role in CELL_ROLES]
            texts = ["\n".join(self._pieces(cell.kids)) for cell in cells]
            if row_index == 0 and any(texts):
                has_header = all(cell.role == "TH" for cell in cells) or all(
                    self._is_bold(cell) for cell, text in zip(cells, texts, strict=True) if text
                )
                if has_header:
                    headers = {column: text or None for column, text in enumerate(texts)}
            if not any(texts):
                continue
            widths.add(len(cells))
            is_header = has_header and row_index == 0
            self._add(
                BlockKind.TABLE_ROW,
                CELL_SEPARATOR.join(texts),
                row.kids,
                cells=tuple(
                    TableCell(
                        header=None if is_header or not has_header else headers.get(column),
                        text=text,
                    )
                    for column, text in enumerate(texts)
                ),
                is_header_row=is_header,
                table_index=index,
                row_index=row_index,
            )
        if len(widths) > 1:
            self.warnings.append(
                f"table {index} has rows with different numbers of cells; "
                "headers are matched by position"
            )


# --- Untagged fallback ----------------------------------------------------------------------------


def _untagged_blocks(page: Page) -> list[PendingBlock]:
    body = page.filter(lambda obj: obj.get("tag") != "Artifact")
    blocks: list[PendingBlock] = []
    lines: list[str] = []
    previous: dict[str, Any] | None = None
    for line in body.extract_text_lines(return_chars=False):
        height = float(line["bottom"]) - float(line["top"])
        if (
            previous is not None
            and float(line["top"]) - float(previous["bottom"]) > PARAGRAPH_GAP * height
        ):
            blocks.append(
                PendingBlock(BlockKind.PARAGRAPH, "\n".join(lines), page=page.page_number)
            )
            lines = []
        lines.append(line["text"])
        previous = line
    if lines:
        blocks.append(PendingBlock(BlockKind.PARAGRAPH, "\n".join(lines), page=page.page_number))
    return blocks


# --- Document -------------------------------------------------------------------------------------


def _info_fields(pdf: PDF) -> list[HeaderField]:
    return [
        HeaderField(name=f"pdf:{key}", value=value.strip())
        for key, value in pdf.metadata.items()
        if isinstance(value, str) and value.strip()
    ]


def _furniture_fields(pages: Sequence[_PageText]) -> list[HeaderField]:
    found: dict[tuple[str, str], list[int]] = {}
    for page in pages:
        for key in dict.fromkeys(page.furniture):
            found.setdefault(key, []).append(page.number)
    return [
        HeaderField(name=name, value=value, pages=tuple(numbers))
        for (name, value), numbers in found.items()
    ]


def _parse(pdf: PDF, data: bytes) -> ParsedDocument:
    pages = [_read_page(page) for page in pdf.pages]
    if not any(page.has_text for page in pages):
        if any(page.has_images for page in pages):
            reason = f"no text layer on any of {len(pages)} pages (images only); OCR required"
        else:
            reason = f"no text or images on any of {len(pages)} pages"
        raise DocumentParseError(SOURCE_FORMAT, reason)
    warnings = [
        f"page {page.number} has no text layer (images only); OCR required for it"
        for page in pages
        if page.has_images and not page.has_text
    ]
    structure = _structure(pdf)
    emitter = _Emitter({page.number: page for page in pages})
    if structure is not None:
        emitter.walk(structure)
    if emitter.pending:
        pending = emitter.pending
        warnings.extend(emitter.warnings)
        referenced = set(_all_refs(structure or []))
        for page in pages:
            outside = page.loose + sum(
                len(chars)
                for mcid, chars in page.runs.items()
                if _Ref(page.number, mcid) not in referenced
            )
            if outside:
                warnings.append(
                    f"page {page.number}: {outside} characters are outside the structure tree "
                    "and were not extracted"
                )
    else:
        pending = [block for page in pdf.pages for block in _untagged_blocks(page)]
        warnings.append(NO_TAGS_WARNING)
    canonical_text, blocks = assemble(pending)
    info = _info_fields(pdf)
    title = next((f.value for f in info if f.name == "pdf:Title"), None)
    return ParsedDocument(
        source_format=SOURCE_FORMAT,
        input_sha256=sha256_hex(data),
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=title,
        canonical_text=canonical_text,
        blocks=blocks,
        headers=(*info, *_furniture_fields(pages)),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def parse_pdf(data: bytes) -> ParsedDocument:
    """Parse the bytes of one PDF. Raises ``DocumentParseError`` with a reason."""
    reason = check_structure(SOURCE_FORMAT, data)
    if reason is not None:
        raise DocumentParseError(SOURCE_FORMAT, reason)
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return _parse(pdf, data)
    except DocumentParseError:
        raise
    except PdfminerException as error:  # pdfplumber wraps the pdfminer error; report the original
        cause = error.args[0] if error.args and isinstance(error.args[0], Exception) else error
        raise load_error(SOURCE_FORMAT, cause) from error
    except Exception as error:  # pdfminer raises many undocumented exception types
        raise load_error(SOURCE_FORMAT, error) from error
