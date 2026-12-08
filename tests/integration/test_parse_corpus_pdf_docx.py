"""Parse every supplied PDF and DOCX file (reference commit 799585d) and check structure.

Expected structure is computed independently with the standard library: for PDFs from the raw
objects (structure tree, ToUnicode maps, content streams), for DOCX from the package XML
(``zipfile`` and ``xml.etree``); not with pdfplumber, pdfminer or python-docx. Comparisons use
projections that do not depend on the parser's joining rules (for example text with all whitespace
removed, page sets and counts). Evaluation questions are never read. Skipped, with a reason, when
the corpus is absent.
"""

import hashlib
import io
import os
import re
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import pytest

from app.ingestion.inventory import CORPUS_RELATIVE_PATH, SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.ingestion.parsers import parse_document
from app.ingestion.parsers.base import DocumentParseError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
CORPUS = REFERENCE_ROOT / CORPUS_RELATIVE_PATH
RELEASES = REFERENCE_ROOT / "changes"

pytestmark = pytest.mark.skipif(
    not CORPUS.is_dir(),
    reason="supplied reference corpus not available (p1-policypilot is not part of this "
    "repository or CI); set POLICYPILOT_REFERENCE_ROOT or clone it per README",
)

EXPECTED_PDFS, EXPECTED_TEXT_PDFS, EXPECTED_PAGES = 66, 59, 710
EXPECTED_CORPUS_DOCX, EXPECTED_RELEASE_DOCX = 159, 5
SCANNED = {  # report numbers of the image-only PDFs, found by inspecting the corpus
    "CT-2018-01",
    "CT-2020-02",
    "IA-2021-07",
    "CT-2023-03",
    "CT-2025-02",
    "IA-2025-02",
    "QA-RPT-2025",
}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def squash(text: str) -> str:
    return "".join(text.split())


def fingerprint(paths: list[Path]) -> dict[Path, tuple[int, int, str]]:
    return {
        p: (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in paths
    }


# --- Independent PDF reading (standard library) ---------------------------------------------------

OBJ = re.compile(rb"(\d+)\s+0\s+obj\b(.*?)\bendobj", re.S)
REF = rb"(\d+)\s+0\s+R"
TEXT_OP = re.compile(
    rb"/([\w#]+)\s*<<[^<>]*?/MCID\s+(\d+)[^<>]*?>>\s*BDC|/Artifact\s*(?:<<.*?>>\s*)?B[MD]C"
    rb"|/[\w#]+\s*(?:<<[^<>]*?>>\s*)?B[MD]C|EMC|([-\d.]+)\s+([-\d.]+)\s+Td|/(\w+)\s+[\d.]+\s+Tf"
    rb"|\[(.*?)\]\s*TJ|<([0-9A-Fa-f]*)>\s*Tj",
    re.S,
)
ARTIFACT, UNMARKED = -1, -2
LETTER_HEIGHT = 792  # every corpus page is US Letter (checked in read_pdf)


@dataclass
class PdfElement:
    role: str
    kids: list["PdfElement | tuple[int, int]"] = field(default_factory=list)  # (page, mcid)


@dataclass
class PdfOracle:
    pages: int
    has_text_ops: bool
    images_per_page: list[int]
    info_title: str | None = None
    tree: list[PdfElement] = field(default_factory=list)
    texts: dict[tuple[int, int], str] = field(default_factory=dict)
    furniture: dict[tuple[str, str], list[int]] = field(default_factory=dict)


def pdf_objects(data: bytes) -> dict[int, tuple[bytes, bytes | None]]:
    objects: dict[int, tuple[bytes, bytes | None]] = {}
    for match in OBJ.finditer(data):
        body = match.group(2)
        start = re.search(rb"stream\r?\n", body)
        if start and b"endstream" in body:
            head, raw = body[: start.start()], body[start.end() : body.rindex(b"endstream")]
            if b"/FlateDecode" in head:
                raw = zlib.decompressobj().decompress(raw)
            objects[int(match.group(1))] = (head, raw)
        else:
            objects[int(match.group(1))] = (body, None)
    assert not any(b"/ObjStm" in head for head, _ in objects.values())  # none in this corpus
    return objects


def utf16(hex_text: bytes) -> str:
    return bytes.fromhex(hex_text.decode()).decode("utf-16-be")


def to_unicode(cmap: bytes) -> dict[int, str]:
    table: dict[int, str] = {}
    for block in re.findall(rb"beginbfchar(.*?)endbfchar", cmap, re.S):
        for code, target in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            table[int(code, 16)] = utf16(target)
    for block in re.findall(rb"beginbfrange(.*?)endbfrange", cmap, re.S):
        for low, high, target in re.findall(
            rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
        ):
            base = utf16(target)
            for code in range(int(low, 16), int(high, 16) + 1):
                table[code] = base[:-1] + chr(ord(base[-1]) + code - int(low, 16))
    return table


def resolve(objects: dict[int, tuple[bytes, bytes | None]], body: bytes, key: bytes) -> bytes:
    """The dictionary value of ``key``: an inline ``<< >>`` (nesting respected) or the body of the
    referenced object."""
    found = re.search(rb"/" + key + rb"\s*(<<|" + REF + rb")", body)
    if found is None:
        return b""
    if found.group(1) != b"<<":
        return objects[int(found.group(2))][0]
    depth, position = 0, found.start(1)
    while position < len(body):
        if body.startswith(b"<<", position):
            depth, position = depth + 1, position + 2
        elif body.startswith(b">>", position):
            depth, position = depth - 1, position + 2
            if depth == 0:
                return body[found.start(1) + 2 : position - 2]
        else:
            position += 1
    raise AssertionError("unbalanced dictionary")


def read_page(
    objects: dict[int, tuple[bytes, bytes | None]], body: bytes, number: int, oracle: PdfOracle
) -> None:
    resources = resolve(objects, body, b"Resources")
    fonts: dict[bytes, dict[int, str]] = {}
    for name, number_ in re.findall(rb"/(\w+)\s+" + REF, resolve(objects, resources, b"Font")):
        font = objects[int(number_)][0]
        assert b"/Type0" not in font  # one-byte codes only in this corpus
        unicode_ref = re.search(rb"/ToUnicode\s*" + REF, font)
        assert unicode_ref is not None
        fonts[name] = to_unicode(objects[int(unicode_ref.group(1))][1] or b"")
    oracle.images_per_page.append(
        len(re.findall(rb"/Im\w*\s+" + REF, resolve(objects, resources, b"XObject")))
    )
    contents = re.search(rb"/Contents\s*(\[.*?\]|" + REF + rb")", body, re.S)
    assert contents is not None
    stream = b"".join(objects[int(r)][1] or b"" for r in re.findall(REF, contents.group(1)))
    assert not re.search(rb"\)\s*\]?\s*T[jJ]", stream)  # only hex strings are shown in this corpus
    stack: list[int] = []
    font = b""
    y = 0.0
    lines: list[tuple[float, str]] = []
    for op in TEXT_OP.finditer(stream):
        token = op.group(0)
        if op.group(2):
            stack.append(int(op.group(2)))
        elif token.startswith(b"/Artifact"):
            stack.append(ARTIFACT)
        elif token.endswith((b"BMC", b"BDC")):
            stack.append(UNMARKED)
        elif token == b"EMC":
            stack.pop()
        elif op.group(3):
            y = float(op.group(4))
        elif op.group(5):
            font = op.group(5)
        else:
            hexes = (
                re.findall(rb"<([0-9A-Fa-f]*)>", op.group(6))
                if op.group(6) is not None
                else [op.group(7)]
            )
            text = "".join(fonts[font][code] for h in hexes for code in bytes.fromhex(h.decode()))
            oracle.has_text_ops = True
            owner = next((k for k in reversed(stack) if k != UNMARKED), UNMARKED)
            if owner == ARTIFACT:
                if lines and abs(lines[-1][0] - y) <= 2:
                    lines[-1] = (y, lines[-1][1] + text)
                else:
                    lines.append((y, text))
            else:
                assert owner >= 0, "text outside marked content"
                oracle.texts[(number, owner)] = oracle.texts.get((number, owner), "") + text
    for line_y, text in lines:  # PDF y grows upwards: a header sits in the top half
        if text.strip():
            key = ("page_header" if line_y > LETTER_HEIGHT / 2 else "page_footer", text.strip())
            pages = oracle.furniture.setdefault(key, [])
            if number not in pages:
                pages.append(number)


def read_pdf(data: bytes) -> PdfOracle:
    objects = pdf_objects(data)
    pages_root = re.search(rb"/Pages\s*" + REF, data)
    assert pages_root is not None
    root_body = objects[int(pages_root.group(1))][0]
    kids_match = re.search(rb"/Kids\s*\[(.*?)\]", root_body, re.S)
    assert kids_match is not None
    kids = [int(k) for k in re.findall(REF, kids_match.group(1))]
    page_number = {kid: index for index, kid in enumerate(kids, start=1)}
    boxes = re.findall(rb"/MediaBox\s*\[([^\]]*)\]", data)
    if b"/StructTreeRoot" in data:  # text PDFs are US Letter; scans use their image size
        assert boxes and all([float(v) for v in box.split()] == [0, 0, 612, 792] for box in boxes)
    oracle = PdfOracle(pages=len(kids), has_text_ops=False, images_per_page=[])
    for kid in kids:
        assert b"/Type /Pages" not in objects[kid][0] and b"/Type/Pages" not in objects[kid][0]
        read_page(objects, objects[kid][0], page_number[kid], oracle)
    info = re.search(rb"/Info\s*" + REF, data)
    if info:
        title = re.search(rb"/Title\s*<([0-9A-Fa-f]+)>", objects[int(info.group(1))][0])
        if title:
            raw = bytes.fromhex(title.group(1).decode())
            assert raw[:2] == b"\xfe\xff"
            oracle.info_title = raw[2:].decode("utf-16-be")
    tree_root = re.search(rb"/StructTreeRoot\s*" + REF, data)
    if tree_root:
        root = objects[int(tree_root.group(1))][0]
        role_map = dict(re.findall(rb"/([\w#]+)\s*/(\w+)", resolve(objects, root, b"RoleMap")))

        def role(raw: bytes) -> str:
            return role_map.get(raw, raw).decode().replace("#20", " ")

        def element(number: int) -> PdfElement:
            body = objects[number][0]
            tag = re.search(rb"/S\s*/([\w#]+)", body)
            own_page = re.search(rb"/Pg\s*" + REF, body)
            assert tag is not None
            found = PdfElement(role(tag.group(1)))
            kids_value = re.search(rb"/K\s*(\[.*?\]|" + REF + rb"|\d+)", body, re.S)
            if kids_value is None:
                return found
            for item in re.finditer(rb"<<.*?>>|" + REF + rb"|(\d+)", kids_value.group(1), re.S):
                if item.group(0).startswith(b"<<"):
                    mcr_page = re.search(rb"/Pg\s*" + REF, item.group(0))
                    mcid = re.search(rb"/MCID\s+(\d+)", item.group(0))
                    assert mcid is not None and (mcr_page or own_page)
                    page_ref = mcr_page or own_page
                    assert page_ref is not None
                    found.kids.append((page_number[int(page_ref.group(1))], int(mcid.group(1))))
                elif item.group(1):
                    found.kids.append(element(int(item.group(1))))
                else:
                    assert own_page is not None
                    found.kids.append((page_number[int(own_page.group(1))], int(item.group(2))))
            return found

        top = re.search(rb"/K\s*\[(.*?)\]", root, re.S)
        assert top is not None
        oracle.tree = [element(int(n)) for n in re.findall(REF, top.group(1))]
    return oracle


def walk(elements: list["PdfElement | tuple[int, int]"]) -> list[PdfElement]:
    found: list[PdfElement] = []
    for kid in elements:
        if isinstance(kid, PdfElement):
            found.append(kid)
            found.extend(walk(kid.kids))
    return found


def refs(element: "PdfElement | tuple[int, int]") -> list[tuple[int, int]]:
    if isinstance(element, tuple):
        return [element]
    return [r for kid in element.kids for r in refs(kid)]


def element_text(oracle: PdfOracle, element: PdfElement, skip: str = "") -> str:
    parts = []
    for kid in element.kids:
        if isinstance(kid, tuple):
            parts.append(oracle.texts.get(kid, ""))
        elif kid.role != skip:
            parts.append(element_text(oracle, kid, skip))
    return "".join(parts)


def body_paragraphs(elements: list["PdfElement | tuple[int, int]"]) -> list[PdfElement]:
    """P elements that are not inside a list or a table, in document order."""
    found: list[PdfElement] = []
    for kid in elements:
        if isinstance(kid, PdfElement) and kid.role not in {"L", "Table"}:
            found.extend([kid] if kid.role == "P" else body_paragraphs(kid.kids))
    return found


def page_span(oracle: PdfOracle, element: PdfElement) -> tuple[int, int | None]:
    pages = [page for page, mcid in refs(element) if oracle.texts.get((page, mcid), "").strip()]
    first, last = min(pages), max(pages)
    return first, (last if last > first else None)


# --- Independent DOCX reading (standard library) --------------------------------------------------


@dataclass
class DocxOracle:
    paragraphs: list[tuple[str, str]]  # (style id, text) of non-empty body paragraphs, in order
    tables: list[list[list[str]]]  # rows of cell texts
    first_rows_bold: list[bool]
    furniture: set[tuple[str, str]]  # ("header" | "footer", text)


def docx_text(paragraph: ElementTree.Element) -> str:
    pieces = []
    for node in paragraph.iter():
        if node.tag == f"{W}t":
            pieces.append(node.text or "")
        elif node.tag == f"{W}tab":
            pieces.append("\t")
        elif node.tag == f"{W}br":
            pieces.append("\n")
    return "".join(pieces).strip()


def read_docx(data: bytes) -> DocxOracle:
    package = zipfile.ZipFile(io.BytesIO(data))
    body = ElementTree.fromstring(package.read("word/document.xml")).find(f"{W}body")
    assert body is not None
    paragraphs: list[tuple[str, str]] = []
    tables: list[list[list[str]]] = []
    bold: list[bool] = []
    for child in body:
        if child.tag == f"{W}p":
            text = docx_text(child)
            style = child.find(f"{W}pPr/{W}pStyle")
            if text:
                paragraphs.append((style.get(f"{W}val", "") if style is not None else "", text))
        elif child.tag == f"{W}tbl":
            rows = []
            for tr in child.findall(f"{W}tr"):
                rows.append(
                    [
                        "\n".join(t for t in (docx_text(p) for p in tc.findall(f"{W}p")) if t)
                        for tc in tr.findall(f"{W}tc")
                    ]
                )
            tables.append(rows)
            first = child.findall(f"{W}tr")[0]
            runs = [
                r
                for r in first.iter(f"{W}r")
                if "".join(t.text or "" for t in r.iter(f"{W}t")).strip()
            ]
            bold.append(bool(runs) and all(r.find(f"{W}rPr/{W}b") is not None for r in runs))
    rels = ElementTree.fromstring(package.read("word/_rels/document.xml.rels"))
    furniture = set()
    for rel in rels.iter(f"{PKG}Relationship"):
        kind = rel.attrib["Type"].rsplit("/", 1)[-1]
        if kind in {"header", "footer"}:
            part = ElementTree.fromstring(package.read("word/" + rel.attrib["Target"]))
            text = "\n".join(t for t in (docx_text(p) for p in part.iter(f"{W}p")) if t)
            if text:
                furniture.add((kind, text))
    return DocxOracle(paragraphs, tables, bold, furniture)


# --- Fixtures -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pdfs() -> dict[Path, tuple[bytes, ParsedDocument | DocumentParseError]]:
    paths = sorted(p for p in CORPUS.rglob("*.pdf") if p.is_file())
    before = fingerprint(paths)
    results: dict[Path, tuple[bytes, ParsedDocument | DocumentParseError]] = {}
    for path in paths:
        data = path.read_bytes()
        try:
            results[path] = (data, parse_document(SourceFormat.PDF, data))
        except DocumentParseError as error:
            results[path] = (data, error)
    assert fingerprint(paths) == before  # sources are read, never changed
    return results


@pytest.fixture(scope="module")
def parsed_pdfs(
    pdfs: dict[Path, tuple[bytes, ParsedDocument | DocumentParseError]],
) -> dict[Path, tuple[PdfOracle, ParsedDocument]]:
    return {
        path: (read_pdf(data), doc)
        for path, (data, doc) in pdfs.items()
        if isinstance(doc, ParsedDocument)
    }


@pytest.fixture(scope="module")
def docx_files() -> dict[Path, tuple[DocxOracle, ParsedDocument]]:
    paths = sorted(p for p in CORPUS.rglob("*.docx") if p.is_file())
    paths += sorted(p for p in RELEASES.glob("*/files/**/*.docx") if p.is_file())
    before = fingerprint(paths)
    results: dict[Path, tuple[DocxOracle, ParsedDocument]] = {}
    failures: dict[str, str] = {}
    for path in paths:
        data = path.read_bytes()
        try:
            results[path] = (read_docx(data), parse_document(SourceFormat.DOCX, data))
        except DocumentParseError as error:
            failures[path.name] = str(error)
    assert failures == {}
    assert fingerprint(paths) == before
    return results


def kind_of(doc: ParsedDocument, kind: BlockKind) -> list[TextBlock]:
    return [b for b in doc.blocks if b.kind is kind]


# --- PDF tests ------------------------------------------------------------------------------------


def test_text_pdfs_parse_without_warnings_and_scans_require_ocr(
    pdfs: dict[Path, tuple[bytes, ParsedDocument | DocumentParseError]],
) -> None:
    assert len(pdfs) == EXPECTED_PDFS
    parsed = {p: d for p, (_, d) in pdfs.items() if isinstance(d, ParsedDocument)}
    failed = {p: d for p, (_, d) in pdfs.items() if isinstance(d, DocumentParseError)}
    assert len(parsed) == EXPECTED_TEXT_PDFS
    assert {path.name.split(" ")[0] for path in failed} == SCANNED
    for path, error in failed.items():
        oracle = read_pdf(pdfs[path][0])
        assert not oracle.has_text_ops and oracle.images_per_page == [1] * oracle.pages
        assert (
            error.reason
            == f"no text layer on any of {oracle.pages} pages (images only); OCR required"
        )
    assert {p.name: d.warnings for p, d in parsed.items() if d.warnings} == {}
    total_pages = sum(read_pdf(data).pages for data, _ in pdfs.values())
    assert total_pages == EXPECTED_PAGES


def test_pdf_text_is_complete_ordered_and_excludes_labels_and_furniture(
    parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]],
) -> None:
    for path, (oracle, doc) in parsed_pdfs.items():
        expected = "".join(
            element_text(oracle, top, skip="Lbl")
            for top in oracle.tree
            if isinstance(top, PdfElement)
        )
        parsed = "".join(  # row text adds " | " between cells; compare the cells themselves
            "".join(c.text for c in b.cells) if b.kind is BlockKind.TABLE_ROW else b.text
            for b in doc.blocks
        )
        assert squash(parsed) == squash(expected), path.name
        for block in doc.blocks:
            assert doc.canonical_text[block.char_start : block.char_end] == block.text


def test_pdf_headings_match_the_structure_tree_with_pages(
    parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]],
) -> None:
    levels: Counter[int] = Counter()
    for path, (oracle, doc) in parsed_pdfs.items():
        expected = [
            (int(e.role[1]), element_text(oracle, e).strip(), page_span(oracle, e))
            for e in walk(list(oracle.tree))
            if re.fullmatch(r"H[1-6]", e.role)
        ]
        parsed = [
            (b.heading_level, b.text, (b.locator.page, b.locator.page_end))
            for b in kind_of(doc, BlockKind.HEADING)
        ]
        assert parsed == expected, path.name
        levels.update(level for level, _, _ in parsed if level is not None)
    assert dict(levels) == {1: 59, 2: 911, 3: 1015, 4: 150}


def test_pdf_paragraphs_keep_text_and_page_ranges(
    parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]],
) -> None:
    crossing = 0
    for path, (oracle, doc) in parsed_pdfs.items():
        outside = body_paragraphs(list(oracle.tree))
        expected = Counter(
            (squash(element_text(oracle, e)), page_span(oracle, e))
            for e in outside
            if element_text(oracle, e).strip()
        )
        parsed = Counter(
            (squash(b.text), (b.locator.page, b.locator.page_end))
            for b in kind_of(doc, BlockKind.PARAGRAPH)
        )
        assert parsed == expected, path.name
        crossing += sum(1 for b in doc.blocks if b.locator.page_end is not None)
    assert crossing > 0  # paragraphs, items and rows that cross a page break keep their range


def test_pdf_list_items_keep_printed_numbers_and_depth(
    parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]],
) -> None:
    totals = Counter()
    for path, (oracle, doc) in parsed_pdfs.items():
        expected = []
        for item in walk(list(oracle.tree)):
            if item.role != "LI":
                continue
            label = "".join(
                element_text(oracle, k)
                for k in item.kids
                if isinstance(k, PdfElement) and k.role == "Lbl"
            ).strip()
            body = "".join(
                element_text(oracle, k, skip="L")
                for k in item.kids
                if isinstance(k, PdfElement) and k.role != "Lbl"
            )
            expected.append(
                (squash(body), int(label[:-1]) if re.fullmatch(r"\d+\.", label) else None)
            )
            totals["bullet" if label == "" else "numbered" if expected[-1][1] else "other"] += 1
        parsed = [(squash(b.text), b.list_ordinal) for b in kind_of(doc, BlockKind.LIST_ITEM)]
        assert parsed == expected, path.name
        assert {b.list_depth for b in kind_of(doc, BlockKind.LIST_ITEM)} <= {1}, path.name
    assert dict(totals) == {"bullet": 3153, "numbered": 948}


def test_pdf_tables_keep_rows_cells_headers_and_pages(
    parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]],
) -> None:
    tables = rows_total = header_rows = 0
    for path, (oracle, doc) in parsed_pdfs.items():
        expected_rows = []
        for table_index, table in enumerate(
            e for e in walk(list(oracle.tree)) if e.role == "Table"
        ):
            tables += 1
            for row_index, row in enumerate(k for k in table.kids if isinstance(k, PdfElement)):
                assert row.role == "TR"
                cells = [
                    squash(element_text(oracle, c)) for c in row.kids if isinstance(c, PdfElement)
                ]
                expected_rows.append((table_index, row_index, cells, page_span(oracle, row)))
        rows = kind_of(doc, BlockKind.TABLE_ROW)
        parsed_rows = [
            (
                r.locator.table_index,
                r.locator.row_index,
                [squash(c.text) for c in r.cells],
                (r.locator.page, r.locator.page_end),
            )
            for r in rows
        ]
        assert parsed_rows == expected_rows, path.name
        for r in rows:
            if r.locator.row_index == 0:
                assert r.is_header_row, (path.name, r.text)  # every first row is bold here
                header_rows += 1
            else:
                first = next(h for h in rows if h.locator.table_index == r.locator.table_index)
                assert [c.header for c in r.cells] == [c.text or None for c in first.cells]
        rows_total += len(rows)
    assert (tables, rows_total, header_rows) == (228, 2070, 228)


def test_pdf_running_headers_and_footers_and_title(
    parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]],
) -> None:
    for path, (oracle, doc) in parsed_pdfs.items():
        parsed = {
            (f.name, f.value): list(f.pages) for f in doc.headers if f.name.startswith("page_")
        }
        assert parsed == oracle.furniture, path.name
        assert all(pages == list(range(1, oracle.pages + 1)) for pages in parsed.values()), (
            path.name
        )
        for name, value in parsed:
            assert value not in doc.canonical_text, (path.name, name)
        assert doc.title == oracle.info_title, path.name


def test_pdf_spot_checks(parsed_pdfs: dict[Path, tuple[PdfOracle, ParsedDocument]]) -> None:
    (doc,) = [d for p, (_, d) in parsed_pdfs.items() if p.name.startswith("CT-2024-01 ")]
    first = doc.blocks[0]
    assert (first.text, first.heading_level, first.locator.page) == ("Harborline Bank, N.A.", 1, 1)
    cover = kind_of(doc, BlockKind.TABLE_ROW)
    assert cover[0].text == "Field | Detail" and cover[0].is_header_row
    assert (cover[1].cells[0].header, cover[1].cells[0].text) == ("Field", "Report Number")
    assert cover[1].cells[1].text == "CT-2024-01"
    numbers = [b.list_ordinal for b in kind_of(doc, BlockKind.LIST_ITEM) if b.list_ordinal]
    assert numbers[:6] == [1, 2, 3, 4, 5, 6]  # numbering continues across separate lists
    fields = {f.name: f for f in doc.headers}
    assert fields["page_header"].value == (
        "Harborline Bank, N.A. — Internal Use Only · CT-2024-01 · Version 1"
    )
    assert fields["pdf:Producer"].value.startswith("LibreOffice")


# --- DOCX tests -----------------------------------------------------------------------------------


def test_every_docx_parses_without_warnings(
    docx_files: dict[Path, tuple[DocxOracle, ParsedDocument]],
) -> None:
    releases = [p for p in docx_files if RELEASES in p.parents]
    assert (len(docx_files) - len(releases), len(releases)) == (
        EXPECTED_CORPUS_DOCX,
        EXPECTED_RELEASE_DOCX,
    )
    assert {p.name: d.warnings for p, (_, d) in docx_files.items() if d.warnings} == {}
    for _, doc in docx_files.values():
        for block in doc.blocks:
            assert doc.canonical_text[block.char_start : block.char_end] == block.text
            assert block.locator.page is None


def test_docx_paragraphs_headings_and_list_numbers_match_the_xml(
    docx_files: dict[Path, tuple[DocxOracle, ParsedDocument]],
) -> None:
    totals: Counter[str] = Counter()
    for path, (oracle, doc) in docx_files.items():
        expected = []
        counter = 0
        for style, text in oracle.paragraphs:
            heading = re.fullmatch(r"Heading([1-6])", style)
            if heading:
                expected.append(("heading", text, int(heading.group(1)), None))
            elif style == "ListNumber":
                counter += 1  # one numbering instance per document, never restarted
                expected.append(("list_item", text, None, counter))
            elif style == "ListBullet":
                expected.append(("list_item", text, None, None))
            else:
                expected.append(("paragraph", text, None, None))
        parsed = [
            (b.kind.value, b.text, b.heading_level, b.list_ordinal)
            for b in doc.blocks
            if b.kind is not BlockKind.TABLE_ROW
        ]
        assert parsed == expected, path.name
        totals.update(kind for kind, *_ in parsed)
        totals.update("numbered" for *_, ordinal in parsed if ordinal)
    assert dict(totals) == {
        "heading": 4473,
        "list_item": 10423,
        "numbered": 2536,
        "paragraph": 5060,
    }


def test_docx_tables_keep_cells_and_bold_header_rows(
    docx_files: dict[Path, tuple[DocxOracle, ParsedDocument]],
) -> None:
    tables = rows = 0
    for path, (oracle, doc) in docx_files.items():
        parsed = kind_of(doc, BlockKind.TABLE_ROW)
        expected = [
            (t, r, cells)
            for t, table in enumerate(oracle.tables)
            for r, cells in enumerate(table)
            if any(cells)
        ]
        assert [
            (b.locator.table_index, b.locator.row_index, [c.text for c in b.cells]) for b in parsed
        ] == expected, path.name
        assert oracle.first_rows_bold == [True] * len(oracle.tables), path.name
        assert [b.is_header_row for b in parsed] == [r == 0 for _, r, _ in expected], path.name
        tables += len(oracle.tables)
        rows += len(parsed)
    assert (tables, rows) == (895, 7756)


def test_docx_headers_and_footers_with_their_parts(
    docx_files: dict[Path, tuple[DocxOracle, ParsedDocument]],
) -> None:
    for path, (oracle, doc) in docx_files.items():
        furniture = [f for f in doc.headers if f.name.endswith(("_header", "_footer"))]
        assert {(f.name.rsplit("_", 1)[1], f.value) for f in furniture} == oracle.furniture, (
            path.name
        )
        assert all(
            f.part and re.fullmatch(r"word/(header|footer)\d+\.xml", f.part) for f in furniture
        )
        assert all(f.value not in doc.canonical_text for f in furniture), path.name
