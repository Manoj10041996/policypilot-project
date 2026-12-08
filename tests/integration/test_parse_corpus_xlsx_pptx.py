"""Parse every supplied XLSX and PPTX file (reference commit 799585d) and check structure.

Expected structure is computed independently from the raw package XML with the standard library
(``zipfile`` and ``xml.etree``), not with openpyxl or python-pptx, or taken from files inspected by
hand. Evaluation questions are never read. Skipped, with a reason, when the corpus is absent.
"""

import hashlib
import io
import os
import posixpath
import re
import zipfile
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

pytestmark = pytest.mark.skipif(
    not CORPUS.is_dir(),
    reason="supplied reference corpus not available (p1-policypilot is not part of this "
    "repository or CI); set POLICYPILOT_REFERENCE_ROOT or clone it per README",
)

EXPECTED_WORKBOOKS = 13
EXPECTED_DECKS = 8
EXPECTED_SLIDES = 126

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"


def files(suffix: str) -> list[Path]:
    return sorted(p for p in CORPUS.rglob(f"*{suffix}") if p.is_file())


def fingerprint(paths: list[Path]) -> dict[Path, tuple[int, int, str]]:
    return {
        p: (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in paths
    }


def xml(package: zipfile.ZipFile, part: str) -> ElementTree.Element:
    return ElementTree.fromstring(package.read(part))


def targets(package: zipfile.ZipFile, part: str) -> dict[str, str]:
    """Relationship id -> absolute part name, for the relationships of ``part``."""
    folder, name = posixpath.split(part)
    rels = xml(package, posixpath.join(folder, "_rels", name + ".rels"))
    return {  # a target starting with "/" is relative to the package root
        rel.attrib["Id"]: posixpath.normpath(posixpath.join("/" + folder, rel.attrib["Target"]))[1:]
        for rel in rels.iter(f"{PKG}Relationship")
    }


# --- Independent XLSX expectations ---------------------------------------------------------------


def expected_sheets(package: zipfile.ZipFile) -> list[tuple[str, dict[str, str]]]:
    """(sheet name, {cell ref: stored value}) in workbook order, non-empty cells only."""
    rel_targets = targets(package, "xl/workbook.xml")
    result = []
    for sheet in xml(package, "xl/workbook.xml").iter(f"{MAIN}sheet"):
        root = xml(package, rel_targets[sheet.attrib[f"{REL}id"]])
        values: dict[str, str] = {}
        for cell in root.iter(f"{MAIN}c"):
            kind = cell.attrib.get("t", "n")
            assert kind in {"inlineStr", "n"}, kind  # the only types in this corpus
            if kind == "inlineStr":
                value = "".join(t.text or "" for t in cell.iter(f"{MAIN}t"))
            else:
                value = cell.findtext(f"{MAIN}v") or ""
            if value.strip():
                values[cell.attrib["r"]] = value
        result.append((sheet.attrib["name"], values))
    return result


def same_value(parsed: str, stored: str) -> bool:
    if parsed == stored:
        return True
    try:
        return float(parsed) == float(stored)
    except ValueError:
        return False


# --- Independent PPTX expectations ---------------------------------------------------------------


def paragraph_texts(shape: ElementTree.Element) -> list[str]:
    texts = []
    for paragraph in shape.iter(f"{A}p"):
        pieces = []
        for child in paragraph:
            if child.tag in {f"{A}r", f"{A}fld"}:
                pieces.append(child.findtext(f"{A}t") or "")
            elif child.tag == f"{A}br":
                pieces.append("\n")
        text = "".join(pieces).strip()
        if text:
            texts.append(text)
    return texts


def placeholder_type(shape: ElementTree.Element) -> str | None:
    placeholder = shape.find(f"{P}nvSpPr/{P}nvPr/{P}ph")
    return None if placeholder is None else placeholder.attrib.get("type", "body")


def expected_slides(package: zipfile.ZipFile) -> list[tuple[list[tuple[str, str]], list[str]]]:
    """Per slide in presentation order: (kind, text) of slide shapes, and notes paragraphs."""
    rel_targets = targets(package, "ppt/presentation.xml")
    slides = []
    for slide_id in xml(package, "ppt/presentation.xml").iter(f"{P}sldId"):
        part = rel_targets[slide_id.attrib[f"{REL}id"]]
        content: list[tuple[str, str]] = []
        for shape in xml(package, part).iter(f"{P}sp"):
            kind = "heading" if placeholder_type(shape) in {"title", "ctrTitle"} else "paragraph"
            content.extend((kind, text) for text in paragraph_texts(shape))
        notes: list[str] = []
        notes_parts = [t for t in targets(package, part).values() if "notesSlide" in t]
        for notes_part in notes_parts:
            for shape in xml(package, notes_part).iter(f"{P}sp"):
                if placeholder_type(shape) == "body":
                    notes.extend(paragraph_texts(shape))
        slides.append((content, notes))
    return slides


# --- Fixtures --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus() -> dict[Path, tuple[bytes, ParsedDocument]]:
    paths = files(".xlsx") + files(".pptx")
    before = fingerprint(paths)
    results: dict[Path, tuple[bytes, ParsedDocument]] = {}
    failures: dict[str, str] = {}
    for path in paths:
        data = path.read_bytes()
        source_format = SourceFormat.XLSX if path.suffix == ".xlsx" else SourceFormat.PPTX
        try:
            results[path] = (data, parse_document(source_format, data))
        except DocumentParseError as error:
            failures[path.name] = str(error)
    assert failures == {}
    assert fingerprint(paths) == before  # sources are read, never changed
    return results


def by_name(corpus: dict[Path, tuple[bytes, ParsedDocument]], name: str) -> ParsedDocument:
    (doc,) = [doc for path, (_, doc) in corpus.items() if path.name == name]
    return doc


def column(ref: str) -> str:
    match = re.match(r"[A-Z]+", ref)
    assert match is not None
    return match.group()


def table_rows(doc: ParsedDocument) -> list[TextBlock]:
    return [block for block in doc.blocks if block.kind is BlockKind.TABLE_ROW]


# --- Tests -----------------------------------------------------------------------------------


def test_every_workbook_and_deck_parses_without_warnings(
    corpus: dict[Path, tuple[bytes, ParsedDocument]],
) -> None:
    suffixes = [path.suffix for path in corpus]
    assert (suffixes.count(".xlsx"), suffixes.count(".pptx")) == (
        EXPECTED_WORKBOOKS,
        EXPECTED_DECKS,
    )
    assert {path.name: doc.warnings for path, (_, doc) in corpus.items() if doc.warnings} == {}


def test_offsets_are_valid_everywhere(corpus: dict[Path, tuple[bytes, ParsedDocument]]) -> None:
    for _, doc in corpus.values():
        for block in doc.blocks:
            assert doc.canonical_text[block.char_start : block.char_end] == block.text


def test_every_stored_cell_appears_with_its_sheet_and_coordinate(
    corpus: dict[Path, tuple[bytes, ParsedDocument]],
) -> None:
    for path, (data, doc) in corpus.items():
        if path.suffix != ".xlsx":
            continue
        expected = expected_sheets(zipfile.ZipFile(io.BytesIO(data)))
        headings = [b.text for b in doc.blocks if b.kind is BlockKind.HEADING]
        assert headings == [name for name, _ in expected], path.name
        for name, cells in expected:
            parsed = {
                cell.ref: cell.text
                for row in table_rows(doc)
                if row.locator.sheet == name
                for cell in row.cells
                if cell.text
            }
            assert parsed.keys() == cells.keys(), (path.name, name)
            for ref, stored in cells.items():
                assert same_value(parsed[ref], stored), (path.name, name, ref)


def test_bold_header_rows_on_data_sheets_and_none_on_about_sheets(
    corpus: dict[Path, tuple[bytes, ParsedDocument]],
) -> None:
    data_sheets = about_sheets = 0
    for path, (_, doc) in corpus.items():
        if path.suffix != ".xlsx":
            continue
        sheets = list(dict.fromkeys(row.locator.sheet for row in table_rows(doc)))
        assert len(sheets) == 2 and sheets[1] == "About", path.name
        data_rows = [row for row in table_rows(doc) if row.locator.sheet == sheets[0]]
        about_rows = [row for row in table_rows(doc) if row.locator.sheet == "About"]
        assert [row.is_header_row for row in data_rows] == [True] + [False] * (len(data_rows) - 1)
        header_texts = {column(cell.ref): cell.text for cell in data_rows[0].cells if cell.ref}
        for row in data_rows[1:]:
            for cell in row.cells:
                assert cell.ref is not None
                assert cell.header == (header_texts.get(column(cell.ref)) or None)
        assert not any(row.is_header_row for row in about_rows)
        assert all(cell.header is None for row in about_rows for cell in row.cells)
        assert [row.cells[0].text for row in about_rows] == [
            "Document ID",
            "Title",
            "Version",
            "Effective",
            "Owner",
            "Note",
        ]
        data_sheets += 1
        about_sheets += 1
    assert (data_sheets, about_sheets) == (EXPECTED_WORKBOOKS, EXPECTED_WORKBOOKS)


def test_workbook_spot_checks(corpus: dict[Path, tuple[bytes, ParsedDocument]]) -> None:
    approval = table_rows(by_name(corpus, "Approval Authority Matrix.xlsx"))[0]
    assert approval.text == "Claim amount | Final determination approver | Additional review"
    assert approval.locator.cell_range == "A1:C1"

    staffing = by_name(corpus, "Disputes Staffing and Queue Model 2026.xlsx")
    c3 = next(cell for row in table_rows(staffing) for cell in row.cells if cell.ref == "C3")
    assert (c3.text, c3.header) == ("6.5", "Claims per FTE per day")

    escalation = by_name(corpus, "Disputes Escalation Matrix (v3).xlsx")
    effective = next(row for row in table_rows(escalation) if row.cells[0].text == "Effective")
    assert effective.text == "Effective | 2021-09-01"
    assert (effective.locator.sheet, effective.locator.cell_range) == ("About", "A4:B4")
    version = next(row for row in table_rows(escalation) if row.cells[0].text == "Version")
    assert version.text == "Version | 3"
    assert escalation.title is None  # no title in the document properties; nothing invented


def test_slides_titles_body_and_notes_match_the_slide_xml(
    corpus: dict[Path, tuple[bytes, ParsedDocument]],
) -> None:
    slide_total = slides_with_notes = 0
    for path, (data, doc) in corpus.items():
        if path.suffix != ".pptx":
            continue
        expected = expected_slides(zipfile.ZipFile(io.BytesIO(data)))
        for number, (content, notes) in enumerate(expected, start=1):
            blocks = [b for b in doc.blocks if b.locator.slide == number]
            parsed_content = [
                (b.kind.value, b.text) for b in blocks if b.kind is not BlockKind.SPEAKER_NOTES
            ]
            parsed_notes = [b.text for b in blocks if b.kind is BlockKind.SPEAKER_NOTES]
            assert parsed_content == content, (path.name, number)
            assert parsed_notes == notes, (path.name, number)
            assert content[0][0] == "heading", (path.name, number)
            slides_with_notes += bool(notes)
        assert max(b.locator.slide or 0 for b in doc.blocks) == len(expected)
        assert all(b.locator.slide for b in doc.blocks)
        slide_total += len(expected)
    assert (slide_total, slides_with_notes) == (EXPECTED_SLIDES, EXPECTED_SLIDES)


def test_deck_spot_checks(corpus: dict[Path, tuple[bytes, ParsedDocument]]) -> None:
    deck = by_name(corpus, "TRN-07 2025 Annual Refresher- What Changed.pptx")
    titles = {b.locator.slide: b.text for b in deck.blocks if b.kind is BlockKind.HEADING}
    assert titles[1] == "TRN-07 | 2025 Annual Refresher: What Changed"
    assert titles[3] == "What changed in 2025"
    third = [b for b in deck.blocks if b.locator.slide == 3]
    assert [b.text for b in third[1:3]] == [
        "Automatic provisional credit was expanded for low-value debit card and ATM claims",
        "High-value approval routing was reinforced for larger claims",
    ]
    assert {b.locator.section_path for b in third} == {("What changed in 2025",)}
    assert third[-1].kind is BlockKind.SPEAKER_NOTES
    headers = {field.name: field.value for field in deck.headers}
    assert headers["cp:lastModifiedBy"] == "Steve Canny"  # template leftover, kept raw
    assert deck.title is None


def test_no_formula_or_drawing_parts_in_the_corpus(
    corpus: dict[Path, tuple[bytes, ParsedDocument]],
) -> None:
    """Guards the no-warnings expectation: the corpus has nothing the parsers only report."""
    for path, (data, _) in corpus.items():
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        assert not [n for n in names if re.search(r"drawings/|charts/|media/", n)], path.name
        if path.suffix == ".xlsx":
            for name in names:
                if name.startswith("xl/worksheets/"):
                    assert b"<f" not in zipfile.ZipFile(io.BytesIO(data)).read(name), name
