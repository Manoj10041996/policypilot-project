"""Parse every supplied HTML and email file (reference commit 799585d) and check structure.

Expected structure is computed independently from the raw files (regular expressions over the HTML
source; the documented thread separator over the decoded email body) or taken from files inspected
by hand. Evaluation questions are never read. Skipped, with a reason, when the corpus is absent.
"""

import email
import email.policy
import os
import re
from pathlib import Path

import pytest

from app.ingestion.inventory import CORPUS_RELATIVE_PATH, SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument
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

EXPECTED_HTML_FILES = 98
EXPECTED_EMAIL_FILES = 20
HEADING_TAG = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1>", re.IGNORECASE | re.DOTALL)
TAG = re.compile(r"<[^>]+>")
SEPARATOR = re.compile(r"^---[ \t]*\r?\n(?:[ \t]*\r?\n)*From:", re.MULTILINE)


def files(suffix: str) -> list[Path]:
    return sorted(p for p in CORPUS.rglob(f"*{suffix}") if p.is_file())


def snapshot(paths: list[Path]) -> dict[Path, tuple[int, int]]:
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}


@pytest.fixture(scope="module")
def parsed() -> dict[str, ParsedDocument]:
    paths = files(".html") + files(".eml")
    before = snapshot(paths)
    results: dict[str, ParsedDocument] = {}
    failures: dict[str, str] = {}
    for path in paths:
        source_format = SourceFormat.HTML if path.suffix == ".html" else SourceFormat.EML
        try:
            results[path.relative_to(CORPUS).as_posix()] = parse_document(
                source_format, path.read_bytes()
            )
        except DocumentParseError as error:
            failures[path.relative_to(CORPUS).as_posix()] = str(error)
    assert failures == {}
    assert snapshot(paths) == before  # sources untouched
    return results


def test_every_html_and_email_file_parses(parsed: dict[str, ParsedDocument]) -> None:
    kinds = [doc.source_format for doc in parsed.values()]
    assert kinds.count(SourceFormat.HTML) == EXPECTED_HTML_FILES
    assert kinds.count(SourceFormat.EML) == EXPECTED_EMAIL_FILES


def test_html_headings_match_the_source_tags(parsed: dict[str, ParsedDocument]) -> None:
    for path in files(".html"):
        raw = path.read_text("utf-8")
        expected = [
            int(level)
            for level, inner in HEADING_TAG.findall(raw.split("<body", 1)[1])
            if TAG.sub("", inner).strip()
        ]
        doc = parsed[path.relative_to(CORPUS).as_posix()]
        actual = [b.heading_level for b in doc.blocks if b.kind is BlockKind.HEADING]
        assert actual == expected, path.name


def test_email_message_counts_match_the_separators(parsed: dict[str, ParsedDocument]) -> None:
    for path in files(".eml"):
        message = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
        payload = message.get_payload(decode=True)
        assert isinstance(payload, bytes)
        body = payload.decode(message.get_content_charset() or "us-ascii")
        doc = parsed[path.relative_to(CORPUS).as_posix()]
        assert len(doc.messages) == len(SEPARATOR.findall(body)) + 1, path.name
        assert doc.canonical_text == body, path.name
        for m in doc.messages:
            assert [h.name for h in m.headers][:1] == ["From"], path.name
            assert "Date" in {h.name for h in m.headers}, path.name


def test_table_cells_point_to_their_column_headers(parsed: dict[str, ParsedDocument]) -> None:
    tables = 0
    for doc in parsed.values():
        rows = [b for b in doc.blocks if b.kind is BlockKind.TABLE_ROW]
        for table in sorted({r.locator.table_index for r in rows}, key=lambda i: i or 0):
            table_rows = [r for r in rows if r.locator.table_index == table]
            header, *data = table_rows
            assert header.is_header_row
            names = [cell.text for cell in header.cells]
            for row in data:
                assert not row.is_header_row
                assert [cell.header for cell in row.cells] == names
            tables += 1
    assert tables == 68  # <table> elements counted in the HTML source during planning


def test_known_wiki_page_structure(parsed: dict[str, ParsedDocument]) -> None:
    doc = parsed["wiki/OpsWiki/calculating-business-days.html"]
    assert doc.title == "Calculating business days - OpsWiki - Harborline"
    by_text = {b.text: b for b in doc.blocks}
    assert by_text["WI-011 — Calculating business days"].heading_level == 1
    step = by_text["3. Count business days in ClaimTrack 2.0"]
    assert step.heading_level == 3
    assert step.locator.section_path == (
        "WI-011 — Calculating business days",
        "Procedure",
        "3. Count business days in ClaimTrack 2.0",
    )
    sign_in = by_text["Sign in to ClaimTrack 2.0."]
    assert (sign_in.kind, sign_in.list_depth, sign_in.list_ordinal) == (BlockKind.LIST_ITEM, 1, 1)
    assert any(
        b.text.startswith("Type: Work instruction\nSystem: OpsWiki\nVersion: 2") for b in doc.blocks
    )
    assert doc.blocks[-1].text == "Page ID 401932 · Space: CPSDISPUTES"


def test_known_email_thread_structure(parsed: dict[str, ParsedDocument]) -> None:
    (key,) = [k for k in parsed if k.startswith("email/2018-07/EML-001")]
    doc = parsed[key]
    assert len(doc.messages) == 4
    first = {h.name: h.value for h in doc.messages[0].headers}
    assert first["From"] == "Tasha Morrow"
    assert first["Date"] == "Mon, Jul 9, 2018 4:18 PM"
    assert {h.name: h.value for h in doc.headers}["Date"] == "Mon, 09 Jul 2018 04:18:00 -0000"
    assert {h.name: h.value for h in doc.messages[1].headers}["From"] == "Gregory Hale"


def test_offsets_are_valid_for_every_block(parsed: dict[str, ParsedDocument]) -> None:
    for name, doc in parsed.items():
        length = len(doc.canonical_text)
        for b in doc.blocks:
            assert 0 <= b.char_start < b.char_end <= length, name
            assert doc.canonical_text[b.char_start : b.char_end] == b.text, name
