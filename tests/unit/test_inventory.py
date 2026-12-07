"""Source inventory: discovery, structural checks, registry loading and reconciliation.

All corpora here are synthetic and built in ``tmp_path``; nothing reads the supplied reference data.
"""

import hashlib
import io
import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from app.ingestion.inventory import (
    REGISTRY_COLUMNS,
    CorpusNotFoundError,
    FileStatus,
    InventoryInputError,
    RegistryFormatError,
    SourceFormat,
    build_inventory,
    check_structure,
    load_registry,
)

# --- Synthetic file builders -------------------------------------------------------------------

OOXML_MAIN_PART = {
    SourceFormat.DOCX: "word/document.xml",
    SourceFormat.XLSX: "xl/workbook.xml",
    SourceFormat.PPTX: "ppt/presentation.xml",
}


def make_pdf() -> bytes:
    return b"%PDF-1.7\n1 0 obj\n<< >>\nendobj\ntrailer\n<< >>\n%%EOF\n"


def make_ooxml(
    main_part: str, *, content_types: bool = True, compression: int = zipfile.ZIP_DEFLATED
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        if content_types:
            archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(main_part, "<root>synthetic body text</root>")
    return buffer.getvalue()


def make_html() -> bytes:
    return b"<!DOCTYPE html>\n<html><head><title>t</title></head><body><p>x</p></body></html>\n"


def make_eml(*, sender: bool = True, date: bool = True) -> bytes:
    headers = []
    if sender:
        headers.append("From: Analyst <analyst@example.test>")
    if date:
        headers.append("Date: Mon, 01 Jan 2029 09:00:00 +0000")
    headers.append("Subject: synthetic thread")
    return ("\r\n".join(headers) + "\r\n\r\nSynthetic body.\r\n").encode("ascii")


VALID_BYTES: dict[SourceFormat, Callable[[], bytes]] = {
    SourceFormat.PDF: make_pdf,
    SourceFormat.DOCX: lambda: make_ooxml(OOXML_MAIN_PART[SourceFormat.DOCX]),
    SourceFormat.XLSX: lambda: make_ooxml(OOXML_MAIN_PART[SourceFormat.XLSX]),
    SourceFormat.PPTX: lambda: make_ooxml(OOXML_MAIN_PART[SourceFormat.PPTX]),
    SourceFormat.HTML: make_html,
    SourceFormat.EML: make_eml,
}


def write(root: Path, relative: str, data: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_registry(path: Path, rows: list[dict[str, str]], *, bom: bool = False) -> Path:
    lines = [",".join(REGISTRY_COLUMNS)]
    for row in rows:
        lines.append(",".join(row.get(column, "") for column in REGISTRY_COLUMNS))
    text = "\r\n".join(lines) + "\r\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return path


def registry_row(path: str, **fields: str) -> dict[str, str]:
    return {"path": path, "source_system": "System A", **fields}


# --- Structural checks ---------------------------------------------------------------------------


@pytest.mark.parametrize("source_format", list(SourceFormat))
def test_valid_synthetic_files_pass_structural_checks(source_format: SourceFormat) -> None:
    assert check_structure(source_format, VALID_BYTES[source_format]()) is None


def test_source_formats_are_exactly_the_six_supported_formats() -> None:
    assert {member.value for member in SourceFormat} == {
        "pdf",
        "docx",
        "html",
        "eml",
        "xlsx",
        "pptx",
    }


@pytest.mark.parametrize(
    ("source_format", "data", "reason_fragment"),
    [
        (SourceFormat.PDF, b"PK\x03\x04 not a pdf %%EOF", "%PDF-"),
        (SourceFormat.PDF, b"%PDF-1.7\nbody without trailer\n", "%%EOF"),
        (SourceFormat.DOCX, b"plain text, not a zip archive", "ZIP"),
        # An XLSX workbook saved with a .docx extension: valid zip, wrong main part.
        (SourceFormat.DOCX, make_ooxml("xl/workbook.xml"), "word/document.xml"),
        (SourceFormat.PPTX, make_ooxml("ppt/presentation.xml", content_types=False), "Content"),
        (SourceFormat.HTML, b"<html><body>caf\xe9</body></html>", "UTF-8"),
        (SourceFormat.HTML, b"just some text, no markup", "<html>"),
        (SourceFormat.EML, make_eml(sender=False), "From"),
        (SourceFormat.EML, make_eml(date=False), "Date"),
        (
            SourceFormat.EML,
            b"From: a@example.test\r\nDate: Mon, 01 Jan 2029 09:00:00 +0000\r\n"
            b"Content-Type: multipart/mixed; boundary=XYZ\r\n\r\nno boundary here\r\n",
            "defect",
        ),
    ],
)
def test_structural_problems_are_reported_with_a_reason(
    source_format: SourceFormat, data: bytes, reason_fragment: str
) -> None:
    reason = check_structure(source_format, data)
    assert reason is not None
    assert reason_fragment in reason


def test_zip_member_with_bad_checksum_is_invalid() -> None:
    data = bytearray(make_ooxml("word/document.xml", compression=zipfile.ZIP_STORED))
    offset = data.index(b"synthetic body text")
    data[offset] ^= 0xFF  # corrupt one stored byte so the CRC no longer matches
    reason = check_structure(SourceFormat.DOCX, bytes(data))
    assert reason is not None
    assert "word/document.xml" in reason


def test_zip_declaring_too_much_uncompressed_data_is_rejected_before_decompression() -> None:
    data = make_ooxml("word/document.xml")
    assert check_structure(SourceFormat.DOCX, data) is None
    reason = check_structure(SourceFormat.DOCX, data, max_uncompressed_bytes=10)
    assert reason is not None
    assert "uncompressed" in reason


def test_html_with_utf8_bom_is_accepted() -> None:
    assert check_structure(SourceFormat.HTML, b"\xef\xbb\xbf" + make_html()) is None


# --- Registry loading ----------------------------------------------------------------------------


def test_registry_rows_keep_raw_values_and_number_rows_from_one(tmp_path: Path) -> None:
    registry = write_registry(
        tmp_path / "registry.csv",
        [
            registry_row("a/one.pdf", doc_id="DOC-1", version="2", status="active"),
            registry_row("a/two.pdf"),  # blank doc_id, version and status stay blank
        ],
    )
    records = load_registry(registry)
    assert [record.row_number for record in records] == [1, 2]
    assert records[0].path == "a/one.pdf"
    assert (records[0].doc_id, records[0].version, records[0].status) == ("DOC-1", "2", "active")
    assert (records[1].doc_id, records[1].version, records[1].status) == ("", "", "")


def test_registry_quoted_fields_are_preserved_exactly(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_bytes(
        (
            ",".join(REGISTRY_COLUMNS) + "\r\n" + 'a/x.pdf,"S:\\CPS, Disputes",D-1," Title, v2 ",'
            "1,,,,\r\n"
        ).encode("utf-8")
    )
    (record,) = load_registry(registry)
    assert record.source_system == "S:\\CPS, Disputes"
    assert record.title == " Title, v2 "


def test_registry_with_utf8_bom_is_accepted(tmp_path: Path) -> None:
    registry = write_registry(tmp_path / "registry.csv", [registry_row("a/one.pdf")], bom=True)
    assert load_registry(registry)[0].path == "a/one.pdf"


def test_registry_with_unexpected_header_is_rejected(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text("path,doc_id\r\na/one.pdf,D-1\r\n", encoding="utf-8")
    with pytest.raises(RegistryFormatError, match="header"):
        load_registry(registry)


def test_registry_row_with_wrong_field_count_is_rejected(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text(",".join(REGISTRY_COLUMNS) + "\r\na/one.pdf,only-two\r\n", "utf-8")
    with pytest.raises(RegistryFormatError, match="row 1"):
        load_registry(registry)


def test_missing_registry_is_an_input_error(tmp_path: Path) -> None:
    with pytest.raises(InventoryInputError, match="registry"):
        load_registry(tmp_path / "absent.csv")


# --- Inventory and reconciliation -------------------------------------------------------------


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    write(root, "system-b/Sub Folder/Report v1.PDF", make_pdf())
    write(root, "system-a/notes.docx", VALID_BYTES[SourceFormat.DOCX]())
    write(root, "system-a/page.html", make_html())
    write(root, "system-c/2029-01/thread.eml", make_eml())
    write(root, "system-c/tracker.xlsx", VALID_BYTES[SourceFormat.XLSX]())
    write(root, "system-c/deck.pptx", VALID_BYTES[SourceFormat.PPTX]())
    return root


def registry_for(corpus: Path, tmp_path: Path) -> Path:
    paths = sorted(p.relative_to(corpus).as_posix() for p in corpus.rglob("*") if p.is_file())
    return write_registry(tmp_path / "registry.csv", [registry_row(path) for path in paths])


def test_clean_corpus_is_inventoried_and_reconciled(corpus: Path, tmp_path: Path) -> None:
    report = build_inventory(corpus, registry_for(corpus, tmp_path))

    assert [entry.path for entry in report.entries] == [
        "system-a/notes.docx",
        "system-a/page.html",
        "system-b/Sub Folder/Report v1.PDF",
        "system-c/2029-01/thread.eml",
        "system-c/deck.pptx",
        "system-c/tracker.xlsx",
    ]
    assert report.file_count == 6
    assert report.registry_row_count == 6
    assert report.files_by_system == {"system-a": 2, "system-b": 1, "system-c": 3}
    assert report.files_by_format == {fmt.value: 1 for fmt in SourceFormat}
    assert report.files_by_status == {FileStatus.STRUCTURALLY_VALID.value: 6}
    assert report.problem_files == ()
    assert report.unregistered_files == ()
    assert report.missing_registry_paths == ()
    assert report.files_without_system == ()
    assert report.ok is True


def test_entry_records_locator_system_format_size_and_hash(corpus: Path, tmp_path: Path) -> None:
    report = build_inventory(corpus, registry_for(corpus, tmp_path))
    entry = next(e for e in report.entries if e.path.endswith(".PDF"))
    expected = make_pdf()
    assert entry.system == "system-b"
    assert entry.source_format is SourceFormat.PDF  # extension matching ignores case
    assert entry.size_bytes == len(expected)
    assert entry.sha256 == hashlib.sha256(expected).hexdigest()
    assert entry.status is FileStatus.STRUCTURALLY_VALID
    assert entry.reason is None
    assert entry.registry_rows == (3,)


def test_problem_files_are_listed_with_status_and_reason(corpus: Path, tmp_path: Path) -> None:
    write(corpus, "system-a/empty.pdf", b"")
    write(corpus, "system-a/readme.txt", b"text")
    write(corpus, "system-a/no-extension", b"data")
    write(corpus, "system-b/broken.docx", b"not a zip")
    report = build_inventory(corpus, registry_for(corpus, tmp_path))

    problems = {entry.path: entry for entry in report.problem_files}
    assert {path: entry.status for path, entry in problems.items()} == {
        "system-a/empty.pdf": FileStatus.EMPTY,
        "system-a/no-extension": FileStatus.UNSUPPORTED_FORMAT,
        "system-a/readme.txt": FileStatus.UNSUPPORTED_FORMAT,
        "system-b/broken.docx": FileStatus.INVALID_STRUCTURE,
    }
    assert all(entry.reason for entry in problems.values())
    assert problems["system-a/empty.pdf"].sha256 == hashlib.sha256(b"").hexdigest()
    assert problems["system-a/readme.txt"].source_format is None
    assert report.files_by_status[FileStatus.STRUCTURALLY_VALID.value] == 6
    assert report.ok is False


def test_read_failure_is_reported_as_io_error(
    corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = registry_for(corpus, tmp_path)
    original = Path.read_bytes

    def failing_read_bytes(self: Path) -> bytes:
        if self.name == "page.html":
            raise PermissionError("synthetic permission failure")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", failing_read_bytes)
    report = build_inventory(corpus, registry)
    (problem,) = report.problem_files
    assert problem.path == "system-a/page.html"
    assert problem.status is FileStatus.IO_ERROR
    assert problem.reason is not None and "PermissionError" in problem.reason
    assert problem.sha256 is None


def test_unregistered_files_and_missing_registry_paths_fail_reconciliation(
    corpus: Path, tmp_path: Path
) -> None:
    rows = [registry_row(p) for p in ("system-a/notes.docx", "system-a/gone.pdf")]
    report = build_inventory(corpus, write_registry(tmp_path / "registry.csv", rows))

    assert "system-a/page.html" in report.unregistered_files
    assert len(report.unregistered_files) == 5
    assert [(m.path, m.registry_rows) for m in report.missing_registry_paths] == [
        ("system-a/gone.pdf", (2,))
    ]
    assert report.ok is False


def test_duplicate_registry_paths_are_reported_but_not_fatal(corpus: Path, tmp_path: Path) -> None:
    paths = sorted(p.relative_to(corpus).as_posix() for p in corpus.rglob("*") if p.is_file())
    rows = [registry_row(path) for path in paths]
    rows.append(registry_row("system-c/tracker.xlsx", doc_id="XLS-1", version="2"))
    report = build_inventory(corpus, write_registry(tmp_path / "registry.csv", rows))

    assert [(d.path, d.registry_rows) for d in report.duplicate_registry_paths] == [
        ("system-c/tracker.xlsx", (6, 7))
    ]
    tracker = next(e for e in report.entries if e.path == "system-c/tracker.xlsx")
    assert tracker.registry_rows == (6, 7)
    assert report.registry_row_count == 7
    assert report.ok is True


def test_identical_content_is_grouped_but_not_merged(corpus: Path, tmp_path: Path) -> None:
    write(corpus, "system-b/copy of page.html", make_html())
    report = build_inventory(corpus, registry_for(corpus, tmp_path))

    (group,) = report.identical_content_groups
    assert group.sha256 == hashlib.sha256(make_html()).hexdigest()
    assert group.paths == ("system-a/page.html", "system-b/copy of page.html")
    assert report.file_count == 7  # both copies stay in the inventory
    assert report.ok is True


def test_file_outside_any_system_folder_fails_reconciliation(corpus: Path, tmp_path: Path) -> None:
    write(corpus, "stray.pdf", make_pdf())
    report = build_inventory(corpus, registry_for(corpus, tmp_path))
    assert report.files_without_system == ("stray.pdf",)
    stray = next(e for e in report.entries if e.path == "stray.pdf")
    assert stray.system is None
    assert "(none)" not in report.files_by_system
    assert report.ok is False


def test_registry_source_systems_are_summarised_per_folder(corpus: Path, tmp_path: Path) -> None:
    rows = [
        registry_row("system-a/notes.docx", source_system="Library"),
        registry_row("system-a/page.html", source_system="Library"),
        registry_row("system-b/Sub Folder/Report v1.PDF", source_system="Portal"),
        registry_row("system-c/2029-01/thread.eml", source_system="Mail"),
        registry_row("system-c/deck.pptx", source_system="Drive"),
        registry_row("system-c/tracker.xlsx", source_system="Drive"),
    ]
    report = build_inventory(corpus, write_registry(tmp_path / "registry.csv", rows))
    assert report.registry_source_systems_by_folder == {
        "system-a": {"Library": 2},
        "system-b": {"Portal": 1},
        "system-c": {"Drive": 2, "Mail": 1},
    }


def test_symbolic_links_are_refused_not_followed(corpus: Path, tmp_path: Path) -> None:
    outside = write(tmp_path / "outside", "secret.pdf", make_pdf())
    link = corpus / "system-a" / "linked.pdf"
    try:
        os.symlink(outside, link)
        os.symlink(outside.parent, corpus / "system-a" / "linked-dir", target_is_directory=True)
    except OSError as error:  # Windows without symlink privilege
        pytest.skip(f"cannot create symbolic links here: {type(error).__name__}")
    report = build_inventory(corpus, registry_for(corpus, tmp_path))

    refused = {e.path: e for e in report.entries if e.status is FileStatus.REFUSED_LINK}
    assert set(refused) == {"system-a/linked.pdf", "system-a/linked-dir"}
    assert all(e.sha256 is None for e in refused.values())
    assert not any("secret.pdf" in e.path for e in report.entries)
    assert report.ok is False


def test_inventory_does_not_modify_or_add_files(corpus: Path, tmp_path: Path) -> None:
    registry = registry_for(corpus, tmp_path)

    def snapshot() -> dict[Path, tuple[bytes, int]]:
        return {
            p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()
        }

    before = snapshot()
    build_inventory(corpus, registry)
    assert snapshot() == before


def test_missing_corpus_root_is_an_input_error(tmp_path: Path) -> None:
    registry = write_registry(tmp_path / "registry.csv", [])
    with pytest.raises(CorpusNotFoundError):
        build_inventory(tmp_path / "absent", registry)
    assert issubclass(CorpusNotFoundError, InventoryInputError)


def test_inventory_is_deterministic(corpus: Path, tmp_path: Path) -> None:
    registry = registry_for(corpus, tmp_path)
    assert build_inventory(corpus, registry) == build_inventory(corpus, registry)
