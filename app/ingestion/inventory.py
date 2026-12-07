"""Source inventory: discover corpus files, check their structure, reconcile them with the registry.

This module only reads. Every file is opened in binary read mode, the registry in text read mode,
and nothing is written, moved or normalised. Line endings are never touched before hashing.

*Structural validation is not parsing.* A file is ``structurally_valid`` when its container looks
sound for its format (PDF header and trailer marker, an intact Office Open XML ZIP package with its
main part, UTF-8 HTML with an ``<html>`` element, an email with ``From`` and ``Date`` headers and no
parse defects). Whether text can actually be extracted (for example from a scanned PDF) is decided
later by the format-specific parsers.

Identity is out of scope here: the relative path is a locator, the SHA-256 identifies content, and
registry rows are joined by exact path only. Registry values are kept as raw strings; deciding which
document, version, status or date is correct belongs to metadata reconciliation. Duplicate registry
paths and identical-content files are reported, never merged or resolved.
"""

import csv
import email.policy
import hashlib
import io
import os
import re
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from email.parser import BytesParser
from enum import StrEnum
from pathlib import Path
from typing import Final, assert_never

from pydantic import BaseModel, ConfigDict, computed_field

CORPUS_RELATIVE_PATH: Final = Path("data/corpus")
REGISTRY_RELATIVE_PATH: Final = Path("data/registry/dms_export.csv")
REGISTRY_COLUMNS: Final = (
    "path",
    "source_system",
    "doc_id",
    "title",
    "version",
    "status",
    "effective_date",
    "owner",
    "last_modified",
)

# Office Open XML packages are ZIP archives; a large declared size is refused before decompression.
DEFAULT_MAX_UNCOMPRESSED_BYTES: Final = 256 * 1024 * 1024
PDF_SEARCH_WINDOW: Final = 1024  # bytes searched for the header (start) and %%EOF (end)
HTML_ELEMENT: Final = re.compile(r"<html[\s>]", re.IGNORECASE)
REQUIRED_EMAIL_HEADERS: Final = ("From", "Date")


class SourceFormat(StrEnum):
    """The six supplied document formats, named by their lower-case file extension."""

    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    EML = "eml"
    XLSX = "xlsx"
    PPTX = "pptx"


OOXML_MAIN_PARTS: Final = {
    SourceFormat.DOCX: "word/document.xml",
    SourceFormat.XLSX: "xl/workbook.xml",
    SourceFormat.PPTX: "ppt/presentation.xml",
}


class FileStatus(StrEnum):
    STRUCTURALLY_VALID = "structurally_valid"
    EMPTY = "empty"
    UNSUPPORTED_FORMAT = "unsupported_format"
    INVALID_STRUCTURE = "invalid_structure"
    IO_ERROR = "io_error"
    REFUSED_LINK = "refused_link"
    NOT_REGULAR_FILE = "not_regular_file"


class InventoryInputError(Exception):
    """The corpus or registry cannot be used as input."""


class CorpusNotFoundError(InventoryInputError):
    """The corpus directory does not exist or is not a directory."""


class RegistryFormatError(InventoryInputError):
    """The registry CSV does not have the documented shape."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RegistryRecord(_Frozen):
    """One registry row, values exactly as supplied (blank stays blank)."""

    row_number: int  # 1 = first data row after the header
    path: str
    source_system: str
    doc_id: str
    title: str
    version: str
    status: str
    effective_date: str
    owner: str
    last_modified: str


class InventoryEntry(_Frozen):
    path: str  # POSIX path relative to the corpus root: a locator, not an identity
    system: str | None  # top-level corpus folder; None for a file directly in the root
    source_format: SourceFormat | None  # from the extension; None when unsupported
    size_bytes: int | None  # None when the file could not be read
    sha256: str | None  # of the original bytes; None when the file could not be read
    status: FileStatus
    reason: str | None  # why the status is not structurally_valid
    registry_rows: tuple[int, ...]  # registry rows whose path equals this path


class RegistryPathRows(_Frozen):
    path: str
    registry_rows: tuple[int, ...]


class ContentGroup(_Frozen):
    sha256: str
    paths: tuple[str, ...]


class InventoryReport(_Frozen):
    corpus_root: str
    registry_path: str
    file_count: int
    registry_row_count: int
    files_by_system: dict[str, int]
    files_by_format: dict[str, int]
    files_by_status: dict[str, int]
    registry_source_systems_by_folder: dict[str, dict[str, int]]
    problem_files: tuple[InventoryEntry, ...]
    unregistered_files: tuple[str, ...]
    missing_registry_paths: tuple[RegistryPathRows, ...]
    files_without_system: tuple[str, ...]
    duplicate_registry_paths: tuple[RegistryPathRows, ...]  # reported, not fatal
    identical_content_groups: tuple[ContentGroup, ...]  # reported, not fatal
    entries: tuple[InventoryEntry, ...]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        """Every file is structurally valid and every file and registry path reconciles."""
        return not (
            self.problem_files
            or self.unregistered_files
            or self.missing_registry_paths
            or self.files_without_system
        )


# --- Structural checks ---------------------------------------------------------------------------


def check_structure(
    source_format: SourceFormat,
    data: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> str | None:
    """Return ``None`` if ``data`` is structurally valid for its format, else the reason."""
    match source_format:
        case SourceFormat.PDF:
            return _check_pdf(data)
        case SourceFormat.DOCX | SourceFormat.XLSX | SourceFormat.PPTX:
            return _check_ooxml(data, OOXML_MAIN_PARTS[source_format], max_uncompressed_bytes)
        case SourceFormat.HTML:
            return _check_html(data)
        case SourceFormat.EML:
            return _check_eml(data)
        case _:
            assert_never(source_format)


def _check_pdf(data: bytes) -> str | None:
    if data.find(b"%PDF-", 0, PDF_SEARCH_WINDOW) == -1:
        return f"missing %PDF- header in the first {PDF_SEARCH_WINDOW} bytes"
    if b"%%EOF" not in data[-PDF_SEARCH_WINDOW:]:
        return f"missing %%EOF marker in the last {PDF_SEARCH_WINDOW} bytes"
    return None


def _check_ooxml(data: bytes, main_part: str, max_uncompressed_bytes: int) -> str | None:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return "not a ZIP container (Office Open XML files are ZIP packages)"
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            names = {member.filename for member in members}
            if "[Content_Types].xml" not in names:
                return "missing [Content_Types].xml part"
            if main_part not in names:
                return f"missing main part {main_part} (another format with this extension?)"
            declared = sum(member.file_size for member in members)
            if declared > max_uncompressed_bytes:
                return (
                    f"declares {declared} uncompressed bytes, above the "
                    f"{max_uncompressed_bytes}-byte limit"
                )
            if any(member.flag_bits & 0x1 for member in members):
                return "contains an encrypted ZIP member"
            damaged = archive.testzip()  # decompresses each member and checks its CRC-32
            if damaged is not None:
                return f"ZIP member {damaged} is damaged (CRC or decompression failure)"
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        NotImplementedError,
        RuntimeError,
        EOFError,
        OSError,
        ValueError,
        zlib.error,
    ) as error:
        return f"unreadable ZIP container ({type(error).__name__})"
    return None


def _check_html(data: bytes) -> str | None:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        return f"not valid UTF-8 (first bad byte at offset {error.start})"
    if HTML_ELEMENT.search(text) is None:
        return "no <html> element found"
    return None


def _check_eml(data: bytes) -> str | None:
    try:
        message = BytesParser(policy=email.policy.default).parsebytes(data)
        for name in REQUIRED_EMAIL_HEADERS:
            if message[name] is None:
                return f"missing {name} header"
        defects = {type(defect).__name__ for part in message.walk() for defect in part.defects}
        for name in REQUIRED_EMAIL_HEADERS:
            defects.update(type(defect).__name__ for defect in message[name].defects)
    except (ValueError, TypeError, LookupError) as error:
        return f"email could not be parsed ({type(error).__name__})"
    if defects:
        return f"email parse defect(s): {', '.join(sorted(defects))}"
    return None


# --- Registry ------------------------------------------------------------------------------------


def load_registry(registry_path: Path) -> tuple[RegistryRecord, ...]:
    """Read the registry CSV strictly, keeping every value exactly as supplied."""
    records: list[RegistryRecord] = []
    try:
        with registry_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if header is None or tuple(header) != REGISTRY_COLUMNS:
                raise RegistryFormatError(
                    f"registry header must be {','.join(REGISTRY_COLUMNS)}; found "
                    f"{','.join(header or [])!r}"
                )
            for row_number, row in enumerate(reader, start=1):
                if len(row) != len(REGISTRY_COLUMNS):
                    raise RegistryFormatError(
                        f"registry row {row_number} has {len(row)} fields; expected "
                        f"{len(REGISTRY_COLUMNS)}"
                    )
                values = dict(zip(REGISTRY_COLUMNS, row, strict=True))
                records.append(RegistryRecord.model_validate({"row_number": row_number, **values}))
    except OSError as error:
        raise InventoryInputError(
            f"registry file cannot be read: {registry_path} ({type(error).__name__})"
        ) from None
    except UnicodeDecodeError:
        raise RegistryFormatError(f"registry is not valid UTF-8: {registry_path}") from None
    except csv.Error as error:
        raise RegistryFormatError(f"registry is not valid CSV: {error}") from None
    return tuple(records)


# --- Discovery and inventory ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Found:
    relative: str
    path: Path
    refusal: FileStatus | None = None
    reason: str | None = None


def _discover(corpus_root: Path) -> list[_Found]:
    """Every entry below ``corpus_root``, without following links, sorted by relative path."""
    found: list[_Found] = []
    pending = [corpus_root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as iterator:
                items = list(iterator)
        except OSError as error:
            relative = directory.relative_to(corpus_root).as_posix()
            found.append(
                _Found(relative, directory, FileStatus.IO_ERROR, f"{type(error).__name__}")
            )
            continue
        for item in items:
            path = Path(item.path)
            relative = path.relative_to(corpus_root).as_posix()
            if item.is_symlink() or item.is_junction():
                found.append(_Found(relative, path, FileStatus.REFUSED_LINK, "link not followed"))
            elif item.is_dir(follow_symlinks=False):
                pending.append(path)
            elif item.is_file(follow_symlinks=False):
                found.append(_Found(relative, path))
            else:
                found.append(
                    _Found(relative, path, FileStatus.NOT_REGULAR_FILE, "not a regular file")
                )
    return sorted(found, key=lambda entry: entry.relative)


def _source_format(path: Path) -> SourceFormat | None:
    try:
        return SourceFormat(path.suffix.lower().removeprefix("."))
    except ValueError:
        return None


def _system(relative: str) -> str | None:
    head, separator, _ = relative.partition("/")
    return head if separator else None


def _inspect(
    found: _Found, registry_rows: tuple[int, ...], max_uncompressed_bytes: int
) -> InventoryEntry:
    source_format = _source_format(found.path)

    def entry(status: FileStatus, reason: str | None, data: bytes | None = None) -> InventoryEntry:
        return InventoryEntry(
            path=found.relative,
            system=_system(found.relative),
            source_format=source_format,
            size_bytes=None if data is None else len(data),
            sha256=None if data is None else hashlib.sha256(data).hexdigest(),
            status=status,
            reason=reason,
            registry_rows=registry_rows,
        )

    if found.refusal is not None:
        return entry(found.refusal, found.reason)
    try:
        data = found.path.read_bytes()
    except OSError as error:
        return entry(FileStatus.IO_ERROR, f"read failed ({type(error).__name__})")
    if source_format is None:
        suffix = found.path.suffix or "(none)"
        supported = ", ".join(member.value for member in SourceFormat)
        return entry(
            FileStatus.UNSUPPORTED_FORMAT, f"extension {suffix} is not one of {supported}", data
        )
    if not data:
        return entry(FileStatus.EMPTY, "file has no bytes", data)
    reason = check_structure(source_format, data, max_uncompressed_bytes=max_uncompressed_bytes)
    if reason is not None:
        return entry(FileStatus.INVALID_STRUCTURE, reason, data)
    return entry(FileStatus.STRUCTURALLY_VALID, None, data)


def _sorted_counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def build_inventory(
    corpus_root: Path,
    registry_path: Path,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> InventoryReport:
    """Inventory every file below ``corpus_root`` and reconcile it with the registry."""
    if not corpus_root.is_dir():
        raise CorpusNotFoundError(f"corpus directory not found: {corpus_root}")
    records = load_registry(registry_path)

    rows_by_path: defaultdict[str, list[int]] = defaultdict(list)
    for record in records:
        rows_by_path[record.path].append(record.row_number)

    entries = tuple(
        _inspect(found, tuple(rows_by_path.get(found.relative, ())), max_uncompressed_bytes)
        for found in _discover(corpus_root)
    )
    discovered = {entry.path for entry in entries}

    paths_by_hash: defaultdict[str, list[str]] = defaultdict(list)
    for entry in entries:
        if entry.sha256 is not None:
            paths_by_hash[entry.sha256].append(entry.path)
    identical = sorted(
        (
            ContentGroup(sha256=digest, paths=tuple(sorted(paths)))
            for digest, paths in paths_by_hash.items()
            if len(paths) > 1
        ),
        key=lambda group: group.paths,
    )

    systems_by_folder: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        folder = _system(record.path)
        if folder is not None:
            systems_by_folder[folder][record.source_system] += 1

    return InventoryReport(
        corpus_root=str(corpus_root),
        registry_path=str(registry_path),
        file_count=len(entries),
        registry_row_count=len(records),
        files_by_system=_sorted_counts(e.system for e in entries if e.system is not None),
        files_by_format=_sorted_counts(
            e.source_format.value for e in entries if e.source_format is not None
        ),
        files_by_status=_sorted_counts(entry.status.value for entry in entries),
        registry_source_systems_by_folder={
            folder: dict(sorted(counts.items()))
            for folder, counts in sorted(systems_by_folder.items())
        },
        problem_files=tuple(e for e in entries if e.status is not FileStatus.STRUCTURALLY_VALID),
        unregistered_files=tuple(entry.path for entry in entries if not entry.registry_rows),
        missing_registry_paths=tuple(
            RegistryPathRows(path=path, registry_rows=tuple(rows))
            for path, rows in sorted(rows_by_path.items())
            if path not in discovered
        ),
        files_without_system=tuple(entry.path for entry in entries if entry.system is None),
        duplicate_registry_paths=tuple(
            RegistryPathRows(path=path, registry_rows=tuple(rows))
            for path, rows in sorted(rows_by_path.items())
            if len(rows) > 1
        ),
        identical_content_groups=tuple(identical),
        entries=entries,
    )


def inventory_reference_root(
    reference_root: Path,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> InventoryReport:
    """Inventory the supplied corpus using the reference repository's documented layout."""
    return build_inventory(
        reference_root / CORPUS_RELATIVE_PATH,
        reference_root / REGISTRY_RELATIVE_PATH,
        max_uncompressed_bytes=max_uncompressed_bytes,
    )
