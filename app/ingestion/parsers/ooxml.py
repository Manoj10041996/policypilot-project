"""Shared steps for Office Open XML packages (XLSX, PPTX; later DOCX).

Before a third-party library opens a package, the inventory's structural check runs on the same
bytes, so non-ZIP, encrypted, damaged or oversized packages fail with a clear reason. Core document
properties are read directly from the package XML, exactly as written: the libraries fill in
defaults (openpyxl reports the creator "openpyxl" for files that name none), which would invent
metadata. The properties are generator output, never evidence of a policy's effective date.
"""

import io
import posixpath
import zipfile
from typing import Final
from xml.etree import ElementTree

from app.ingestion.inventory import SourceFormat, check_structure
from app.ingestion.models import HeaderField
from app.ingestion.parsers.base import DocumentParseError

PACKAGE_RELS: Final = "_rels/.rels"
CORE_PROPERTIES_TYPE: Final = (
    "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties"
)
RELATIONSHIP_TAG: Final = "{http://schemas.openxmlformats.org/package/2006/relationships}"
PREFIXES: Final = {
    "http://purl.org/dc/elements/1.1/": "dc",
    "http://purl.org/dc/terms/": "dcterms",
    "http://schemas.openxmlformats.org/package/2006/metadata/core-properties": "cp",
}


def check_package(source_format: SourceFormat, data: bytes) -> None:
    """Raise ``DocumentParseError`` unless ``data`` is a structurally valid package."""
    reason = check_structure(source_format, data)
    if reason is not None:
        raise DocumentParseError(source_format, reason)


def load_error(source_format: SourceFormat, error: Exception) -> DocumentParseError:
    """The library could not open a structurally valid package; name only the error type."""
    return DocumentParseError(source_format, f"could not be opened ({type(error).__name__})")


def _qualified(tag: str) -> str:
    namespace, _, local = tag[1:].partition("}") if tag.startswith("{") else ("", "", tag)
    prefix = PREFIXES.get(namespace)
    return f"{prefix}:{local}" if prefix else local


def core_properties(data: bytes) -> tuple[tuple[HeaderField, ...], tuple[str, ...]]:
    """Non-empty core properties as written, in file order, plus any warning.

    Assumes ``check_package`` has passed. A missing properties part gives no fields; an unreadable
    one gives a warning, because the document text itself is still usable.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        names = set(package.namelist())
        if PACKAGE_RELS not in names:
            return (), ()
        try:
            relationships = ElementTree.fromstring(package.read(PACKAGE_RELS))
            target = next(
                (
                    rel.attrib.get("Target", "")
                    for rel in relationships.iter(f"{RELATIONSHIP_TAG}Relationship")
                    if rel.attrib.get("Type") == CORE_PROPERTIES_TYPE
                ),
                None,
            )
            if target is None:
                return (), ()
            part = posixpath.normpath(target.lstrip("/"))
            if part not in names:
                return (), (f"core properties part {part} is missing",)
            root = ElementTree.fromstring(package.read(part))
        except ElementTree.ParseError:
            return (), ("core properties could not be read (malformed XML)",)
    fields = tuple(
        HeaderField(name=_qualified(element.tag), value=(element.text or "").strip())
        for element in root
        if (element.text or "").strip()
    )
    return fields, ()


def title_from(headers: tuple[HeaderField, ...]) -> str | None:
    return next((field.value for field in headers if field.name == "dc:title"), None)
