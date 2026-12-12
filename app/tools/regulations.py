"""Dated regulation text from the supplied local snapshot (Phase 5, slice 3).

Two different things bound what can be answered, and both are reported:

- *version effective dates*: a version is in force for ``[version_effective_date,
  next_version_date)``;
- *verified snapshot coverage*: the local data only says what eCFR showed up to the day it was
  generated (``MANIFEST.json``), and eCFR point-in-time history starts on 2017-01-01. A date
  outside that window is unavailable even if a version looks open-ended. The latest text is
  never served in place of an unavailable historical or future version.

Each file is checked against the manifest SHA-256 before use. Results are regulation references
(``reg_ref``), not document citations: this module never produces a ``doc_id``.
"""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

ECFR_HISTORY_START: Final = date(2017, 1, 1)
REGULATION_PARTS: Final = {"reg-e": "1005", "reg-z": "1026", "reg-cc": "229"}
SECTION_PATTERN: Final = re.compile(
    r"\d{3,4}\.\d{1,3}|appendix-[a-z]|supplement-i(?:-1026\.\d{2})?"
)


class UnavailableReason(StrEnum):
    INVALID_REQUEST = "invalid_request"
    SECTION_UNKNOWN = "section_unknown"  # not in the local index
    BEFORE_COVERAGE = "before_coverage"  # before eCFR point-in-time history
    BEYOND_COVERAGE = "beyond_coverage"  # after the local snapshot date
    NO_VERSION = "no_version"  # the section had no version on that date
    INTEGRITY = "integrity"  # the local file is missing or does not match its checksum


class RegulationSourceError(RuntimeError):
    """The local regulation index or manifest is missing or unusable."""


class RegulationEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    regulation: str
    part: str
    section: str
    reg_ref: str
    title: str
    as_of: date
    version_effective_date: date
    next_version_date: date | None
    coverage_from: date
    coverage_through: date | None  # None for a live, date-specific response
    origin: Literal["local_snapshot", "live_ecfr"]
    text: str
    sha256: str
    source_url: str
    locator: str
    removed_flag: bool


@dataclass(frozen=True, slots=True)
class RegulationUnavailable:
    reason: UnavailableReason
    live_reason: str | None = None  # why a live lookup was not used or failed


@dataclass(frozen=True, slots=True)
class _Version:
    title: str
    effective: date
    next_date: date | None
    relative_path: str
    source_url: str
    removed: bool


def reg_ref(regulation: str, section: str) -> str:
    """The citation form, e.g. ``12 CFR 1005.11`` or ``12 CFR Part 1005, Appendix A``."""
    part = REGULATION_PARTS[regulation]
    if section.startswith("appendix-"):
        return f"12 CFR Part {part}, Appendix {section.removeprefix('appendix-').upper()}"
    if section == "supplement-i":
        return f"12 CFR Part {part}, Supplement I"
    if section.startswith("supplement-i-"):
        comment = section.removeprefix("supplement-i-")
        return f"12 CFR Part {part}, Supplement I (comment {comment})"
    return f"12 CFR {section}"


def is_valid_request(regulation: str, section: str) -> bool:
    return regulation in REGULATION_PARTS and SECTION_PATTERN.fullmatch(section) is not None


class LocalRegulations:
    def __init__(self, reference_root: Path) -> None:
        self._real = reference_root / "data" / "real"
        index = self._real / "regulations" / "versions_index.csv"
        try:
            manifest = json.loads((self._real / "MANIFEST.json").read_text(encoding="utf-8"))
            self.coverage_through = datetime.fromisoformat(manifest["generated_utc"]).date()
            self._checksums = {f["path"]: f["sha256"] for f in manifest["files"]}
            with index.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self._versions = self._group(rows)
        except (OSError, ValueError, KeyError, TypeError):
            raise RegulationSourceError("the local regulation index or manifest is unusable") from (
                None
            )

    def _group(self, rows: list[dict[str, str]]) -> dict[tuple[str, str], list[_Version]]:
        allowed = (self._real / "regulations").resolve()
        grouped: dict[tuple[str, str], list[_Version]] = {}
        for row in rows:
            relative = row["file"].replace("\\", "/")
            if not (self._real / relative).resolve().is_relative_to(allowed):
                raise ValueError("an index entry points outside the regulations folder")
            next_date = row["next_version_date"]
            grouped.setdefault((row["regulation"], row["section_id"]), []).append(
                _Version(
                    title=row["title"],
                    effective=date.fromisoformat(row["version_effective_date"]),
                    next_date=date.fromisoformat(next_date) if next_date else None,
                    relative_path=relative,
                    source_url=row["source_url"],
                    removed=row["removed_flag_in_ecfr"] == "True",
                )
            )
        for versions in grouped.values():
            versions.sort(key=lambda v: v.effective)
        return grouped

    def lookup(
        self, regulation: str, section: str, as_of: date
    ) -> RegulationEvidence | RegulationUnavailable:
        """The version of one section in force on ``as_of``, or why there is none."""
        if isinstance(as_of, datetime):
            raise TypeError("as_of must be a calendar date, not a datetime")
        if not is_valid_request(regulation, section):
            return RegulationUnavailable(UnavailableReason.INVALID_REQUEST)
        versions = self._versions.get((regulation, section))
        if not versions:
            return RegulationUnavailable(UnavailableReason.SECTION_UNKNOWN)
        if as_of < ECFR_HISTORY_START:
            return RegulationUnavailable(UnavailableReason.BEFORE_COVERAGE)
        if as_of > self.coverage_through:
            return RegulationUnavailable(UnavailableReason.BEYOND_COVERAGE)
        in_force = [v for v in versions if v.effective <= as_of]
        if not in_force or (in_force[-1].next_date and as_of >= in_force[-1].next_date):
            return RegulationUnavailable(UnavailableReason.NO_VERSION)
        return self._load(regulation, section, as_of, in_force[-1])

    def _load(
        self, regulation: str, section: str, as_of: date, version: _Version
    ) -> RegulationEvidence | RegulationUnavailable:
        path = self._real / version.relative_path
        try:
            content = path.read_bytes()
        except OSError:
            return RegulationUnavailable(UnavailableReason.INTEGRITY)
        digest = hashlib.sha256(content).hexdigest()
        if digest != self._checksums.get(version.relative_path):
            return RegulationUnavailable(UnavailableReason.INTEGRITY)
        return RegulationEvidence(
            regulation=regulation,
            part=REGULATION_PARTS[regulation],
            section=section,
            reg_ref=reg_ref(regulation, section),
            title=version.title,
            as_of=as_of,
            version_effective_date=version.effective,
            next_version_date=version.next_date,
            coverage_from=ECFR_HISTORY_START,
            coverage_through=self.coverage_through,
            origin="local_snapshot",
            text=_body(content.decode("utf-8")),
            sha256=digest,
            source_url=version.source_url,
            locator=version.relative_path,
            removed_flag=version.removed,
        )


def _body(text: str) -> str:
    """The regulation text without the file's metadata front matter."""
    match = re.match(r"---\r?\n.*?\r?\n---\r?\n", text, flags=re.DOTALL)
    return text[match.end() :].lstrip("\r\n") if match else text
