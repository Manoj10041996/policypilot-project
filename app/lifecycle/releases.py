"""Read and validate one change release directory. Nothing is written here.

A release is a folder ``release-NN_<date>`` holding ``events.jsonl`` and the payload files it
names. The whole release is checked before any of it is applied: every line's schema, every path,
every payload's SHA-256 and unique event IDs. One bad line rejects the release.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Final, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.ingestion.inventory import SourceFormat
from app.storage.catalog_models import ISO_DATE, SHA256, version_key

EVENTS_FILE: Final = "events.jsonl"
RELEASE_NAME: Final = re.compile(r"^release-(?P<number>[0-9]{2,})_[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class ReleaseError(Exception):
    """The release cannot be used; nothing of it may be applied."""


class ReleaseAction(StrEnum):
    UPSERT = "UPSERT"  # a new or changed document version
    RETIRE = "RETIRE"  # keep for history, no longer in force
    DELETE = "DELETE"  # remove what is at a path


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class VersionRef(_Frozen):
    doc_id: str
    version: int = Field(ge=1, strict=True)

    @model_validator(mode="after")
    def _check(self) -> Self:
        version_key(self.doc_id, self.version)
        return self

    @property
    def key(self) -> str:
        return version_key(self.doc_id, self.version)


def _relative_path(value: str) -> str:
    """A normalised, relative POSIX path: it cannot leave the folder it is resolved against."""
    parts = value.split("/")
    if "\\" in value or ":" in value or any(part in ("", ".", "..") for part in parts):
        raise ValueError("must be a relative path with '/' separators and no '.' or '..' parts")
    return value


def source_format(path: str) -> SourceFormat:
    """The document format named by a path's extension."""
    try:
        return SourceFormat(Path(path).suffix.lower().removeprefix("."))
    except ValueError:
        raise ValueError(f"{Path(path).name} is not a supported document format") from None


class ReleaseEvent(_Frozen):
    event_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    emitted_at: str
    source_system: str = Field(min_length=1)
    action: ReleaseAction
    doc_id: str | None = None
    version: Annotated[int, Field(ge=1, strict=True)] | None = None
    title: str
    effective_from: date
    file: str | None = None
    target_path: str
    sha256: str | None = Field(None, pattern=SHA256)
    supersedes: VersionRef | None = None
    comment: str

    @field_validator("effective_from", mode="before")
    @classmethod
    def _check_date(cls, value: Any) -> Any:
        if not isinstance(value, str) or not ISO_DATE.fullmatch(value):
            raise ValueError("must be a YYYY-MM-DD date")
        return value

    @field_validator("emitted_at")
    @classmethod
    def _check_emitted_at(cls, value: str) -> str:
        if datetime.fromisoformat(value).tzinfo is None:
            raise ValueError("must be an ISO-8601 timestamp with a time zone")
        return value

    @field_validator("target_path")
    @classmethod
    def _check_target(cls, value: str) -> str:
        return _relative_path(value)

    @field_validator("file")
    @classmethod
    def _check_file(cls, value: str | None) -> str | None:
        return None if value is None else _relative_path(value)

    @model_validator(mode="after")
    def _check_action(self) -> Self:
        if (self.doc_id is None) != (self.version is None):
            raise ValueError("doc_id and version go together")
        if self.doc_id is not None and self.version is not None:
            version_key(self.doc_id, self.version)
        if self.action is ReleaseAction.UPSERT:
            if self.doc_id is None or self.file is None or self.sha256 is None:
                raise ValueError("an UPSERT needs doc_id, version, file and sha256")
            source_format(self.target_path)
            if self.supersedes is not None and self.supersedes.key == self.version_key:
                raise ValueError("a version cannot supersede itself")
        else:
            if self.file is not None or self.sha256 is not None or self.supersedes is not None:
                raise ValueError(f"a {self.action.value} carries no file and supersedes nothing")
            if self.action is ReleaseAction.RETIRE and self.doc_id is None:
                raise ValueError("a RETIRE needs doc_id and version")
        return self

    @property
    def version_key(self) -> str | None:
        if self.doc_id is None or self.version is None:
            return None
        return version_key(self.doc_id, self.version)


@dataclass(frozen=True)
class Release:
    number: int
    name: str
    events: tuple[ReleaseEvent, ...]  # in line order
    payloads: Mapping[str, bytes]  # event_id -> the verified bytes of its file
    digest: str  # identity of the event lines and payload hashes


def _payload(directory: Path, event: ReleaseEvent) -> bytes:
    assert event.file is not None
    path = directory / event.file
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("the file leaves the release folder")
    if not path.is_file():
        raise ValueError(f"the file {event.file} is missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != event.sha256:
        raise ValueError(f"SHA-256 of {path.name} does not match the event")
    return data


def _reason(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in item['loc']) or 'event'}: {item['msg']}"
            for item in error.errors(include_url=False, include_input=False)
        )
    return str(error)


def load_release(directory: Path) -> Release:
    """The validated release in ``directory``, or ``ReleaseError``."""
    match = RELEASE_NAME.fullmatch(directory.name)
    number = int(match["number"]) if match else 0
    if number < 1:
        raise ReleaseError(f"{directory.name}: a release folder is named release-NN_YYYY-MM-DD")
    events_path = directory / EVENTS_FILE
    if not events_path.is_file():
        raise ReleaseError(f"{directory.name}: no {EVENTS_FILE}")

    events: list[ReleaseEvent] = []
    payloads: dict[str, bytes] = {}
    seen: set[str] = set()
    for line_number, line in enumerate(events_path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            event = ReleaseEvent.model_validate(json.loads(line))
            if event.event_id in seen:
                raise ValueError(f"event_id {event.event_id} is repeated")
            if event.action is ReleaseAction.UPSERT:
                payloads[event.event_id] = _payload(directory, event)
        except ValueError as error:  # includes JSON and validation errors
            raise ReleaseError(
                f"{directory.name}/{EVENTS_FILE} line {line_number}: {_reason(error)}"
            ) from None
        seen.add(event.event_id)
        events.append(event)
    if not events:
        raise ReleaseError(f"{directory.name}: no events")

    canonical = json.dumps(
        [e.model_dump(mode="json") for e in events], sort_keys=True, separators=(",", ":")
    )
    return Release(
        number=number,
        name=directory.name,
        events=tuple(events),
        payloads=MappingProxyType(payloads),
        digest=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )
