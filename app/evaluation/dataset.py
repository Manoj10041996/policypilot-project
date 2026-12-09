"""Load the public evaluation questions, keeping what the application may see apart from gold.

``QuestionInput`` is everything an application (or an embedding request) may receive: the question
text and its ``as_of`` date. ``GoldRecord`` holds only what retrieval scoring needs: the question
type, the expected citations and the ``requires`` tags. Reference answers, ``reg_refs``,
difficulty and notes are deliberately never loaded by this module.
"""

import hashlib
import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class DatasetError(Exception):
    """The evaluation question file is missing or malformed."""


@dataclass(frozen=True)
class QuestionInput:
    id: str
    question: str
    as_of: str


class GoldCitation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    doc_id: NonEmpty
    version: Annotated[int, Field(ge=1, strict=True)]
    quote: str


class GoldRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    qtype: str
    citations: tuple[GoldCitation, ...]
    requires: tuple[str, ...]


class _Row(BaseModel):
    """One JSONL row; unknown fields (answer, notes, reg_refs, ...) are dropped on purpose."""

    model_config = ConfigDict(extra="ignore")

    id: NonEmpty
    qtype: NonEmpty
    question: NonEmpty
    as_of: Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    citations: tuple[GoldCitation, ...] = ()
    requires: tuple[str, ...] = ()


@dataclass(frozen=True)
class Dataset:
    inputs: tuple[QuestionInput, ...]
    gold: dict[str, GoldRecord]
    sha256: str  # of the exact bytes of the full question file

    def restrict(self, ids: Collection[str]) -> "Dataset":
        unknown = set(ids) - set(self.gold)
        if unknown:
            raise DatasetError(f"unknown question ids: {sorted(unknown)[:3]}")
        keep = set(ids)
        inputs = tuple(i for i in self.inputs if i.id in keep)
        return Dataset(inputs, {i.id: self.gold[i.id] for i in inputs}, self.sha256)


def load_dataset(path: Path) -> Dataset:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise DatasetError(f"cannot read {path.name}: {error.strerror}") from error
    inputs: list[QuestionInput] = []
    gold: dict[str, GoldRecord] = {}
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = _Row.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as error:
            raise DatasetError(f"{path.name} line {number}: {_short(error)}") from error
        if row.id in gold:
            raise DatasetError(f"{path.name} line {number}: duplicate id {row.id!r}")
        inputs.append(QuestionInput(row.id, row.question, row.as_of))
        gold[row.id] = GoldRecord(
            id=row.id, qtype=row.qtype, citations=row.citations, requires=row.requires
        )
    if not inputs:
        raise DatasetError(f"{path.name} holds no questions")
    return Dataset(tuple(inputs), gold, hashlib.sha256(raw).hexdigest())


def _short(error: Exception) -> str:
    return str(error).splitlines()[0][:120]
