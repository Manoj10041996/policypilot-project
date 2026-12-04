"""Answer, evidence and refusal contracts.

Schema validation checks form and internal consistency only. It does not check that a cited
document version exists, that a quote appears verbatim in it, that the version was operative on
``as_of``, or that the evidence supports the claim; evidence verification does that later.

Document citations and tool evidence are separate types, so a SQL or calculator result can never
be presented as a document citation. Tool evidence is a small closed record with a bounded
summary, not an arbitrary payload, to limit the case data an answer can carry.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from app.core.dates import AsOfSource
from app.schemas.common import CaseId, DocId, IsoDate, NonBlankText, RegRef, Version


class RefusalReason(StrEnum):
    NOT_COVERED = "not_covered"  # the documents and regulations do not cover the question
    MISSING_EVIDENCE = "missing_evidence"  # required evidence (for example a notice date) is absent
    UNRESOLVED_CONFLICT = "unresolved_conflict"  # sources disagree and precedence is not supported
    OUT_OF_SCOPE = "out_of_scope"  # for example an automated case decision or credit posting


class ToolName(StrEnum):
    CASE_DATABASE = "case_database"
    DEADLINE_CALCULATOR = "deadline_calculator"
    REGULATION_LOOKUP = "regulation_lookup"


class Citation(BaseModel):
    """A verbatim quote from one stored document version. The quote is never trimmed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: DocId
    version: Version
    quote: NonBlankText


class ToolEvidence(BaseModel):
    """A tool result that supports the answer; never a document citation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: ToolName
    summary: Annotated[NonBlankText, Field(max_length=1000)]
    case_id: CaseId | None = None


class AnswerResponse(BaseModel):
    """An answer or a refusal, with its date, its source and its evidence.

    ``as_of`` and ``as_of_source`` are both null only when the date could not be resolved (a case
    question without a notice date); that is allowed only for a ``missing_evidence`` refusal, so a
    date is never invented to satisfy the schema.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: Annotated[NonBlankText, Field(max_length=8000)]
    as_of: IsoDate | None
    as_of_source: AsOfSource | None
    citations: tuple[Citation, ...] = ()
    tool_evidence: tuple[ToolEvidence, ...] = ()
    reg_refs: tuple[RegRef, ...] = ()
    refused: StrictBool
    refusal_reason: RefusalReason | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if (self.as_of is None) != (self.as_of_source is None):
            raise ValueError("as_of and as_of_source must both be set or both be null")
        if self.refused:
            if self.refusal_reason is None:
                raise ValueError("a refusal requires refusal_reason")
        else:
            if self.refusal_reason is not None:
                raise ValueError("refusal_reason is only allowed when refused is true")
            if self.as_of is None:
                raise ValueError("a substantive answer requires a resolved as_of date")
            if not self.citations and not self.tool_evidence:
                raise ValueError(
                    "a substantive answer requires at least one citation or tool evidence item"
                )
        if self.as_of is None and self.refusal_reason is not RefusalReason.MISSING_EVIDENCE:
            raise ValueError("an unresolved as_of is only allowed for a missing_evidence refusal")
        return self
