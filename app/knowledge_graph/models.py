"""Shared types for lineage and regulation links (Task 18).

A ``GraphLink`` is one piece of evidence: a (source version, relation, target) triple with the
exact quote, its offsets in the source version's canonical text, and that text's SHA-256. It never
carries a validity interval, a status or an eligibility flag — lineage history is independent of
document and rule eligibility (CLAUDE.md section 4; see ``app.lifecycle``). ``verify_link``
re-checks a link against the document it claims to come from before it is ever trusted, so stale
evidence from a changed catalog is caught rather than silently written to the graph.
"""

import hashlib
from enum import StrEnum
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ingestion.models import QUOTABLE, ParsedDocument


class Relation(StrEnum):
    """Edge kinds this task builds. ``RETIRED_BY`` and ``CHANGES_RULE`` need release events and
    belong to the releases task (architecture diagram; ``docs/DEVELOPMENT_STATUS.md`` pending work).
    """

    REPLACES = "REPLACES"
    SUPERSEDES = "SUPERSEDES"
    CITES_REGULATION = "CITES_REGULATION"


class TargetKind(StrEnum):
    DOCUMENT = "document"
    VERSION = "version"
    REGULATION_SECTION = "regulation_section"
    REGULATION_PART = "regulation_part"


class UnresolvedReason(StrEnum):
    """Why a candidate reference did not become a link. Never silently downgraded to a weaker,
    resolved link (user requirement 4): each stays its own reported reason.
    """

    NOT_QUOTABLE = "not_quotable"  # recognized_only OCR text; CLAUDE.md section 2, D57
    UNPARSED_VALUE = "unparsed_value"
    SELF_REFERENCE = "self_reference"
    TARGET_DOCUMENT_NOT_IN_CATALOG = "target_document_not_in_catalog"
    TARGET_VERSION_NOT_IN_CATALOG = "target_version_not_in_catalog"
    UNKNOWN_REGULATION_SECTION = "unknown_regulation_section"


_Frozen: Final = ConfigDict(frozen=True, extra="forbid")


class GraphLink(BaseModel):
    """One lineage or regulation edge, with the exact evidence it was read from."""

    model_config = _Frozen

    source_key: str
    relation: Relation
    target_kind: TargetKind
    target_key: str  # "DOC@vN" (VERSION), "DOC" (DOCUMENT), "reg-e:1005.11" or "reg-e:1005"
    target_doc_id: str | None = None  # set for DOCUMENT/VERSION targets
    target_version: int | None = None  # set for VERSION targets only
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int
    canonical_sha256: str
    claim_id: str

    @model_validator(mode="after")
    def _check_span(self) -> Self:
        if self.end - self.start != len(self.quote):
            raise ValueError("end - start must equal the length of quote")
        has_version = self.target_version is not None
        if (self.target_kind is TargetKind.VERSION) != has_version:
            raise ValueError("target_version is required for VERSION targets and only for them")
        return self


class UnresolvedLink(BaseModel):
    """A candidate reference that could not become a link, with its reason and evidence."""

    model_config = _Frozen

    source_key: str
    reason: UnresolvedReason
    requested_target: str | None
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int


def make_claim_id(
    source_key: str, relation: Relation, target_key: str, quote: str, start: int
) -> str:
    """A deterministic id for one claim: same inputs, same id, every time (no randomness)."""
    payload = "\x1f".join((source_key, relation.value, target_key, str(start), quote))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_link(link: GraphLink, document: ParsedDocument) -> None:
    """Re-check a link's evidence against the document it claims to come from.

    Raises ``ValueError`` (naming what failed, never silently) if the canonical text has changed
    since the link was built, the quote no longer sits at its offsets, or the span is no longer
    quotable (D57: a chunk's weakest eligibility can change what may be cited).
    """
    actual_sha256 = hashlib.sha256(document.canonical_text.encode("utf-8")).hexdigest()
    if actual_sha256 != link.canonical_sha256:
        raise ValueError(f"canonical text hash mismatch for {link.source_key}: {link.target_key}")
    if not 0 <= link.start < link.end <= len(document.canonical_text):
        raise ValueError(f"quote span out of range for {link.source_key}: {link.target_key}")
    if document.canonical_text[link.start : link.end] != link.quote:
        raise ValueError(f"quote mismatch for {link.source_key}: {link.target_key}")
    if document.quotable_block(link.start, link.end) is None:
        raise ValueError(f"quote is not quotable evidence for {link.source_key}: {link.target_key}")


__all__ = [
    "QUOTABLE",
    "GraphLink",
    "Relation",
    "TargetKind",
    "UnresolvedLink",
    "UnresolvedReason",
    "make_claim_id",
    "verify_link",
]
