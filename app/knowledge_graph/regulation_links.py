"""Explicit regulation-citation links from canonical text, checked against the supplied index.

Code only, no LLM: a reference becomes a link only when it names a specific regulation section
(e.g. "12 CFR 1005.11(c)", "§1026.13") or a named part ("Regulation E", "12 CFR Part 1005"), and
that section or part is present in ``p1-policypilot/data/real/regulations/versions_index.csv``. An
unknown section is reported unresolved, never linked to its enclosing part instead.
"""

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import ParsedDocument, TextBlock
from app.knowledge_graph.models import (
    QUOTABLE,
    GraphLink,
    Relation,
    TargetKind,
    UnresolvedLink,
    UnresolvedReason,
    make_claim_id,
)

_VALID_REGULATIONS: Final = ("reg-e", "reg-z", "reg-cc")
_NAMED_LETTER_TO_REGULATION: Final = {"E": "reg-e", "Z": "reg-z", "CC": "reg-cc"}

# "Regulation E", "Reg E", "Reg. CC", "REG E" (whole word only: never "Region E" or "Reg
# Expressions").
_NAMED_PART: Final = re.compile(r"\bReg(?:ulation|\.)?\s+(E|Z|CC)\b", re.IGNORECASE)
# "12 CFR 1005.11(c)", "12CFR 1005.18", "12 CFR Part 1005".
_CFR_REFERENCE: Final = re.compile(
    r"\b12\s*CFR\s*(?P<part_word>Part\s+)?(?P<part>\d{3,4})(?!\d)"
    r"(?:\.(?P<section>\d+)(?!\d))?(?:\([a-z0-9]+\))*",
    re.IGNORECASE,
)
# "§1026.13", "§ 229.10".
_SECTION_SIGN: Final = re.compile(r"§\s*(?P<part>\d{3,4})(?!\d)\.(?P<section>\d+)(?!\d)")


class RegulationIndex:
    """The supplied ``versions_index.csv``, reduced to which sections and parts exist."""

    def __init__(
        self, sections: frozenset[tuple[str, str]], parts: frozenset[tuple[str, str]]
    ) -> None:
        self.sections = sections
        self.parts = parts
        regulation_by_part: dict[str, str] = {}
        for regulation, part in parts:
            regulation_by_part.setdefault(part, regulation)
        self._regulation_by_part = regulation_by_part
        part_by_regulation: dict[str, str] = {}
        for regulation, part in parts:
            part_by_regulation.setdefault(regulation, part)
        self._part_by_regulation = part_by_regulation

    @classmethod
    def from_csv(cls, path: Path) -> "RegulationIndex":
        sections: set[tuple[str, str]] = set()
        parts: set[tuple[str, str]] = set()
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                regulation, part, section_id = row["regulation"], row["part"], row["section_id"]
                if regulation not in _VALID_REGULATIONS:
                    raise ValueError(f"unknown regulation {regulation!r} in {path}")
                sections.add((regulation, section_id))
                parts.add((regulation, part))
        return cls(frozenset(sections), frozenset(parts))

    def part_for_regulation(self, regulation: str) -> str | None:
        return self._part_by_regulation.get(regulation)

    def regulation_for_part(self, part: str) -> str | None:
        return self._regulation_by_part.get(part)


class RegulationLinkResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    links: tuple[GraphLink, ...] = ()
    unresolved: tuple[UnresolvedLink, ...] = ()


@dataclass(frozen=True)
class _Reference:
    start: int  # offset within the block's own text
    end: int
    kind: TargetKind
    target_key: str | None  # resolved "regulation:identifier", or None if unresolved
    requested: str | None  # best-effort identity to report when unresolved


def _resolve_section(part: str, section: str, index: RegulationIndex) -> _Reference:
    section_id = f"{part}.{section}"
    regulation = index.regulation_for_part(part)
    requested = f"{regulation}:{section_id}" if regulation else None
    target_key = (
        f"{regulation}:{section_id}"
        if regulation and (regulation, section_id) in index.sections
        else None
    )
    return _Reference(0, 0, TargetKind.REGULATION_SECTION, target_key, requested)


def _resolve_part_by_number(part: str, index: RegulationIndex) -> _Reference:
    regulation = index.regulation_for_part(part)
    target_key = f"{regulation}:{part}" if regulation else None
    requested = f"{regulation}:{part}" if regulation else f"?:{part}"
    return _Reference(0, 0, TargetKind.REGULATION_PART, target_key, requested)


def _resolve_named_part(regulation: str, index: RegulationIndex) -> _Reference:
    part = index.part_for_regulation(regulation)
    target_key = f"{regulation}:{part}" if part else None
    requested = f"{regulation}:{part}" if part else f"{regulation}:?"
    return _Reference(0, 0, TargetKind.REGULATION_PART, target_key, requested)


def _find_in_block(text: str, index: RegulationIndex) -> list[_Reference]:
    found: list[_Reference] = []

    for match in _NAMED_PART.finditer(text):
        regulation = _NAMED_LETTER_TO_REGULATION[match.group(1).upper()]
        ref = _resolve_named_part(regulation, index)
        found.append(
            _Reference(match.start(), match.end(), ref.kind, ref.target_key, ref.requested)
        )

    for match in _CFR_REFERENCE.finditer(text):
        section = match.group("section")
        ref = (
            _resolve_section(match.group("part"), section, index)
            if section is not None
            else _resolve_part_by_number(match.group("part"), index)
        )
        found.append(
            _Reference(match.start(), match.end(), ref.kind, ref.target_key, ref.requested)
        )

    for match in _SECTION_SIGN.finditer(text):
        ref = _resolve_section(match.group("part"), match.group("section"), index)
        found.append(
            _Reference(match.start(), match.end(), ref.kind, ref.target_key, ref.requested)
        )

    found.sort(key=lambda reference: reference.start)
    return found


def _links_in_block(
    source_key: str, block: TextBlock, index: RegulationIndex, canonical_sha256: str
) -> tuple[list[GraphLink], list[UnresolvedLink]]:
    links: list[GraphLink] = []
    unresolved: list[UnresolvedLink] = []
    quotable = block.citation_eligibility in QUOTABLE
    for reference in _find_in_block(block.text, index):
        start, end = block.char_start + reference.start, block.char_start + reference.end
        quote = block.text[reference.start : reference.end]
        if not quotable:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.NOT_QUOTABLE,
                    requested_target=None,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue
        if reference.target_key is None:
            unresolved.append(
                UnresolvedLink(
                    source_key=source_key,
                    reason=UnresolvedReason.UNKNOWN_REGULATION_SECTION,
                    requested_target=reference.requested,
                    quote=quote,
                    start=start,
                    end=end,
                )
            )
            continue
        links.append(
            GraphLink(
                source_key=source_key,
                relation=Relation.CITES_REGULATION,
                target_kind=reference.kind,
                target_key=reference.target_key,
                quote=quote,
                start=start,
                end=end,
                canonical_sha256=canonical_sha256,
                claim_id=make_claim_id(
                    source_key, Relation.CITES_REGULATION, reference.target_key, quote, start
                ),
            )
        )
    return links, unresolved


def extract_regulation_links(
    source_key: str, document: ParsedDocument, index: RegulationIndex
) -> RegulationLinkResult:
    """Regulation links named in ``document``'s own canonical text, checked against ``index``."""
    canonical_sha256 = hashlib.sha256(document.canonical_text.encode("utf-8")).hexdigest()
    links: list[GraphLink] = []
    unresolved: list[UnresolvedLink] = []
    for block in document.blocks:
        block_links, block_unresolved = _links_in_block(source_key, block, index, canonical_sha256)
        links.extend(block_links)
        unresolved.extend(block_unresolved)
    return RegulationLinkResult(links=tuple(links), unresolved=tuple(unresolved))
