"""The CPS-SOP-211 pilot on the real baseline: facts, as-of eligibility and answer context.

The expected dates were read from the two documents and their registry rows. Needs the reference
corpus and the OCR transcripts (an unread scan could hold a successor claim, so the open end is
withheld without them); skipped otherwise. No model, embedding or live store is used, and the
evaluation questions are never read.
"""

import hashlib
import os
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest

from app.ingestion.catalog_build import build_catalog
from app.ingestion.chunking import ChunkConfig, chunk_blocks
from app.ingestion.inventory import REGISTRY_RELATIVE_PATH
from app.lifecycle.baseline import (
    FamilyFacts,
    FindingCode,
    derive_family_facts,
    read_family_inventory,
)
from app.lifecycle.eligibility import Reason, evaluate
from app.lifecycle.facts import BASELINE
from app.retrieval.canonical import resolve_chunk
from app.retrieval.eligible import AnswerContext, build_answer_context
from app.retrieval.models import CandidateChunk, CandidateSource
from app.storage.catalog import VersionCatalog

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()
FAMILY = "CPS-SOP-211"
V1 = f"{FAMILY}@v1"
V2 = f"{FAMILY}@v2"
V2_ONLY_WORDING = "Auto PC Status"  # the ClaimTrack field v2 introduced

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / REGISTRY_RELATIVE_PATH).is_file()
    or not (TRANSCRIPTS / "generation.json").is_file(),
    reason=f"needs the reference corpus at {REFERENCE_ROOT} and OCR transcripts at {TRANSCRIPTS}",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    path = tmp_path_factory.mktemp("catalog") / "catalog.sqlite"
    build_catalog(REFERENCE_ROOT, path, transcript_dir=TRANSCRIPTS)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def catalog(built: tuple[Path, str]) -> Iterator[VersionCatalog]:
    opened = VersionCatalog.open(built[0])
    yield opened
    opened.close()


@pytest.fixture(scope="module")
def facts(catalog: VersionCatalog) -> FamilyFacts:
    return derive_family_facts(read_family_inventory(catalog, FAMILY))


def test_the_boundaries_and_the_reasons_for_them(facts: FamilyFacts) -> None:
    by_code: dict[FindingCode, list[str]] = {}
    for finding in facts.findings:
        by_code.setdefault(finding.code, []).append(f"{finding.version_key} {finding.detail}")
    assert FindingCode.UNRESOLVED_END_STATEMENT not in by_code
    assert FindingCode.OPEN_END_WITHHELD not in by_code
    [superseded] = by_code[FindingCode.SUPERSEDED_BY]
    assert superseded.startswith(V1) and "CPS-SOP-211 v1.0 dated 2023-06-05" in superseded
    [opened] = by_code[FindingCode.OPEN_END_ESTABLISHED]
    assert opened.startswith(V2) and "3 statements dismissed" in opened
    dismissed = " ".join(by_code[FindingCode.STATEMENT_DISMISSED])
    for source in ("CT-2025-02", "OB-2025-07", "CPS-SOP-216"):
        assert source in dismissed


@pytest.mark.parametrize(
    ("as_of", "first", "second"),
    [
        (date(2023, 6, 4), Reason.NOT_YET_EFFECTIVE, Reason.NOT_YET_EFFECTIVE),
        (date(2023, 6, 5), Reason.ELIGIBLE, Reason.NOT_YET_EFFECTIVE),
        (date(2025, 1, 14), Reason.ELIGIBLE, Reason.NOT_YET_EFFECTIVE),
        (date(2025, 1, 15), Reason.SUPERSEDED, Reason.ELIGIBLE),
        (date(2025, 1, 16), Reason.SUPERSEDED, Reason.ELIGIBLE),
        (date(2026, 12, 1), Reason.SUPERSEDED, Reason.ELIGIBLE),
    ],
)
def test_as_of_eligibility(facts: FamilyFacts, as_of: date, first: Reason, second: Reason) -> None:
    decisions = evaluate(facts.facts, BASELINE, as_of)
    assert {k: d.reason for k, d in decisions.items()} == {V1: first, V2: second}


def candidates(catalog: VersionCatalog) -> list[CandidateChunk]:
    """Every chunk of both versions, resolved through the normal retrieval path."""
    found = []
    for key in (V1, V2):
        chunks = chunk_blocks(
            catalog.document(key), ChunkConfig(target_chars=1500, overlap_chars=0)
        )
        for index, chunk in enumerate(chunks):
            candidate = resolve_chunk(
                catalog,
                chunk_id=f"{key}:{index}",
                version_key_value=key,
                text=chunk.text,
                score=1.0,
                origin=CandidateSource.VECTOR,
            )
            assert isinstance(candidate, CandidateChunk), candidate
            found.append(candidate)
    return found


def context(catalog: VersionCatalog, facts: FamilyFacts, as_of: date) -> AnswerContext:
    decisions = evaluate(facts.facts, BASELINE, as_of)
    return build_answer_context(candidates(catalog), decisions, as_of, checkpoint=BASELINE)


@pytest.mark.parametrize(
    ("as_of", "versions", "has_new_wording"),
    [
        (date(2023, 6, 4), set(), False),
        (date(2023, 6, 5), {V1}, False),
        (date(2025, 1, 14), {V1}, False),
        (date(2025, 1, 15), {V2}, True),
        (date(2025, 1, 16), {V2}, True),
        # A fixed date on which release 1's v3 would be in force: the baseline does not know it.
        (date(2026, 12, 1), {V2}, True),
    ],
)
def test_only_the_version_in_force_reaches_the_answer_context(
    catalog: VersionCatalog,
    facts: FamilyFacts,
    as_of: date,
    versions: set[str],
    has_new_wording: bool,
) -> None:
    chunks = context(catalog, facts, as_of).chunks
    assert {c.version_key for c in chunks} == versions
    assert any(V2_ONLY_WORDING in c.text for c in chunks) is has_new_wording


def test_deriving_the_facts_changes_nothing_in_the_catalog(
    built: tuple[Path, str], facts: FamilyFacts
) -> None:
    assert facts.facts
    assert hashlib.sha256(built[0].read_bytes()).hexdigest() == built[1]
