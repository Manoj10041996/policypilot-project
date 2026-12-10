"""Lineage and regulation links across the real corpus (Task 18): code only, no LLM.

Needs the reference corpus (skipped with a reason when it is absent, as in CI), mirroring
``test_catalog_corpus.py``. Builds its own catalog in a temporary directory; never writes to
``p1-policypilot/``. Evaluation questions are never read.

Figures below (resolved-version count, link counts, the one unresolved lineage reference) were
read from this run against the supplied corpus, which is static; they are checked exactly so a
regression in extraction, not a corpus change, is what would break this test.
"""

import os
from pathlib import Path

import pytest

from app.ingestion.catalog_build import build_catalog
from app.ingestion.inventory import REGISTRY_RELATIVE_PATH
from app.knowledge_graph.lineage import extract_lineage
from app.knowledge_graph.models import UnresolvedReason, verify_link
from app.knowledge_graph.regulation_links import RegulationIndex, extract_regulation_links
from app.storage.catalog import VersionCatalog

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()
REGULATION_INDEX_CSV = REFERENCE_ROOT / "data" / "real" / "regulations" / "versions_index.csv"

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / REGISTRY_RELATIVE_PATH).is_file(),
    reason=f"reference corpus not found at {REFERENCE_ROOT}",
)


@pytest.fixture(scope="module")
def catalog(tmp_path_factory: pytest.TempPathFactory) -> VersionCatalog:
    path = tmp_path_factory.mktemp("catalog") / "catalog.sqlite"
    build_catalog(REFERENCE_ROOT, path, transcript_dir=TRANSCRIPTS)
    opened = VersionCatalog.open(path)
    yield opened
    opened.close()


@pytest.fixture(scope="module")
def regulation_index() -> RegulationIndex:
    return RegulationIndex.from_csv(REGULATION_INDEX_CSV)


@pytest.fixture(scope="module")
def resolved_versions(catalog: VersionCatalog) -> list[object]:
    # Only versions with canonical text (never a blocked identity collision): extraction reads
    # the catalog's resolved identities, not the files or the registry directly.
    return [version for version in catalog.versions() if version.text_id is not None]


def test_every_resolved_links_evidence_verifies_against_its_own_version(
    catalog: VersionCatalog, regulation_index: RegulationIndex, resolved_versions: list
) -> None:
    known_versions = frozenset(version.key for version in resolved_versions)
    known_documents = frozenset(version.record.doc_id for version in resolved_versions)
    lineage_links = regulation_links = 0
    lineage_unresolved: dict[UnresolvedReason, int] = {}
    regulation_unresolved: dict[UnresolvedReason, int] = {}
    no_predecessor = 0

    for version in resolved_versions:
        document = catalog.document(version.key)
        lineage = extract_lineage(version.key, document, known_versions, known_documents)
        lineage_links += len(lineage.links)
        no_predecessor += lineage.no_predecessor
        for unresolved in lineage.unresolved:
            lineage_unresolved[unresolved.reason] = lineage_unresolved.get(unresolved.reason, 0) + 1
            assert unresolved.quote in document.canonical_text
        for link in lineage.links:
            verify_link(link, document)  # raises on any drift; never caught, never ignored

        regulation = extract_regulation_links(version.key, document, regulation_index)
        regulation_links += len(regulation.links)
        for unresolved in regulation.unresolved:
            regulation_unresolved[unresolved.reason] = (
                regulation_unresolved.get(unresolved.reason, 0) + 1
            )
        for link in regulation.links:
            verify_link(link, document)

    assert len(resolved_versions) == 336
    assert (lineage_links, no_predecessor) == (56, 35)
    assert lineage_unresolved == {UnresolvedReason.TARGET_VERSION_NOT_IN_CATALOG: 1}
    assert regulation_links == 450
    assert regulation_unresolved == {UnresolvedReason.NOT_QUOTABLE: 52}


def test_a_target_version_blocked_by_an_identity_collision_is_reported_unresolved(
    catalog: VersionCatalog, resolved_versions: list
) -> None:
    """DOP-210@v3's own text says it supersedes "DOP-210 v2 (2019-04-01)", but DOP-210@v2 is a
    ``blocked_identity_collision`` and so has no canonical text and is not in ``known_versions``.
    User safeguard 4: this must be reported unresolved, never silently downgraded to a
    document-level ``DOP-210`` link."""
    known_versions = frozenset(version.key for version in resolved_versions)
    known_documents = frozenset(version.record.doc_id for version in resolved_versions)
    document = catalog.document("DOP-210@v3")

    result = extract_lineage("DOP-210@v3", document, known_versions, known_documents)

    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.TARGET_VERSION_NOT_IN_CATALOG
    assert unresolved.requested_target == "DOP-210@v2"
    assert unresolved.quote == "Supersedes | DOP-210 v2 (2019-04-01)"


def test_ocr_recognized_only_text_contributes_no_regulation_links(
    catalog: VersionCatalog, regulation_index: RegulationIndex, resolved_versions: list
) -> None:
    """D57: ``recognized_only`` OCR text may locate candidates but is never itself evidence."""
    found_an_ocr_version = False
    for version in resolved_versions:
        document = catalog.document(version.key)
        if document.ocr is None:
            continue
        found_an_ocr_version = True
        result = extract_regulation_links(version.key, document, regulation_index)
        assert result.links == ()  # whatever was found in OCR text is unresolved, never a link
    assert found_an_ocr_version, "expected at least one OCR-sourced version in the corpus"
