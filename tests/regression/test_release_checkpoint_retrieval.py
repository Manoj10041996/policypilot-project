"""Retrieval from a release state's own index, at a checkpoint and a date.

Unlike ``test_release_temporal_leakage`` (every catalog chunk is a candidate), the candidates here
come from the index a release maintains: a vector query or a graph walk, then the production
eligibility filter. Real file-backed LightRAG, fake embeddings and the marker-based extraction
model; no network. ``scripts.ask`` does not read release states yet, so this drives the retrieval
functions directly.

The scratch releases:

- release 1 adds a future-effective SOP version, ``MEMO-901`` in two identical copies and
  ``MEMO-902`` in one. The two memos share one passage (and its entity) and each has its own.
- release 2 retires the wiki page, deletes one copy of ``MEMO-901`` and the only copy of
  ``MEMO-902``.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

from app.ingestion.chunking import ChunkConfig
from app.lifecycle.apply import apply_release, build_baseline_index
from app.lifecycle.eligibility import Reason, evaluate
from app.lifecycle.facts import Checkpoint
from app.lifecycle.release_facts import state_facts
from app.retrieval.eligible import OverfetchLimits, filter_candidates, retrieve_eligible
from app.retrieval.graph import GraphLimits, Seed, expand_from_seeds
from app.retrieval.models import CandidateChunk, RetrievalResult
from app.retrieval.vector import retrieve_vector_candidates
from app.storage.catalog import VersionCatalog
from tests.unit import release_builders as build
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import vector_for
from tests.unit.test_release_index import Calls, opener

ONE_CHUNK_PER_BLOCK = ChunkConfig(target_chars=1, overlap_chars=0)
SHARED = "Shared ENT_Ledger wording."
KEPT_ONLY = "Only ENT_Kept is stated in this memo."
DOOMED_ONLY = "Only ENT_Doomed is stated in this memo."
KEPT, DOOMED = "MEMO-901@v1", "MEMO-902@v1"
SOP2, SOP3, WIKI1 = f"{build.SOP}@v2", f"{build.SOP}@v3", f"{build.WIKI}@v1"
FIRST_COPY, SECOND_COPY = "wiki/lib/memo-a.html", "shared-drive/copy/memo-a.html"
DOOMED_PATH = "wiki/lib/memo-b.html"
EVERYTHING = 500  # more than the index holds: nothing is lost to ranking


def memo(doc_id: str, own: str) -> bytes:
    return build.page(doc_id, 1, f"{SHARED}</p><p>{own}")


def scratch_releases(parent: Path) -> tuple[Path, Path]:
    kept, doomed = memo("MEMO-901", KEPT_ONLY), memo("MEMO-902", DOOMED_ONLY)
    sop = build.page(build.SOP, 3, "New steps.", effective="2026-12-01")
    day = "2026-11-25"
    first = build.write_release(
        parent,
        "release-01_2026-11-25",
        [
            build.upsert(
                "e1",
                build.SOP,
                3,
                "2026-12-01",
                build.SOP_PATH,
                sop,
                supersedes=(build.SOP, 2),
            ),
            build.upsert("e2", "MEMO-901", 1, day, FIRST_COPY, kept),
            build.upsert("e3", "MEMO-901", 1, day, SECOND_COPY, kept),
            build.upsert("e4", "MEMO-902", 1, day, DOOMED_PATH, doomed),
        ],
    )
    second = build.write_release(
        parent,
        "release-02_2026-11-27",
        [
            build.retire("e5", build.WIKI, 1, "2026-11-27", build.WIKI_PATH),
            build.delete("e6", "2026-11-27", SECOND_COPY),
            build.delete("e7", "2026-11-27", DOOMED_PATH),
        ],
    )
    return first, second


@pytest.fixture(scope="module")
def states(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("retrieval")
    baseline = build.build_baseline(root)
    index = opener(Calls(), ONE_CHUNK_PER_BLOCK)
    run_async(
        build_baseline_index(state_root=root / "state", baseline_catalog=baseline, index=index)
    )
    for directory in scratch_releases(root / "changes"):
        run_async(
            apply_release(
                directory, state_root=root / "state", baseline_catalog=baseline, index=index
            )
        )
    return root / "state"


@dataclass
class Found:
    indexed: tuple[CandidateChunk, ...]  # everything the index returned
    eligible: tuple[CandidateChunk, ...]  # what may reach an answer

    def versions(self) -> set[str]:
        return {c.version_key for c in self.eligible}

    def text_of(self, version_key: str) -> str:
        return "\n".join(c.text for c in self.eligible if c.version_key == version_key)


def search(states: Path, release: int, as_of: date) -> Found:
    """A vector search of release ``release``'s index at that release's checkpoint."""
    state = states / f"release_{release}"
    checkpoint = Checkpoint(release)
    embedding = vector_for("wording")

    async def scenario() -> Found:
        async with opener(Calls(), ONE_CHUNK_PER_BLOCK)(state / "index") as index:
            with VersionCatalog.open(state / "state.sqlite") as catalog:

                async def fetch(size: int) -> RetrievalResult:
                    return await retrieve_vector_candidates(
                        index.rag.chunks_vdb,
                        catalog,
                        "wording",
                        top_k=size,
                        query_embedding=embedding,
                    )

                raw = await fetch(EVERYTHING)
                assert raw.dropped == () and raw.raw_records < EVERYTHING
                decisions = evaluate(state_facts(catalog), checkpoint, as_of)
                found = await retrieve_eligible(
                    fetch,
                    decisions,
                    as_of,
                    checkpoint=checkpoint,
                    k=EVERYTHING,
                    limits=OverfetchLimits(max_fetch=EVERYTHING),
                )
                return Found(raw.candidates, found.eligible)

    return run_async(scenario())


def graph_versions(states: Path, release: int, entity: str, as_of: date) -> set[str]:
    """The versions an entity leads to in that release's graph, after the eligibility filter."""
    state = states / f"release_{release}"
    checkpoint = Checkpoint(release)

    async def scenario() -> set[str]:
        async with opener(Calls(), ONE_CHUNK_PER_BLOCK)(state / "index") as index:
            with VersionCatalog.open(state / "state.sqlite") as catalog:
                walked = await expand_from_seeds(
                    index.rag, catalog, [Seed(entity, 1.0)], GraphLimits(max_hops=0)
                )
                decisions = evaluate(state_facts(catalog), checkpoint, as_of)
                kept = filter_candidates(walked.candidates, decisions, as_of, checkpoint=checkpoint)
                return {c.version_key for c in kept.eligible}

    return run_async(scenario())


BEFORE, ON = date(2026, 11, 26), date(2026, 11, 27)


def test_a_future_version_is_indexed_but_not_retrieved_before_its_date(states: Path) -> None:
    early = search(states, 1, date(2026, 11, 30))
    due = search(states, 1, date(2026, 12, 1))

    assert SOP3 in {c.version_key for c in early.indexed}
    assert SOP2 in early.versions() and SOP3 not in early.versions()
    assert SOP3 in due.versions() and SOP2 not in due.versions()


def test_a_retired_version_is_retrieved_only_before_its_date(states: Path) -> None:
    assert WIKI1 in search(states, 2, BEFORE).versions()
    on_the_date = search(states, 2, ON)
    assert WIKI1 in {c.version_key for c in on_the_date.indexed}  # history stays in the index
    assert WIKI1 not in on_the_date.versions()


def test_the_earlier_checkpoint_still_retrieves_what_a_later_release_deletes(
    states: Path,
) -> None:
    found = search(states, 1, ON)

    assert {KEPT, DOOMED} <= found.versions()
    assert DOOMED_ONLY in found.text_of(DOOMED)


def test_a_deleted_sole_copy_disappears_from_the_results(states: Path) -> None:
    for as_of in (BEFORE, ON):  # a deletion also covers dates before it
        found = search(states, 2, as_of)
        assert DOOMED not in {c.version_key for c in found.indexed}
        assert DOOMED not in found.versions()
        assert all(DOOMED_ONLY not in c.text for c in found.indexed)


def test_a_surviving_copy_keeps_its_version_and_the_shared_passage(states: Path) -> None:
    found = search(states, 2, ON)

    assert KEPT in found.versions()
    assert SHARED in found.text_of(KEPT) and KEPT_ONLY in found.text_of(KEPT)
    with VersionCatalog.open(states / "release_2" / "state.sqlite") as catalog:
        assert catalog.current_mapping(FIRST_COPY) is not None
        assert catalog.current_mapping(SECOND_COPY) is None


def test_a_shared_entity_leads_only_to_the_surviving_version(states: Path) -> None:
    assert graph_versions(states, 1, "Ledger", ON) == {KEPT, DOOMED}
    assert graph_versions(states, 1, "Doomed", ON) == {DOOMED}

    assert graph_versions(states, 2, "Ledger", ON) == {KEPT}
    assert graph_versions(states, 2, "Doomed", ON) == set()


def test_a_stale_index_entry_would_still_be_refused(states: Path) -> None:
    """If a purge had failed: release 1's index (which holds the chunks) with release 2's facts."""
    held = search(states, 1, ON).indexed
    with VersionCatalog.open(states / "release_2" / "state.sqlite") as catalog:
        decisions = evaluate(state_facts(catalog), Checkpoint(2), ON)

    kept = filter_candidates(held, decisions, ON, checkpoint=Checkpoint(2))

    assert DOOMED in {c.version_key for c in held}
    assert DOOMED not in {c.version_key for c in kept.eligible}
    assert decisions[DOOMED].reason is Reason.NO_AVAILABLE_SOURCE
