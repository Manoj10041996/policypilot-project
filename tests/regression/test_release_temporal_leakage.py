"""Release content never reaches the answer context early, late, deleted or unknown.

The published states of three synthetic releases are read back through the normal retrieval path:
canonical chunks of every version, then the lifecycle filter for one checkpoint and one date.
"""

from datetime import date
from pathlib import Path

import pytest

from app.ingestion.chunking import ChunkConfig, chunk_blocks
from app.lifecycle.apply import apply_release
from app.lifecycle.eligibility import evaluate
from app.lifecycle.facts import BASELINE, Checkpoint
from app.lifecycle.release_facts import state_facts
from app.retrieval.canonical import resolve_chunk
from app.retrieval.eligible import build_answer_context
from app.retrieval.models import CandidateChunk, CandidateSource
from app.storage.catalog import VersionCatalog
from tests.unit import release_builders as build
from tests.unit.async_helpers import run_async


@pytest.fixture(scope="module")
def state(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The state after all three releases."""
    root = tmp_path_factory.mktemp("releases")
    baseline = build.build_baseline(root)
    for release in (build.release_one, build.release_two, build.release_three):
        run_async(
            apply_release(
                release(root / "changes"), state_root=root / "state", baseline_catalog=baseline
            )
        )
    return root / "state" / "release_3" / "state.sqlite"


def seen(state: Path, checkpoint: Checkpoint, as_of: date) -> set[str]:
    """The versions whose text reaches the answer context when every chunk is a candidate."""
    with VersionCatalog.open(state) as catalog:
        candidates = []
        for version in catalog.versions():
            if version.text_id is None:
                continue
            document = catalog.document(version.key)
            chunks = chunk_blocks(document, ChunkConfig(target_chars=1000, overlap_chars=0))
            for number, chunk in enumerate(chunks):
                candidate = resolve_chunk(
                    catalog,
                    chunk_id=f"{version.key}:{number}",
                    version_key_value=version.key,
                    text=chunk.text,
                    score=1.0,
                    origin=CandidateSource.VECTOR,
                )
                assert isinstance(candidate, CandidateChunk), candidate
                candidates.append(candidate)
        decisions = evaluate(state_facts(catalog), checkpoint, as_of)
        context = build_answer_context(candidates, decisions, as_of, checkpoint=checkpoint)
    return {chunk.version_key for chunk in context.chunks}


SOP2, SOP3 = f"{build.SOP}@v2", f"{build.SOP}@v3"
OB1, OB2, OB3 = (f"{build.BULLETIN}@v{n}" for n in (1, 2, 3))
WI1 = f"{build.WIKI}@v1"
POL1 = "POL-900@v1"  # no release touches it; its baseline facts make it current from 2024-01-01


@pytest.mark.parametrize(
    ("checkpoint", "as_of", "expected"),
    [
        (0, date(2026, 12, 1), {SOP2}),
        (1, date(2026, 11, 30), {SOP2, OB1}),
        (1, date(2026, 12, 1), {SOP3, OB1}),
        (2, date(2026, 11, 26), {SOP2, OB1, WI1}),
        (2, date(2026, 11, 27), {SOP2, OB2}),
        (3, date(2026, 11, 27), {SOP2, OB2}),
        (3, date(2026, 11, 28), {SOP2, OB3}),
        (3, date(2026, 12, 1), {SOP3, OB3}),
    ],
)
def test_only_what_is_known_and_in_force_reaches_the_answer_context(
    state: Path, checkpoint: int, as_of: date, expected: set[str]
) -> None:
    known = BASELINE if checkpoint == 0 else Checkpoint(checkpoint)

    versions = seen(state, known, as_of)

    # POL-900 is current on every date here; the DOP-900 collision is never evidence.
    assert versions == expected | {POL1}


@pytest.mark.parametrize("checkpoint", [0, 1, 2, 3])
def test_an_untouched_family_is_not_visible_before_its_own_start(
    state: Path, checkpoint: int
) -> None:
    known = BASELINE if checkpoint == 0 else Checkpoint(checkpoint)
    assert POL1 not in seen(state, known, date(2023, 12, 31))
    assert POL1 in seen(state, known, date(2024, 1, 1))
