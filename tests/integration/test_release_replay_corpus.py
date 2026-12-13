"""The three supplied releases replayed on the real baseline, in a temporary state folder.

The expected versions and dates come from the release events and the documents they ship. Needs
the reference corpus and the OCR transcripts; skipped otherwise. No model, embedding or live store
is used, the baseline catalog is built in a temporary folder, and no evaluation question is read.
"""

import hashlib
import os
from datetime import date
from pathlib import Path

import pytest

from app.ingestion.catalog_build import build_catalog
from app.ingestion.inventory import REGISTRY_RELATIVE_PATH
from app.lifecycle.apply import ApplyResult, apply_release
from app.lifecycle.baseline import derive_baseline_facts, read_baseline_inventory
from app.lifecycle.eligibility import Reason, evaluate
from app.lifecycle.facts import BASELINE, Checkpoint
from app.lifecycle.release_facts import state_facts
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import CloseReason
from tests.unit.async_helpers import run_async

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()
DELETED = "shared-drive/S_CPS_Disputes/Legacy/Provisional Credit Procedure FINAL.docx"
# The documents the seven release events name. Every other family keeps its baseline facts only.
TOUCHED = ("CPS-SOP-211@", "OB-2026-21@", "MEMO-2026-11@", "WI-031@", "DOP-211@")

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / REGISTRY_RELATIVE_PATH).is_file()
    or not (TRANSCRIPTS / "generation.json").is_file(),
    reason=f"needs the reference corpus at {REFERENCE_ROOT} and OCR transcripts at {TRANSCRIPTS}",
)


@pytest.fixture(scope="module")
def replay(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[ApplyResult], str, Path]:
    root = tmp_path_factory.mktemp("replay")
    baseline = root / "catalog.sqlite"
    build_catalog(REFERENCE_ROOT, baseline, transcript_dir=TRANSCRIPTS)
    digest = hashlib.sha256(baseline.read_bytes()).hexdigest()
    results = [
        run_async(apply_release(directory, state_root=root / "state", baseline_catalog=baseline))
        for directory in sorted((REFERENCE_ROOT / "changes").glob("release-*"))
    ]
    return root / "state", results, digest, baseline


Replay = tuple[Path, list[ApplyResult], str, Path]


def reasons(replay: Replay, checkpoint: int, as_of: date) -> dict[str, Reason]:
    with VersionCatalog.open(replay[0] / "release_3" / "state.sqlite") as catalog:
        known = BASELINE if checkpoint == 0 else Checkpoint(checkpoint)
        decisions = evaluate(state_facts(catalog), known, as_of)
    return {key: decision.reason for key, decision in decisions.items()}


def test_every_event_applies_and_the_baseline_is_untouched(replay: Replay) -> None:
    _, results, digest, baseline = replay

    assert [(r.release, r.outcome) for r in results] == [
        (1, "applied"),
        (2, "applied"),
        (3, "applied"),
    ]
    assert [(e.action, e.version_key) for r in results for e in r.events] == [
        ("UPSERT", "CPS-SOP-211@v3"),
        ("UPSERT", "OB-2026-21@v1"),
        ("UPSERT", "OB-2026-21@v2"),
        ("UPSERT", "MEMO-2026-11@v1"),
        ("RETIRE", "WI-031@v1"),
        ("DELETE", "DOP-211@v2"),
        ("UPSERT", "OB-2026-21@v3"),
    ]
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize(
    ("checkpoint", "as_of", "eligible"),
    [
        (0, date(2026, 12, 1), {"CPS-SOP-211@v2"}),
        (1, date(2026, 11, 30), {"CPS-SOP-211@v2", "OB-2026-21@v1"}),
        (1, date(2026, 12, 1), {"CPS-SOP-211@v3", "OB-2026-21@v1"}),
        (
            2,
            date(2026, 11, 26),
            {"CPS-SOP-211@v2", "OB-2026-21@v1", "WI-031@v1"},
        ),
        (2, date(2026, 11, 27), {"CPS-SOP-211@v2", "OB-2026-21@v2", "MEMO-2026-11@v1"}),
        (3, date(2026, 11, 28), {"CPS-SOP-211@v2", "OB-2026-21@v3", "MEMO-2026-11@v1"}),
        (3, date(2026, 12, 1), {"CPS-SOP-211@v3", "OB-2026-21@v3", "MEMO-2026-11@v1"}),
    ],
)
def test_the_versions_in_force(
    replay: Replay, checkpoint: int, as_of: date, eligible: set[str]
) -> None:
    found = reasons(replay, checkpoint, as_of)

    changed = {k for k, reason in found.items() if reason is Reason.ELIGIBLE}
    assert {k for k in changed if k.startswith(TOUCHED)} == eligible


@pytest.mark.parametrize("checkpoint", [0, 1, 2, 3])
def test_releases_change_nothing_for_documents_they_do_not_name(
    replay: Replay, checkpoint: int
) -> None:
    with VersionCatalog.open(replay[3]) as catalog:
        baseline = derive_baseline_facts(read_baseline_inventory(catalog)).facts
    for as_of in (date(2019, 1, 1), date(2026, 11, 26), date(2026, 12, 1)):
        alone = {k: d.reason for k, d in evaluate(baseline, BASELINE, as_of).items()}
        within = reasons(replay, checkpoint, as_of)
        untouched = {k for k in within if not k.startswith(TOUCHED)}
        assert untouched == {k for k in alone if not k.startswith(TOUCHED)}
        assert {k: within[k] for k in untouched} == {k: alone[k] for k in untouched}
        assert len(untouched) > 300


def test_the_deleted_copy_is_gone_and_the_others_are_kept(replay: Replay) -> None:
    with VersionCatalog.open(replay[0] / "release_3" / "state.sqlite") as catalog:
        [mapping] = catalog.path_history(DELETED)
        assert mapping.close_reason is CloseReason.REMOVED_FROM_PATH
        remaining = [m for m in catalog.mappings_for("DOP-211@v2") if m.closed_by_event is None]
        assert [m.path.rsplit("/", 1)[1] for m in remaining] == [
            "DOP-211 Provisional Credit v2.docx"
        ]
        assert "OB-2026-21" in catalog.document("OB-2026-21@v1").canonical_text
        catalog.check_integrity()
    assert reasons(replay, 3, date(2026, 12, 1))["DOP-211@v2"] is Reason.IDENTITY_COLLISION


@pytest.mark.parametrize(
    ("checkpoint", "as_of", "reason"),
    [
        (0, date(2026, 11, 26), Reason.END_UNKNOWN),
        (1, date(2026, 11, 26), Reason.END_UNKNOWN),
        (2, date(2026, 11, 26), Reason.ELIGIBLE),
        (2, date(2026, 11, 27), Reason.RETIRED),
    ],
)
def test_wi_031_has_no_established_end_until_release_2_states_one(
    replay: Replay, checkpoint: int, as_of: date, reason: Reason
) -> None:
    """Neither registry nor document states its status, so the baseline cannot call it open."""
    assert reasons(replay, checkpoint, as_of)["WI-031@v1"] is reason
