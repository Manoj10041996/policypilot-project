"""Task 14 regression: temporal eligibility across the baseline and the three releases.

The facts are written by hand in the shape of the supplied release events (CPS-SOP-211 v3 learned
at release 1 but effective 2026-12-01; the OB-2026-21 v1 -> v2 -> v3 corrections; WI-031 retired
at release 2; the path-specific DELETE of the unofficial DOP-211 v2 copy). No release file is read:
applying releases is a later task. Baseline dates are the catalog's selected effective dates.
"""

from datetime import date, timedelta

import pytest

from app.lifecycle.eligibility import Reason, evaluate, history_versions, lifecycle_at
from app.lifecycle.facts import BASELINE, Checkpoint, EndCause, LifecycleFact
from tests.unit.lifecycle_builders import (
    COLLISION,
    R1,
    R2,
    R3,
    end,
    in_force,
    key,
    open_end,
    recorded,
    remove_source,
    start,
)

SOP_V2, SOP_V3 = key("CPS-SOP-211", 2), key("CPS-SOP-211", 3)
OB_V1, OB_V2, OB_V3 = (key("OB-2026-21", n) for n in (1, 2, 3))
WIKI = key("WI-031", 1)
MEMO = key("MEMO-2026-11", 1)
LEGACY = key("DOP-211", 2)
CHECKPOINTS = (BASELINE, R1, R2, R3)


def corpus() -> list[LifecycleFact]:
    return [
        # Baseline.
        *in_force("CPS-SOP-211", 2, date(2025, 1, 15)),
        *in_force("WI-031", 1, date(2020, 5, 1)),
        *recorded("DOP-211", 2, identity=COLLISION, sources=("archive", "legacy-final-copy")),
        start(LEGACY, date(2021, 9, 1)),
        open_end(LEGACY),
        # Release 1: a future-effective procedure and a new bulletin.
        *in_force("CPS-SOP-211", 3, date(2026, 12, 1), at=R1),
        end(SOP_V2, EndCause.SUPERSEDED, date(2026, 12, 1), at=R1, successor=SOP_V3),
        *in_force("OB-2026-21", 1, date(2026, 11, 25), at=R1),
        # Release 2: a correction, a memo, a retirement and a path-specific delete.
        *in_force("OB-2026-21", 2, date(2026, 11, 27), at=R2),
        end(OB_V1, EndCause.SUPERSEDED, date(2026, 11, 27), at=R2, successor=OB_V2),
        *in_force("MEMO-2026-11", 1, date(2026, 11, 27), at=R2),
        end(WIKI, EndCause.RETIRED, date(2026, 11, 27), at=R2),
        remove_source(LEGACY, "legacy-final-copy", at=R2),
        # Release 3: the correction of the correction.
        *in_force("OB-2026-21", 3, date(2026, 11, 28), at=R3),
        end(OB_V2, EndCause.SUPERSEDED, date(2026, 11, 28), at=R3, successor=OB_V3),
    ]


@pytest.mark.parametrize(
    ("checkpoint", "as_of", "version_key", "expected"),
    [
        # Future-effective procedure: known at release 1, in force only from 2026-12-01.
        (BASELINE, date(2026, 12, 5), SOP_V2, Reason.ELIGIBLE),
        (R1, date(2026, 11, 30), SOP_V2, Reason.ELIGIBLE),
        (R1, date(2026, 11, 30), SOP_V3, Reason.NOT_YET_EFFECTIVE),
        (R1, date(2026, 12, 1), SOP_V2, Reason.SUPERSEDED),
        (R1, date(2026, 12, 1), SOP_V3, Reason.ELIGIBLE),
        (R3, date(2026, 11, 20), SOP_V3, Reason.NOT_YET_EFFECTIVE),
        (R3, date(2026, 11, 20), SOP_V2, Reason.ELIGIBLE),
        # Bulletin corrections: each version in force until its established successor starts.
        (R1, date(2026, 11, 24), OB_V1, Reason.NOT_YET_EFFECTIVE),
        (R1, date(2026, 11, 25), OB_V1, Reason.ELIGIBLE),
        (R1, date(2026, 11, 27), OB_V1, Reason.ELIGIBLE),
        (R2, date(2026, 11, 26), OB_V1, Reason.ELIGIBLE),
        (R2, date(2026, 11, 27), OB_V1, Reason.SUPERSEDED),
        (R2, date(2026, 11, 27), OB_V2, Reason.ELIGIBLE),
        (R2, date(2026, 11, 28), OB_V2, Reason.ELIGIBLE),
        (R3, date(2026, 11, 26), OB_V1, Reason.ELIGIBLE),
        (R3, date(2026, 11, 27), OB_V2, Reason.ELIGIBLE),
        (R3, date(2026, 11, 28), OB_V2, Reason.SUPERSEDED),
        (R3, date(2026, 11, 28), OB_V3, Reason.ELIGIBLE),
        # Retirement: history before the retirement date, not in force from it.
        (R1, date(2026, 11, 27), WIKI, Reason.ELIGIBLE),
        (R2, date(2026, 11, 26), WIKI, Reason.ELIGIBLE),
        (R2, date(2026, 11, 27), WIKI, Reason.RETIRED),
        (R3, date(2026, 12, 1), WIKI, Reason.RETIRED),
        # Path-specific delete of one colliding copy: the collision still needs reassessment.
        (BASELINE, date(2026, 1, 1), LEGACY, Reason.IDENTITY_COLLISION),
        (R2, date(2026, 1, 1), LEGACY, Reason.IDENTITY_COLLISION),
        (R3, date(2026, 1, 1), LEGACY, Reason.IDENTITY_COLLISION),
    ],
)
def test_release_shaped_eligibility(
    checkpoint: Checkpoint, as_of: date, version_key: str, expected: Reason
) -> None:
    assert evaluate(corpus(), checkpoint, as_of)[version_key].reason is expected


@pytest.mark.parametrize(
    ("checkpoint", "known"),
    [
        (BASELINE, {SOP_V2, WIKI, LEGACY}),
        (R1, {SOP_V2, SOP_V3, WIKI, LEGACY, OB_V1}),
        (R2, {SOP_V2, SOP_V3, WIKI, LEGACY, OB_V1, OB_V2, MEMO}),
        (R3, {SOP_V2, SOP_V3, WIKI, LEGACY, OB_V1, OB_V2, MEMO, OB_V3}),
    ],
)
def test_each_checkpoint_sees_only_versions_known_by_then(
    checkpoint: Checkpoint, known: set[str]
) -> None:
    assert set(lifecycle_at(corpus(), checkpoint)) == known
    assert set(evaluate(corpus(), checkpoint, date(2099, 1, 1))) == known


@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_at_most_one_version_of_a_document_is_in_force_on_any_day(checkpoint: Checkpoint) -> None:
    day = date(2026, 11, 20)
    while day <= date(2026, 12, 5):
        decisions = evaluate(corpus(), checkpoint, day)
        in_force_docs = [d.doc_id for d in decisions.values() if d.eligible]
        assert len(in_force_docs) == len(set(in_force_docs)), (checkpoint.name, day)
        assert not [d for d in decisions.values() if d.reason is Reason.OVERLAPPING_VERSIONS]
        day += timedelta(days=1)


def test_path_specific_delete_removes_only_that_source() -> None:
    before = lifecycle_at(corpus(), R1)[LEGACY]
    after = lifecycle_at(corpus(), R2)[LEGACY]

    assert before.sources == frozenset({"archive", "legacy-final-copy"})
    assert after.sources == frozenset({"archive"})
    assert after.removed_sources == frozenset({"legacy-final-copy"})
    assert not after.deleted


def test_retired_page_stays_in_history_and_collisions_stay_out() -> None:
    history = history_versions(corpus(), R3)

    assert WIKI in history
    assert {SOP_V2, OB_V1, OB_V2} <= history.keys()
    assert LEGACY not in history


def test_document_validity_is_not_rule_validity() -> None:
    """OB-2026-21 v3 is the operative bulletin version from 2026-11-28 (its event date), although
    its text says the $500 threshold takes effect 2026-12-01. That rule date belongs to the rule
    table (a later task); this module only answers which document version is in force."""
    state = lifecycle_at(corpus(), R3)[OB_V3]

    assert evaluate(corpus(), R3, date(2026, 11, 28))[OB_V3].eligible
    assert state.start.valid_from == date(2026, 11, 28)  # type: ignore[union-attr]
