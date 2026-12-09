"""Task 14: lifecycle facts and date eligibility (pure, deterministic, offline).

Two independent inputs: ``as_of`` is the date the rules must be in force on; the checkpoint is how
much history is known (baseline, then after each release). Validity is half-open
``[valid_from, valid_to)``: in force on its first day, not in force on its end day.
"""

import dataclasses
from datetime import date, datetime

import pytest

from app.lifecycle.eligibility import (
    EligibilityDecision,
    EstablishedOpenEnd,
    KnownEnd,
    KnownStart,
    Reason,
    UnknownEnd,
    UnknownReason,
    UnknownStart,
    decide,
    evaluate,
    history_versions,
    lifecycle_at,
)
from app.lifecycle.facts import (
    BASELINE,
    Checkpoint,
    EndCause,
    Evidence,
    LifecycleFact,
    LifecycleFactError,
    ValidityEnd,
    ValidityStart,
    first_day_not_in_force,
)
from tests.unit.lifecycle_builders import (
    COLLISION,
    CONFIRMED,
    R1,
    R2,
    R3,
    assessed,
    delete_version,
    end,
    in_force,
    key,
    open_end,
    recorded,
    remove_source,
    start,
)

DOC = "CPS-SOP-211"
V2 = key(DOC, 2)
V3 = key(DOC, 3)


def reason(
    facts: list[LifecycleFact], version_key: str, as_of: date, at: Checkpoint = BASELINE
) -> Reason:
    return evaluate(facts, at, as_of)[version_key].reason


# --- Checkpoints and facts ------------------------------------------------------------------


def test_checkpoints_are_ordered_and_named_like_the_evaluation_checkpoints() -> None:
    assert BASELINE.name == "baseline"
    assert R1.name == "release_1"
    assert R3.name == "release_3"
    assert BASELINE < R1 < R2 < R3


@pytest.mark.parametrize("bad", [-1])
def test_checkpoint_sequence_cannot_be_negative(bad: int) -> None:
    with pytest.raises(ValueError, match="checkpoint"):
        Checkpoint(bad)
    with pytest.raises(ValueError, match="release"):
        Checkpoint.after_release(0)


@pytest.mark.parametrize("bad", [True, "1", 1.0])
def test_checkpoint_sequence_must_be_an_integer(bad: object) -> None:
    with pytest.raises(TypeError):
        Checkpoint(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["fact_id", "basis"])
def test_facts_require_an_id_and_a_basis(field: str) -> None:
    good = start(V2, date(2025, 1, 15))
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(good, **{field: " "})


def test_fact_dates_must_be_calendar_dates() -> None:
    with pytest.raises(TypeError, match="valid_from"):
        start(V2, datetime(2025, 1, 15, 9, 0))
    with pytest.raises(TypeError, match="ends_on"):
        end(V2, EndCause.RETIRED, datetime(2026, 11, 27, 0, 0))


def test_supersession_names_a_different_successor_and_other_causes_name_none() -> None:
    with pytest.raises(ValueError, match="successor"):
        end(V2, EndCause.SUPERSEDED, date(2026, 12, 1))
    with pytest.raises(ValueError, match="successor"):
        end(V2, EndCause.SUPERSEDED, date(2026, 12, 1), successor=V2)
    with pytest.raises(ValueError, match="successor"):
        end(V2, EndCause.RETIRED, date(2026, 11, 27), successor=V3)


def test_expiry_end_is_the_first_day_no_longer_in_force() -> None:
    assert first_day_not_in_force(date(2026, 12, 31)) == date(2027, 1, 1)
    with pytest.raises(TypeError):
        first_day_not_in_force(datetime(2026, 12, 31, 23, 59))


def test_as_of_must_be_a_calendar_date() -> None:
    facts = in_force(DOC, 2, date(2025, 1, 15))

    with pytest.raises(TypeError, match="as_of"):
        evaluate(facts, BASELINE, datetime(2026, 1, 1, 12, 0))
    with pytest.raises(TypeError, match="checkpoint"):
        evaluate(facts, 0, date(2026, 1, 1))  # type: ignore[arg-type]


# --- Start of validity ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2025, 1, 14), Reason.NOT_YET_EFFECTIVE),
        (date(2025, 1, 15), Reason.ELIGIBLE),
        (date(2025, 1, 16), Reason.ELIGIBLE),
    ],
)
def test_start_boundary_is_inclusive(as_of: date, expected: Reason) -> None:
    assert reason(in_force(DOC, 2, date(2025, 1, 15)), V2, as_of) is expected


def test_missing_start_is_never_eligible() -> None:
    facts = [*recorded(DOC, 2), open_end(V2)]

    assert reason(facts, V2, date(2026, 1, 1)) is Reason.START_UNKNOWN
    assert lifecycle_at(facts, BASELINE)[V2].start == UnknownStart(UnknownReason.MISSING)


def test_unverified_start_is_unresolved() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2025, 1, 15), evidence=Evidence.UNVERIFIED),
        open_end(V2),
    ]

    assert reason(facts, V2, date(2026, 1, 1)) is Reason.START_UNKNOWN
    assert lifecycle_at(facts, BASELINE)[V2].start == UnknownStart(UnknownReason.UNVERIFIED)


def test_conflicting_starts_are_unresolved_not_chosen() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2025, 1, 15)),
        start(V2, date(2025, 2, 1)),
        open_end(V2),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].start == UnknownStart(UnknownReason.CONFLICTING)
    assert reason(facts, V2, date(2026, 1, 1)) is Reason.START_UNKNOWN


def test_authorized_start_correction_replaces_the_date_from_its_checkpoint() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2026, 11, 25), fact_id="first"),
        start(V2, date(2026, 12, 1), at=R1, corrects="first"),
        open_end(V2),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].start == KnownStart(date(2026, 11, 25), ("first",))
    corrected = lifecycle_at(facts, R1)[V2].start
    assert isinstance(corrected, KnownStart)
    assert corrected.valid_from == date(2026, 12, 1)
    assert reason(facts, V2, date(2026, 11, 28), BASELINE) is Reason.ELIGIBLE
    assert reason(facts, V2, date(2026, 11, 28), R1) is Reason.NOT_YET_EFFECTIVE


# --- End of validity ------------------------------------------------------------------------


def test_open_end_needs_an_established_fact() -> None:
    without = [*recorded(DOC, 2), start(V2, date(2025, 1, 15))]
    with_open = [*without, open_end(V2)]

    assert lifecycle_at(without, BASELINE)[V2].end == UnknownEnd(UnknownReason.MISSING)
    assert reason(without, V2, date(2025, 6, 1)) is Reason.END_UNKNOWN
    assert isinstance(lifecycle_at(with_open, BASELINE)[V2].end, EstablishedOpenEnd)
    assert reason(with_open, V2, date(2099, 1, 1)) is Reason.ELIGIBLE


def test_known_end_learned_later_closes_an_established_open_end() -> None:
    facts = [
        *in_force(DOC, 2, date(2025, 1, 15)),
        end(V2, EndCause.RETIRED, date(2026, 11, 27), at=R2),
    ]

    assert isinstance(lifecycle_at(facts, R1)[V2].end, EstablishedOpenEnd)
    known = lifecycle_at(facts, R2)[V2].end
    assert isinstance(known, KnownEnd)
    assert (known.ends_on, known.causes) == (date(2026, 11, 27), (EndCause.RETIRED,))


@pytest.mark.parametrize("cause", [EndCause.RETIRED, EndCause.EXPIRED])
@pytest.mark.parametrize(
    ("as_of", "in_force_then"),
    [(date(2026, 11, 26), True), (date(2026, 11, 27), False), (date(2026, 11, 28), False)],
)
def test_end_boundary_is_exclusive(cause: EndCause, as_of: date, in_force_then: bool) -> None:
    facts = [*recorded(DOC, 2), start(V2, date(2020, 1, 1)), end(V2, cause, date(2026, 11, 27))]
    expected = Reason.ELIGIBLE if in_force_then else Reason(cause.value)

    assert reason(facts, V2, as_of) is expected


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2026, 12, 30), Reason.ELIGIBLE),
        (date(2026, 12, 31), Reason.ELIGIBLE),
        (date(2027, 1, 1), Reason.EXPIRED),
    ],
)
def test_expiry_stated_as_a_last_day_in_force_ends_the_next_day(
    as_of: date, expected: Reason
) -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2020, 1, 1)),
        end(V2, EndCause.EXPIRED, first_day_not_in_force(date(2026, 12, 31))),
    ]

    assert reason(facts, V2, as_of) is expected


def test_unverified_end_leaves_validity_unresolved_even_before_its_date() -> None:
    facts = [
        *in_force(DOC, 2, date(2020, 1, 1)),
        end(V2, EndCause.RETIRED, date(2026, 11, 27), evidence=Evidence.UNVERIFIED),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].end == UnknownEnd(UnknownReason.UNVERIFIED)
    assert reason(facts, V2, date(2021, 1, 1)) is Reason.END_UNKNOWN


def test_conflicting_end_dates_of_one_cause_are_unresolved() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2020, 1, 1)),
        end(V2, EndCause.RETIRED, date(2026, 11, 27)),
        end(V2, EndCause.RETIRED, date(2026, 12, 1)),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].end == UnknownEnd(UnknownReason.CONFLICTING)
    assert reason(facts, V2, date(2021, 1, 1)) is Reason.END_UNKNOWN


def test_compatible_end_facts_use_the_earliest_boundary() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2020, 1, 1)),
        end(V2, EndCause.EXPIRED, date(2026, 12, 31)),
        end(V2, EndCause.RETIRED, date(2026, 11, 27)),
    ]

    known = lifecycle_at(facts, BASELINE)[V2].end
    assert isinstance(known, KnownEnd)
    assert (known.ends_on, known.causes) == (date(2026, 11, 27), (EndCause.RETIRED,))
    assert reason(facts, V2, date(2026, 11, 26)) is Reason.ELIGIBLE
    assert reason(facts, V2, date(2026, 11, 27)) is Reason.RETIRED


def test_end_facts_on_the_same_day_report_every_cause() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2020, 1, 1)),
        end(V2, EndCause.EXPIRED, date(2026, 11, 27)),
        end(V2, EndCause.RETIRED, date(2026, 11, 27)),
    ]

    known = lifecycle_at(facts, BASELINE)[V2].end
    assert isinstance(known, KnownEnd)
    assert known.causes == (EndCause.RETIRED, EndCause.EXPIRED)
    assert reason(facts, V2, date(2026, 11, 27)) is Reason.RETIRED


def test_authorized_end_correction_is_not_a_conflict() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2020, 1, 1)),
        end(V2, EndCause.EXPIRED, date(2026, 11, 27), fact_id="stated"),
        end(V2, EndCause.EXPIRED, date(2026, 12, 1), at=R3, corrects="stated"),
    ]

    assert reason(facts, V2, date(2026, 11, 28), R2) is Reason.EXPIRED
    assert reason(facts, V2, date(2026, 11, 28), R3) is Reason.ELIGIBLE
    assert reason(facts, V2, date(2026, 12, 1), R3) is Reason.EXPIRED


def test_end_on_or_before_start_is_unresolved() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2026, 11, 27)),
        end(V2, EndCause.RETIRED, date(2026, 11, 27)),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].end == UnknownEnd(UnknownReason.END_NOT_AFTER_START)


# --- Supersession ---------------------------------------------------------------------------


def superseded_at_release_1() -> list[LifecycleFact]:
    return [
        *in_force(DOC, 2, date(2025, 1, 15)),
        *recorded(DOC, 3, at=R1),
        start(V3, date(2026, 12, 1), at=R1),
        open_end(V3, at=R1),
        end(V2, EndCause.SUPERSEDED, date(2026, 12, 1), at=R1, successor=V3),
    ]


@pytest.mark.parametrize(
    ("as_of", "v2_reason", "v3_reason"),
    [
        (date(2026, 11, 30), Reason.ELIGIBLE, Reason.NOT_YET_EFFECTIVE),
        (date(2026, 12, 1), Reason.SUPERSEDED, Reason.ELIGIBLE),
        (date(2026, 12, 2), Reason.SUPERSEDED, Reason.ELIGIBLE),
    ],
)
def test_established_supersession_closes_the_predecessor_when_the_successor_starts(
    as_of: date, v2_reason: Reason, v3_reason: Reason
) -> None:
    decisions = evaluate(superseded_at_release_1(), R1, as_of)

    assert decisions[V2].reason is v2_reason
    assert decisions[V3].reason is v3_reason


def test_supersession_is_not_inferred_from_version_numbers_or_dates() -> None:
    v1 = key(DOC, 1)
    facts = [
        *recorded(DOC, 1),
        start(v1, date(2020, 1, 1)),
        *recorded(DOC, 2),
        start(V2, date(2023, 1, 1)),
    ]

    decisions = evaluate(facts, BASELINE, date(2024, 1, 1))
    assert decisions[v1].reason is Reason.END_UNKNOWN
    assert decisions[V2].reason is Reason.END_UNKNOWN


def test_supersession_needs_a_successor_available_at_the_checkpoint() -> None:
    facts = [
        *recorded(DOC, 2),
        start(V2, date(2025, 1, 15)),
        end(V2, EndCause.SUPERSEDED, date(2026, 12, 1), successor=V3),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].end == UnknownEnd(UnknownReason.SUCCESSOR_UNAVAILABLE)


def test_supersession_date_must_match_the_successor_start() -> None:
    facts = [
        *in_force(DOC, 3, date(2026, 12, 1)),
        *recorded(DOC, 2),
        start(V2, date(2025, 1, 15)),
        end(V2, EndCause.SUPERSEDED, date(2026, 11, 25), successor=V3),
    ]

    assert lifecycle_at(facts, BASELINE)[V2].end == UnknownEnd(
        UnknownReason.SUCCESSOR_START_MISMATCH
    )


# --- as_of and checkpoint are independent ---------------------------------------------------


def test_facts_learned_later_are_invisible_at_earlier_checkpoints() -> None:
    facts = superseded_at_release_1()

    assert V3 not in lifecycle_at(facts, BASELINE)
    assert V3 not in evaluate(facts, BASELINE, date(2026, 12, 5))
    assert reason(facts, V2, date(2026, 12, 5), BASELINE) is Reason.ELIGIBLE
    assert reason(facts, V2, date(2026, 12, 5), R1) is Reason.SUPERSEDED


def test_knowing_a_future_version_early_never_makes_it_operative_early() -> None:
    facts = superseded_at_release_1()

    for checkpoint in (R1, R2, R3):
        decisions = evaluate(facts, checkpoint, date(2026, 11, 20))
        assert decisions[V3].reason is Reason.NOT_YET_EFFECTIVE
        assert decisions[V2].reason is Reason.ELIGIBLE


def test_applicability_does_not_depend_on_when_a_fact_became_known() -> None:
    late = key("MEMO-2026-11", 1)
    facts = in_force("MEMO-2026-11", 1, date(2026, 11, 1), at=R2)

    assert late not in evaluate(facts, R1, date(2026, 11, 10))
    assert reason(facts, late, date(2026, 11, 10), R2) is Reason.ELIGIBLE
    assert lifecycle_at(facts, R2)[late].first_known_at == R2


# --- Deletion -------------------------------------------------------------------------------


def test_version_deletion_removes_it_from_operative_and_history_results() -> None:
    facts = [*in_force(DOC, 2, date(2025, 1, 15)), delete_version(V2, at=R2)]

    assert reason(facts, V2, date(2026, 1, 1), R1) is Reason.ELIGIBLE
    assert V2 in history_versions(facts, R1)
    for as_of in (date(2025, 1, 15), date(2026, 1, 1), date(2030, 1, 1)):
        assert reason(facts, V2, as_of, R2) is Reason.DELETED
    assert V2 not in history_versions(facts, R2)


def test_removing_one_source_keeps_the_version_and_its_other_sources() -> None:
    facts = [
        *in_force(DOC, 2, date(2025, 1, 15), sources=("archive", "legacy-copy")),
        remove_source(V2, "legacy-copy", at=R2),
    ]

    state = lifecycle_at(facts, R2)[V2]
    assert state.sources == frozenset({"archive"})
    assert state.removed_sources == frozenset({"legacy-copy"})
    assert not state.deleted
    assert reason(facts, V2, date(2026, 1, 1), R2) is Reason.ELIGIBLE
    assert lifecycle_at(facts, R1)[V2].sources == frozenset({"archive", "legacy-copy"})


def test_removing_the_last_source_is_not_a_version_deletion() -> None:
    facts = [*in_force(DOC, 2, date(2025, 1, 15)), remove_source(V2, "primary", at=R2)]

    state = lifecycle_at(facts, R2)[V2]
    assert not state.deleted
    assert state.sources == frozenset()
    assert reason(facts, V2, date(2026, 1, 1), R2) is Reason.NO_AVAILABLE_SOURCE
    assert V2 not in history_versions(facts, R2)


def test_removing_a_source_the_version_does_not_have_is_an_input_error() -> None:
    facts = [*in_force(DOC, 2, date(2025, 1, 15)), remove_source(V2, "elsewhere", at=R2)]

    with pytest.raises(LifecycleFactError, match="elsewhere"):
        lifecycle_at(facts, R2)


# --- Identity -------------------------------------------------------------------------------


def test_unassessed_identity_is_not_eligible() -> None:
    facts = [*recorded(DOC, 2, identity=None), start(V2, date(2025, 1, 15)), open_end(V2)]

    assert reason(facts, V2, date(2026, 1, 1)) is Reason.IDENTITY_UNRESOLVED


def colliding_version() -> list[LifecycleFact]:
    return [
        *recorded(DOC, 2, identity=COLLISION, sources=("archive", "edited-copy")),
        start(V2, date(2021, 9, 1)),
        open_end(V2),
    ]


def test_identity_collision_blocks_every_date() -> None:
    for as_of in (date(2021, 9, 1), date(2026, 1, 1)):
        assert reason(colliding_version(), V2, as_of) is Reason.IDENTITY_COLLISION


def test_removing_a_colliding_source_does_not_clear_the_collision() -> None:
    facts = [*colliding_version(), remove_source(V2, "edited-copy", at=R2)]

    assert lifecycle_at(facts, R2)[V2].sources == frozenset({"archive"})
    assert reason(facts, V2, date(2026, 1, 1), R2) is Reason.IDENTITY_COLLISION


def test_reassessment_at_a_later_checkpoint_replaces_the_collision() -> None:
    facts = [
        *colliding_version(),
        remove_source(V2, "edited-copy", at=R2),
        assessed(V2, CONFIRMED, at=R2),
    ]

    assert reason(facts, V2, date(2026, 1, 1), R1) is Reason.IDENTITY_COLLISION
    assert reason(facts, V2, date(2026, 1, 1), R2) is Reason.ELIGIBLE


def test_conflicting_assessments_at_one_checkpoint_are_unresolved() -> None:
    facts = [*colliding_version(), assessed(V2, CONFIRMED)]

    assert reason(facts, V2, date(2026, 1, 1)) is Reason.IDENTITY_UNRESOLVED


# --- Overlap and history --------------------------------------------------------------------


def test_two_versions_of_one_document_in_force_on_one_date_are_both_blocked() -> None:
    other = key("POL-001", 3)
    facts = [
        *in_force(DOC, 1, date(2020, 1, 1)),
        *in_force(DOC, 2, date(2023, 1, 1)),
        *in_force("POL-001", 3, date(2022, 1, 1)),
    ]

    decisions = evaluate(facts, BASELINE, date(2024, 1, 1))
    assert decisions[key(DOC, 1)].reason is Reason.OVERLAPPING_VERSIONS
    assert decisions[V2].reason is Reason.OVERLAPPING_VERSIONS
    assert decisions[other].reason is Reason.ELIGIBLE
    assert evaluate(facts, BASELINE, date(2021, 1, 1))[key(DOC, 1)].reason is Reason.ELIGIBLE


def test_history_keeps_retired_superseded_and_future_versions_but_not_unusable_ones() -> None:
    retired = key("WI-031", 1)
    facts = [
        *superseded_at_release_1(),
        *in_force("WI-031", 1, date(2020, 5, 1)),
        end(retired, EndCause.RETIRED, date(2026, 11, 27), at=R2),
        *colliding_version_of("DOP-211", 2),
    ]

    history = history_versions(facts, R2)
    assert {V2, V3, retired} <= history.keys()
    assert key("DOP-211", 2) not in history


def colliding_version_of(doc_id: str, version: int) -> list[LifecycleFact]:
    version_key = key(doc_id, version)
    return [
        *recorded(doc_id, version, identity=COLLISION),
        start(version_key, date(2021, 9, 1)),
        open_end(version_key),
    ]


# --- Input errors ---------------------------------------------------------------------------


def test_duplicate_fact_ids_are_refused() -> None:
    facts = [*recorded(DOC, 2), start(V2, date(2025, 1, 1), fact_id="same")]
    facts.append(end(V2, EndCause.RETIRED, date(2026, 1, 1), fact_id="same"))

    with pytest.raises(LifecycleFactError, match="same"):
        lifecycle_at(facts, BASELINE)


def test_facts_about_an_unrecorded_version_are_refused() -> None:
    with pytest.raises(LifecycleFactError, match=V2):
        lifecycle_at([start(V2, date(2025, 1, 15))], BASELINE)


@pytest.mark.parametrize(
    "correction",
    [
        start(V2, date(2026, 1, 1), at=R1, corrects="missing"),
        start(V2, date(2026, 1, 1), at=R1, corrects="v3-start"),
        start(V2, date(2026, 1, 1), at=R1, corrects="v2-end"),
        start(V2, date(2026, 1, 1), corrects="v2-later-start"),
    ],
    ids=["missing target", "other version", "other kind", "target learned later"],
)
def test_corrections_must_target_an_earlier_fact_of_the_same_kind_and_version(
    correction: ValidityStart,
) -> None:
    facts: list[LifecycleFact] = [
        *recorded(DOC, 2),
        *recorded(DOC, 3),
        start(V3, date(2026, 12, 1), fact_id="v3-start"),
        end(V2, EndCause.RETIRED, date(2027, 1, 1), fact_id="v2-end"),
        start(V2, date(2025, 1, 1), at=R1, fact_id="v2-later-start"),
        correction,
    ]

    with pytest.raises(LifecycleFactError, match="correct"):
        lifecycle_at(facts, R3)


def test_end_corrections_must_keep_the_cause() -> None:
    facts: list[LifecycleFact] = [
        *recorded(DOC, 2),
        start(V2, date(2020, 1, 1)),
        end(V2, EndCause.EXPIRED, date(2026, 11, 27), fact_id="expiry"),
        end(V2, EndCause.RETIRED, date(2026, 12, 1), at=R1, corrects="expiry"),
    ]

    with pytest.raises(LifecycleFactError, match="correct"):
        lifecycle_at(facts, R1)


# --- D57: date eligibility is not citation eligibility --------------------------------------


def test_decisions_carry_no_citation_or_ocr_eligibility() -> None:
    names = {field.name for field in dataclasses.fields(EligibilityDecision)}
    names |= {field.name for field in dataclasses.fields(ValidityEnd)}

    assert not {name for name in names if "citation" in name or "ocr" in name}
    decision = decide(
        lifecycle_at(in_force(DOC, 2, date(2025, 1, 15)), BASELINE)[V2], date(2026, 1, 1)
    )
    assert decision.eligible
