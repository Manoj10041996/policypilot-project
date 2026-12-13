"""Applying releases to staged copies of the catalog: history, dates and safe publication.

Everything runs on the synthetic corpus of ``release_builders``; the real catalog builder makes the
baseline and the real eligibility engine reads the published states.
"""

import shutil
from datetime import date
from pathlib import Path

import pytest

from app.ingestion.sample_indexing import read_journal
from app.lifecycle import apply as apply_module
from app.lifecycle.apply import ApplyError, ApplyResult, apply_release
from app.lifecycle.eligibility import Reason, evaluate
from app.lifecycle.facts import BASELINE, Checkpoint
from app.lifecycle.release_facts import state_checkpoint, state_facts
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import CloseReason, Confirmation
from tests.unit import release_builders as build
from tests.unit.async_helpers import run_async

V1, V2, V3 = f"{build.SOP}@v1", f"{build.SOP}@v2", f"{build.SOP}@v3"
OB1, OB2 = f"{build.BULLETIN}@v1", f"{build.BULLETIN}@v2"


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build.build_baseline(tmp_path_factory.mktemp("baseline"))


@pytest.fixture
def releases(tmp_path: Path) -> Path:
    return tmp_path / "changes"


@pytest.fixture
def state_root(tmp_path: Path) -> Path:
    return tmp_path / "state"


def apply(directory: Path, state_root: Path, baseline: Path) -> ApplyResult:
    return run_async(apply_release(directory, state_root=state_root, baseline_catalog=baseline))


def reasons(
    state_root: Path, release: int, as_of: date, checkpoint: Checkpoint | None = None
) -> dict[str, Reason]:
    with VersionCatalog.open(state_root / f"release_{release}" / "state.sqlite") as catalog:
        known = checkpoint or state_checkpoint(catalog)
        decisions = evaluate(state_facts(catalog), known, as_of)
    return {key: decision.reason for key, decision in decisions.items()}


def published(state_root: Path) -> list[str]:
    return sorted(p.name for p in state_root.glob("release_*"))


# --- upserts --------------------------------------------------------------------------------------


def test_an_upsert_publishes_a_new_state_and_leaves_the_baseline_alone(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    before = baseline.read_bytes()

    result = apply(build.release_one(releases), state_root, baseline)

    assert (result.outcome, result.release, result.checkpoint) == ("applied", 1, "release_1")
    assert [(e.event_id, e.version_key, e.outcome) for e in result.events] == [
        ("evt_1", V3, "applied"),
        ("evt_2", OB1, "applied"),
    ]
    assert published(state_root) == ["release_1"]
    assert baseline.read_bytes() == before


def test_a_new_version_does_not_overwrite_history(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)

    with VersionCatalog.open(state_root / "release_1" / "state.sqlite") as catalog:
        assert [v.record.version for v in catalog.versions(build.SOP)] == [1, 2, 3]
        assert "Current steps." in catalog.document(V2).canonical_text
        assert "New steps." in catalog.document(V3).canonical_text
        history = catalog.path_history(build.SOP_PATH)
        assert [(m.version_key, m.close_reason) for m in history] == [
            (V2, CloseReason.REPLACED_AT_PATH),
            (V3, None),
        ]
        assert [link.to_key for link in catalog.lineage(V3)] == [V2]
        catalog.check_integrity()


@pytest.mark.parametrize(
    ("as_of", "old", "new"),
    [
        (date(2026, 11, 30), Reason.ELIGIBLE, Reason.NOT_YET_EFFECTIVE),
        (date(2026, 12, 1), Reason.SUPERSEDED, Reason.ELIGIBLE),
    ],
)
def test_a_future_effective_version_applies_only_from_its_date(
    releases: Path, state_root: Path, baseline: Path, as_of: date, old: Reason, new: Reason
) -> None:
    apply(build.release_one(releases), state_root, baseline)

    found = reasons(state_root, 1, as_of)

    assert (found[V1], found[V2], found[V3]) == (Reason.SUPERSEDED, old, new)


def test_the_baseline_checkpoint_of_a_release_state_knows_nothing_of_the_release(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)

    found = reasons(state_root, 1, date(2026, 12, 1), BASELINE)

    assert found[V2] is Reason.ELIGIBLE
    assert V3 not in found and OB1 not in found


def test_a_new_document_applies_from_the_event_date(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)

    assert reasons(state_root, 1, date(2026, 11, 24))[OB1] is Reason.NOT_YET_EFFECTIVE
    assert reasons(state_root, 1, date(2026, 11, 25))[OB1] is Reason.ELIGIBLE
    with VersionCatalog.open(state_root / "release_1" / "state.sqlite") as catalog:
        stored = catalog.version(OB1)
        assert stored is not None
        assert stored.record.valid_from == "2026-11-25"
        assert stored.record.identity_state.value == "confirmed"


def test_a_stated_date_that_differs_from_the_event_is_reported_not_used(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    data = build.page(build.BULLETIN, 1, "Raised.", effective="2026-12-01")
    directory = build.write_release(
        releases,
        "release-01_2026-11-25",
        [build.upsert("e1", build.BULLETIN, 1, "2026-11-25", build.BULLETIN_PATH, data)],
    )

    result = apply(directory, state_root, baseline)

    assert "2026-12-01" in " ".join(result.events[0].notes)
    assert reasons(state_root, 1, date(2026, 11, 25))[OB1] is Reason.ELIGIBLE
    with VersionCatalog.open(state_root / "release_1" / "state.sqlite") as catalog:
        stored = catalog.version(OB1)
        assert stored is not None
        assert stored.record.valid_from == "2026-11-25"
        assert stored.record.fields[2].confirmation is Confirmation.PROVISIONAL


def test_a_later_release_builds_on_the_earlier_one(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)
    second = build.write_release(
        releases,
        "release-02_2026-11-27",
        [
            build.upsert(
                "evt_3",
                build.BULLETIN,
                2,
                "2026-11-27",
                build.BULLETIN_PATH,
                build.page(build.BULLETIN, 2, "Scope corrected."),
                supersedes=(build.BULLETIN, 1),
            )
        ],
    )

    result = apply(second, state_root, baseline)

    assert result.checkpoint == "release_2"
    day = date(2026, 11, 27)
    assert (reasons(state_root, 2, day)[OB1], reasons(state_root, 2, day)[OB2]) == (
        Reason.SUPERSEDED,
        Reason.ELIGIBLE,
    )
    earlier = reasons(state_root, 2, day, Checkpoint(1))
    assert earlier[OB1] is Reason.ELIGIBLE and OB2 not in earlier


# --- rejected releases publish nothing ------------------------------------------------------------


def one_event(
    releases: Path, event: dict[str, object], name: str = "release-01_2026-11-25"
) -> Path:
    return build.write_release(releases, name, [event])


@pytest.mark.parametrize(
    ("event", "message"),
    [
        pytest.param(
            build.upsert(
                "e1", build.SOP, 4, "2026-12-01", build.SOP_PATH, build.page(build.SOP, 3, "x")
            ),
            "version",
            id="the document names another version",
        ),
        pytest.param(
            build.upsert(
                "e1",
                build.SOP,
                2,
                "2025-01-15",
                build.SOP_PATH,
                build.page(build.SOP, 2, "Rewritten."),
            ),
            "other content",
            id="same identity, other content",
        ),
        pytest.param(
            build.upsert(
                "e1",
                build.SOP,
                3,
                "2026-12-01",
                build.SOP_PATH,
                build.page(build.SOP, 3, "x"),
                supersedes=(build.SOP, 9),
            ),
            "not in the catalog",
            id="supersedes an unknown version",
        ),
        pytest.param(
            build.upsert("e1", build.SOP, 3, "2026-12-01", "wiki/lib/sop.docx", b"not a document"),
            "cannot be parsed",
            id="unreadable payload",
        ),
        pytest.param(
            build.upsert(
                "e1", "OB-901", 1, "2026-11-25", build.SOP_PATH, build.page("OB-901", 1, "x")
            ),
            "holds",
            id="path held by another document",
        ),
    ],
)
def test_an_unsupported_change_rejects_the_whole_release(
    releases: Path, state_root: Path, baseline: Path, event: dict[str, object], message: str
) -> None:
    good = build.upsert(
        "e0",
        build.BULLETIN,
        1,
        "2026-11-25",
        build.BULLETIN_PATH,
        build.page(build.BULLETIN, 1, "Fine."),
    )
    directory = build.write_release(releases, "release-01_2026-11-25", [good, event])

    with pytest.raises(ApplyError, match=message):
        apply(directory, state_root, baseline)

    assert published(state_root) == []


def test_releases_apply_in_order(releases: Path, state_root: Path, baseline: Path) -> None:
    with pytest.raises(ApplyError, match="release 1"):
        apply(build.release_two(releases), state_root, baseline)
    assert published(state_root) == []


def test_a_missing_baseline_catalog_is_refused(
    releases: Path, state_root: Path, tmp_path: Path
) -> None:
    with pytest.raises(ApplyError, match="baseline catalog"):
        apply(build.release_one(releases), state_root, tmp_path / "absent.sqlite")
    assert not (tmp_path / "absent.sqlite").exists()


# --- retirement -----------------------------------------------------------------------------------

WI1, DOP2, POL1 = f"{build.WIKI}@v1", f"{build.DOP}@v2", "POL-900@v1"


def apply_two(releases: Path, state_root: Path, baseline: Path) -> ApplyResult:
    apply(build.release_one(releases), state_root, baseline)
    return apply(build.release_two(releases), state_root, baseline)


@pytest.mark.parametrize(
    ("as_of", "reason"),
    [(date(2026, 11, 26), Reason.ELIGIBLE), (date(2026, 11, 27), Reason.RETIRED)],
)
def test_a_retired_version_stops_applying_on_its_date(
    releases: Path, state_root: Path, baseline: Path, as_of: date, reason: Reason
) -> None:
    apply_two(releases, state_root, baseline)

    assert reasons(state_root, 2, as_of)[WI1] is reason


def test_retirement_keeps_the_text_and_the_file_for_history(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply_two(releases, state_root, baseline)

    with VersionCatalog.open(state_root / "release_2" / "state.sqlite") as catalog:
        assert "fraud referrals" in catalog.document(WI1).canonical_text
        current = catalog.current_mapping(build.WIKI_PATH)
        assert current is not None and current.version_key == WI1
    # Before the retirement is known: the wiki page states no status, so its end is unknown.
    assert reasons(state_root, 2, date(2026, 11, 26), Checkpoint(1))[WI1] is Reason.END_UNKNOWN


# --- deletion -------------------------------------------------------------------------------------


def test_a_delete_without_a_document_id_is_resolved_by_its_path(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    result = apply_two(releases, state_root, baseline)

    deletion = result.events[2]
    assert (deletion.action, deletion.version_key) == ("DELETE", DOP2)
    with VersionCatalog.open(state_root / "release_2" / "state.sqlite") as catalog:
        gone = catalog.path_history(build.DOP_COPY)
        assert [m.close_reason for m in gone] == [CloseReason.REMOVED_FROM_PATH]
        assert catalog.current_mapping(build.DOP_COPY) is None
        assert catalog.current_mapping(build.DOP_OFFICIAL) is not None


def test_deleting_one_copy_does_not_lift_the_identity_collision(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply_two(releases, state_root, baseline)

    assert reasons(state_root, 2, date(2026, 11, 27))[DOP2] is Reason.IDENTITY_COLLISION


def test_deleting_the_only_copy_removes_the_version_as_evidence(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    directory = build.write_release(
        releases,
        "release-01_2026-11-25",
        [build.delete("e1", "2026-11-25", build.POLICY_PATH)],
    )

    apply(directory, state_root, baseline)

    day = date(2025, 6, 1)  # before the deletion: history does not bring it back
    assert reasons(state_root, 1, day)[POL1] is Reason.NO_AVAILABLE_SOURCE
    assert reasons(state_root, 1, day, BASELINE)[POL1] is Reason.ELIGIBLE


def test_a_delete_naming_a_version_deletes_every_location_of_it(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    event = {**build.delete("e1", "2026-11-25", build.DOP_COPY), "doc_id": build.DOP, "version": 2}

    apply(one_event(releases, event), state_root, baseline)

    assert reasons(state_root, 1, date(2026, 11, 25))[DOP2] is Reason.DELETED
    with VersionCatalog.open(state_root / "release_1" / "state.sqlite") as catalog:
        assert catalog.current_mapping(build.DOP_COPY) is None
        assert catalog.current_mapping(build.DOP_OFFICIAL) is None


@pytest.mark.parametrize(
    ("event", "message"),
    [
        pytest.param(
            build.delete("e1", "2026-11-25", "wiki/lib/absent.html"),
            "holds nothing",
            id="delete of an unknown path",
        ),
        pytest.param(
            build.delete("e1", "2026-12-25", build.POLICY_PATH),
            "future",
            id="future-dated delete",
        ),
        pytest.param(
            {
                **build.delete("e1", "2026-11-25", build.POLICY_PATH),
                "doc_id": build.WIKI,
                "version": 1,
            },
            "does not hold",
            id="delete naming another version",
        ),
        pytest.param(
            build.retire("e1", build.WIKI, 1, "2026-11-27", build.POLICY_PATH),
            "does not hold",
            id="retire of another path",
        ),
        pytest.param(
            build.retire("e1", build.WIKI, 7, "2026-11-27", build.WIKI_PATH),
            "does not hold",
            id="retire of an unknown version",
        ),
    ],
)
def test_an_unclear_retirement_or_deletion_rejects_the_release(
    releases: Path, state_root: Path, baseline: Path, event: dict[str, object], message: str
) -> None:
    with pytest.raises(ApplyError, match=message):
        apply(one_event(releases, event), state_root, baseline)

    assert published(state_root) == []


# --- replay and recovery --------------------------------------------------------------------------


def state_bytes(state_root: Path, release: int) -> bytes:
    return (state_root / f"release_{release}" / "state.sqlite").read_bytes()


def journal(state_root: Path) -> list[tuple[str, str]]:
    return [(e.version_key, e.event) for e in read_journal(state_root / "journal.jsonl")]


def leftovers(state_root: Path) -> list[str]:
    return sorted(p.name for p in state_root.glob(".staging-*"))


ONE, TWO = "release-01_2026-11-25", "release-02_2026-11-27"


def test_replaying_a_published_release_writes_nothing(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    directory = build.release_one(releases)
    first = apply(directory, state_root, baseline)
    before = state_bytes(state_root, 1)

    again = apply(directory, state_root, baseline)

    assert again.outcome == "unchanged"
    assert again.events == first.events
    assert state_bytes(state_root, 1) == before
    assert journal(state_root)[-1] == (ONE, "skipped")


def test_an_earlier_release_can_be_replayed_after_a_later_one(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply_two(releases, state_root, baseline)

    assert apply(releases / ONE, state_root, baseline).outcome == "unchanged"


def test_changed_content_under_an_applied_release_is_refused(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)
    before = state_bytes(state_root, 1)
    data = build.page(build.BULLETIN, 1, "Different.")
    changed = build.write_release(
        releases / "other",
        ONE,
        [build.upsert("evt_2", build.BULLETIN, 1, "2026-11-25", build.BULLETIN_PATH, data)],
    )

    with pytest.raises(ApplyError, match="different content"):
        apply(changed, state_root, baseline)

    assert state_bytes(state_root, 1) == before


def test_a_state_built_on_a_rebuilt_earlier_state_is_not_called_unchanged(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply_two(releases, state_root, baseline)
    shutil.rmtree(state_root / "release_1")
    data = build.page(build.BULLETIN, 1, "Different.")
    rebuilt = build.write_release(
        releases / "other",
        ONE,
        [build.upsert("evt_2", build.BULLETIN, 1, "2026-11-25", build.BULLETIN_PATH, data)],
    )
    apply(rebuilt, state_root, baseline)

    with pytest.raises(ApplyError, match="different history"):
        apply(releases / TWO, state_root, baseline)


@pytest.mark.parametrize("step", ["_delete", "_write_report", "_publish"])
def test_an_interrupted_release_leaves_the_previous_state_and_a_rerun_finishes_it(
    releases: Path,
    state_root: Path,
    baseline: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
) -> None:
    apply(build.release_one(releases), state_root, baseline)
    second = build.release_two(releases)
    before = state_bytes(state_root, 1)

    def crash(*args: object, **kwargs: object) -> None:
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(apply_module, step, crash)
        with pytest.raises(OSError, match="interrupted"):
            apply(second, state_root, baseline)

    assert published(state_root) == ["release_1"]
    assert state_bytes(state_root, 1) == before
    assert leftovers(state_root) == []

    assert apply(second, state_root, baseline).outcome == "applied"
    assert [e for e in journal(state_root) if e[0] == TWO] == [
        (TWO, "started"),
        (TWO, "failed"),
        (TWO, "started"),
        (TWO, "processed"),
    ]


def test_a_staging_folder_left_by_a_killed_run_is_discarded(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    stale = state_root / ".staging-release_1-deadbeef"
    stale.mkdir(parents=True)
    (stale / "state.sqlite").write_bytes(b"half written")

    assert apply(build.release_one(releases), state_root, baseline).outcome == "applied"
    assert leftovers(state_root) == []


def test_an_event_delivered_again_in_a_later_release_changes_nothing(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)
    bulletin = build.page(build.BULLETIN, 1, "Threshold raised.")
    event = build.upsert("evt_2", build.BULLETIN, 1, "2026-11-25", build.BULLETIN_PATH, bulletin)
    second = build.write_release(releases, TWO, [event])

    result = apply(second, state_root, baseline)

    assert [e.outcome for e in result.events] == ["duplicate_event"]
    with VersionCatalog.open(state_root / "release_2" / "state.sqlite") as catalog:
        assert len(catalog.versions(build.BULLETIN)) == 1
        assert len(catalog.release_events()) == 2
    assert reasons(state_root, 2, date(2026, 11, 25))[OB1] is Reason.ELIGIBLE


def test_a_reused_event_id_with_other_content_is_refused(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    apply(build.release_one(releases), state_root, baseline)
    second = build.write_release(
        releases, TWO, [build.delete("evt_2", "2026-11-25", "wiki/x.html")]
    )

    with pytest.raises(ApplyError, match="already used"):
        apply(second, state_root, baseline)


# --- a version delivered again under a new event ------------------------------------------------


def policy_again(event_id: str, **extra: object) -> dict[str, object]:
    """The baseline policy's own bytes, delivered by a release."""
    data = build.BASELINE_PAGES[build.POLICY_PATH][0]
    event = build.upsert(event_id, "POL-900", 1, "2024-01-01", build.POLICY_PATH, data)
    return {**event, **extra}


def test_identical_content_delivered_again_adds_no_second_version(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    result = apply(one_event(releases, policy_again("e1")), state_root, baseline)

    assert [e.outcome for e in result.events] == ["already_present"]
    assert reasons(state_root, 1, date(2025, 6, 1))[POL1] is Reason.ELIGIBLE


def test_a_repeat_delivery_cannot_add_a_supersession(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    event = policy_again("e1", supersedes={"doc_id": build.WIKI, "version": 1})

    with pytest.raises(ApplyError, match="already exists"):
        apply(one_event(releases, event), state_root, baseline)


def test_a_version_deleted_by_name_does_not_come_back(
    releases: Path, state_root: Path, baseline: Path
) -> None:
    named = {**build.delete("e1", "2026-11-25", build.POLICY_PATH), "doc_id": "POL-900"}
    apply(one_event(releases, {**named, "version": 1}), state_root, baseline)
    second = one_event(releases, policy_again("e2"), "release-02_2026-11-27")

    with pytest.raises(ApplyError, match="was deleted"):
        apply(second, state_root, baseline)
