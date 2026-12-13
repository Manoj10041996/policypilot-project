"""The coverage report: every version and every file is accounted for, with its reasons."""

from datetime import date

from app.lifecycle.baseline import BaselineInventory, InventoryFile, derive_baseline_facts
from app.lifecycle.coverage import Category, build_coverage
from app.storage.catalog_models import Confirmation, IdentityStatus, VersionIdentityState
from tests.unit.test_lifecycle_corpus import D1, D2, file, old, version

PROVISIONAL = Confirmation.PROVISIONAL


def report():  # type: ignore[no-untyped-def]
    versions = (
        version("A-1", 1, D1),  # confirmed start and open end
        old("B-1", 1, D1),
        version("B-1", 2, D2),  # B-1 v1 ends by inference: provisional
        version("C-1", 1, None),  # unresolved: no start
        version("D-1", 1, D1, identity=VersionIdentityState.COLLISION),  # blocked
    )
    files = (
        *(file(f"{v.doc_id}@v{v.version}") for v in versions),
        InventoryFile("mail/EML-1.eml", None, None, IdentityStatus.UNRESOLVED, "EML-1"),
    )
    inventory = BaselineInventory(versions, files, {})
    return build_coverage(inventory, derive_baseline_facts(inventory))


def test_each_version_is_in_exactly_one_category() -> None:
    result = report()
    categories = {v.version_key: v.category for v in result.versions}
    # the unread e-mail withholds every open end and inference (fail closed)
    assert categories == {
        "A-1@v1": Category.UNRESOLVED,
        "B-1@v1": Category.UNRESOLVED,
        "B-1@v2": Category.UNRESOLVED,
        "C-1@v1": Category.UNRESOLVED,
        "D-1@v1": Category.BLOCKED,
    }
    assert sum(result.counts.values()) == len(result.versions) == 5
    blocked = next(v for v in result.versions if v.version_key == "D-1@v1")
    assert any("identity collision" in reason for reason in blocked.reasons)


def test_confirmed_and_provisional_are_kept_apart_with_basis_and_reasons() -> None:
    versions = (version("A-1", 1, D1), old("B-1", 1, D1), version("B-1", 2, D2))
    files = tuple(file(f"{v.doc_id}@v{v.version}") for v in versions)
    inventory = BaselineInventory(versions, files, {})
    by_key = {
        v.version_key: v
        for v in build_coverage(inventory, derive_baseline_facts(inventory)).versions
    }
    assert by_key["A-1@v1"].category is Category.CONFIRMED
    assert by_key["A-1@v1"].end.kind == "open"
    inferred = by_key["B-1@v1"]
    assert inferred.category is Category.PROVISIONAL
    assert (inferred.end.kind, inferred.end.date, inferred.end.confidence) == (
        "superseded",
        date(2022, 3, 1),
        "provisional",
    )
    assert "inferred" in inferred.end.basis and inferred.start.confidence == "established"


def test_every_file_is_listed_and_none_is_dropped() -> None:
    result = report()
    assert len(result.files) == 6
    stray = next(f for f in result.files if f.path == "mail/EML-1.eml")
    assert (stray.version_key, stray.category) == (None, Category.BLOCKED)
    assert "unresolved" in stray.reason
    assert result.accounted


def test_the_report_says_why_a_version_is_unresolved() -> None:
    missing = next(v for v in report().versions if v.version_key == "C-1@v1")
    assert missing.start.kind == "unknown" and missing.start.date is None
    assert any("effective date is unknown" in reason for reason in missing.reasons)
