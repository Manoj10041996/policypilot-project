"""Identity rules for the version catalog: pure functions, no database.

The logical identity of a document version is ``(doc_id, version)``; a file path is only a locator
and a SHA-256 identifies bytes, not identity. Identity comes from the Task 10 selections, never from
a version written in a file name, and nothing is invented when the evidence is missing.
"""

import pytest

from app.ingestion.identity import classify, combine_field, file_identity
from app.storage.catalog_models import (
    AuthorityTier,
    CatalogField,
    Confirmation,
    IdentityStatus,
    version_key,
)
from tests.unit.catalog_builders import compared, controlled_document, not_compared, registry

POLICY = "policy-portal/Policies/POL-001 Consumer Error Resolution Policy v3.pdf"
COPY = "shared-drive/S_CPS_Disputes/Legacy/Error Resolution Policy 2022 (copy).pdf"
POL_V3 = controlled_document(("Document ID", "POL-001"), ("Version", "3"))


# --- Keys ----------------------------------------------------------------------------------------


def test_version_key_joins_doc_id_and_version() -> None:
    assert version_key("POL-001", 3) == "POL-001@v3"


@pytest.mark.parametrize(("doc_id", "version"), [("POL 001", 1), ("POL@001", 1), ("POL-001", 0)])
def test_version_key_rejects_invalid_parts(doc_id: str, version: int) -> None:
    with pytest.raises(ValueError):
        version_key(doc_id, version)


# --- One file ------------------------------------------------------------------------------------


def test_registry_and_document_agreeing_give_a_confirmed_identity() -> None:
    row = compared(registry(POLICY, 1, doc_id="POL-001", version="3"), POL_V3)
    identity = file_identity(POLICY, [row])
    assert identity.status is IdentityStatus.RESOLVED
    assert identity.version_key == "POL-001@v3"
    assert identity.confirmation is Confirmation.CONFIRMED
    assert (identity.doc_id_basis, identity.version_basis) == ("agreement", "agreement")


def test_document_derived_identity_with_blank_registry_is_provisional() -> None:
    row = compared(registry(COPY, 2), POL_V3)  # registry doc_id and version blank
    identity = file_identity(COPY, [row])
    assert identity.status is IdentityStatus.RESOLVED
    assert identity.version_key == "POL-001@v3"
    assert identity.confirmation is Confirmation.PROVISIONAL
    assert (identity.doc_id_basis, identity.version_basis) == ("document_only", "document_only")


def test_several_registry_rows_for_one_path_resolve_nothing() -> None:
    path = "sharepoint/Disputes Ops Library/Reference/Approval Authority Matrix.xlsx"
    rows = [
        compared(registry(path, 1, doc_id="XLS-APPROVAL", version="1"), POL_V3, ambiguous=True),
        compared(registry(path, 2, doc_id="XLS-APPROVAL", version="2"), POL_V3, ambiguous=True),
    ]
    identity = file_identity(path, rows)
    assert identity.status is IdentityStatus.AMBIGUOUS_PATH
    assert identity.version_key is None
    assert identity.doc_id_candidate is None and identity.version_candidate is None


def test_file_name_version_is_never_identity_evidence() -> None:
    path = "wiki/OpsWiki/_page-history/some-page-v1.html"
    row = compared(registry(path, 1, doc_id="WI-041"), controlled_document(("Owner", "X")))
    identity = file_identity(path, [row])
    assert identity.status is IdentityStatus.UNRESOLVED
    assert identity.doc_id_candidate == "WI-041"
    assert identity.version_candidate is None


def test_email_id_comes_from_the_documented_file_name_convention_without_a_version() -> None:
    path = "email/2022-06/EML-008 Wire claim mistakenly opened as Reg E.eml"
    row = compared(registry(path, 1), controlled_document(("Owner", "X")))
    identity = file_identity(path, [row])
    assert identity.status is IdentityStatus.UNRESOLVED
    assert identity.doc_id_candidate == "EML-008"
    assert identity.doc_id_basis == "email_filename_convention"
    assert identity.version_candidate is None  # no documented convention assigns a version


@pytest.mark.parametrize(
    "path",
    [
        "shared-drive/S_CPS_Disputes/EML-008 copy.eml",  # not in the email system folder
        "email/2022-06/Re EML-008 Wire claim.eml",  # the ID does not start the name
        "email/EML-008 Wire claim.eml",  # no YYYY-MM folder
        "email/2022-06/EML-0081 Wire claim.eml",  # not exactly three digits
    ],
)
def test_email_convention_applies_only_to_its_documented_shape(path: str) -> None:
    row = compared(registry(path, 1), controlled_document(("Owner", "X")))
    assert file_identity(path, [row]).doc_id_candidate is None


def test_unregistered_file_is_unresolved() -> None:
    identity = file_identity("wiki/OpsWiki/stray.html", [])
    assert identity.status is IdentityStatus.UNRESOLVED
    assert identity.doc_id_candidate is None


def test_row_whose_document_was_not_compared_is_unresolved() -> None:
    row = not_compared(registry(POLICY, 1, doc_id="POL-001", version="3"), "parse failed")
    identity = file_identity(POLICY, [row])
    assert identity.status is IdentityStatus.UNRESOLVED
    assert identity.version_key is None


def test_invalid_selected_doc_id_is_not_turned_into_a_key() -> None:
    row = compared(
        registry(POLICY, 1, doc_id="POL_001", version="3"),
        controlled_document(("Version", "3")),
    )
    identity = file_identity(POLICY, [row])
    assert identity.status is IdentityStatus.UNRESOLVED
    assert identity.doc_id_candidate == "POL_001"


# --- Fields combined across the rows of one version ---------------------------------------------


def test_agreeing_field_is_confirmed() -> None:
    row = compared(
        registry(POLICY, 1, doc_id="POL-001", version="3", effective_date="2022-03-01"),
        controlled_document(
            ("Document ID", "POL-001"), ("Version", "3"), ("Effective Date", "2022-03-01")
        ),
    )
    value = combine_field(CatalogField.EFFECTIVE_DATE, [row])
    assert (value.selected_value, value.confirmation) == ("2022-03-01", Confirmation.CONFIRMED)
    assert value.evidence[0].row_number == 1
    assert value.evidence[0].outcome == "agree"
    assert value.evidence[0].registry_raw == "2022-03-01"


def test_single_source_field_is_provisional() -> None:
    row = compared(registry(POLICY, 1, doc_id="POL-001", version="3", status="active"), POL_V3)
    value = combine_field(CatalogField.STATUS, [row])
    assert (value.selected_value, value.confirmation) == ("active", Confirmation.PROVISIONAL)


def test_unknown_field_stays_unknown_and_is_never_defaulted() -> None:
    row = compared(registry(POLICY, 1, doc_id="POL-001", version="3"), POL_V3)
    status = combine_field(CatalogField.STATUS, [row])
    effective = combine_field(CatalogField.EFFECTIVE_DATE, [row])
    assert (status.selected_value, status.confirmation) == (None, Confirmation.UNKNOWN)
    assert (effective.selected_value, effective.confirmation) == (None, Confirmation.UNKNOWN)


def test_conflict_in_any_row_disputes_the_field() -> None:
    conflict = compared(
        registry(POLICY, 1, doc_id="POL-001", version="3", status="superseded"),
        controlled_document(("Document ID", "POL-001"), ("Version", "3"), ("Status", "Active")),
    )
    copy = compared(
        registry(COPY, 2),
        controlled_document(("Document ID", "POL-001"), ("Version", "3"), ("Status", "Active")),
    )
    value = combine_field(CatalogField.STATUS, [conflict, copy])
    assert (value.selected_value, value.confirmation) == (None, Confirmation.DISPUTED)
    assert {e.row_number for e in value.evidence} == {1, 2}


def test_different_selections_across_locations_dispute_the_field() -> None:
    first = compared(registry(POLICY, 1, doc_id="POL-001", version="3", owner="A B"), POL_V3)
    second = compared(registry(COPY, 2, doc_id="POL-001", version="3", owner="C D"), POL_V3)
    value = combine_field(CatalogField.OWNER, [first, second])
    assert (value.selected_value, value.confirmation) == (None, Confirmation.DISPUTED)


def test_source_system_comes_from_the_registry_values() -> None:
    first = compared(registry(POLICY, 1, doc_id="JA-121", source_system="OpsWiki"), POL_V3)
    second = compared(registry(COPY, 2, doc_id="JA-121", source_system="SharePoint"), POL_V3)
    one = combine_field(CatalogField.SOURCE_SYSTEM, [first])
    assert (one.selected_value, one.confirmation) == ("OpsWiki", Confirmation.PROVISIONAL)
    both = combine_field(CatalogField.SOURCE_SYSTEM, [first, second])
    assert (both.selected_value, both.confirmation) == (None, Confirmation.DISPUTED)


# --- Provisional classification -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("doc_id", "document_type", "tier"),
    [
        ("POL-001", "policy", AuthorityTier.POLICY),
        ("CPS-SOP-211", "procedure", AuthorityTier.PROCEDURE),
        ("DOP-211", "procedure", AuthorityTier.PROCEDURE),
        ("JA-121", "job_aid", AuthorityTier.JOB_AID),
        ("WI-031", "wiki_page", AuthorityTier.WIKI_FAQ_EMAIL),
        ("FAQ-QS-01", "faq", AuthorityTier.WIKI_FAQ_EMAIL),
        ("PAGE-HOME", "wiki_page", AuthorityTier.WIKI_FAQ_EMAIL),
        ("EML-008", "email", AuthorityTier.WIKI_FAQ_EMAIL),
        ("TERMS-DAA", "customer_agreement", AuthorityTier.UNCLASSIFIED),
        ("MEMO-2026-11", "memo", AuthorityTier.UNCLASSIFIED),
        ("XLS-APPROVAL", "spreadsheet", AuthorityTier.UNCLASSIFIED),
        ("SCR-01", "unclassified", AuthorityTier.UNCLASSIFIED),
        ("POLICY-X", "unclassified", AuthorityTier.UNCLASSIFIED),  # prefix must be a whole part
    ],
)
def test_classification_is_a_fixed_provisional_prefix_table(
    doc_id: str, document_type: str, tier: AuthorityTier
) -> None:
    classification = classify(doc_id)
    assert (classification.document_type, classification.authority_tier) == (document_type, tier)
    assert classification.basis.startswith("provisional")
