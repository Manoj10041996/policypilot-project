"""Identity of document versions, derived from the Task 10 evidence (pure functions, no I/O).

``file_identity`` decides what one physical file is a location of. The identity ``(doc_id,
version)`` comes only from the Task 10 selections (``app.ingestion.reconciliation``): registry and
document agreeing, or one of them alone when the other is blank. Unverified OCR never selects an
identity (Task 10 / D57), a version written in a file name is never evidence (D61), and nothing is
invented: a file without complete evidence is ``unresolved`` and keeps whatever candidates exist.

One documented convention adds a candidate: the data guide lists ``EML-008``-style document IDs
for the email archive (``email/YYYY-MM/``), whose files are named ``EML-NNN <subject>.eml``. That
ID is recorded as a candidate with basis ``email_filename_convention`` only when the registry and
the document give no ID at all. No convention assigns a version to an email, so emails stay
unresolved and their canonical text is kept without a version key.

``combine_field`` merges one metadata field over every registry row of one version (a version can
have several locations). It selects nothing when any row is in conflict or the rows disagree.

``classify`` gives a provisional document type and authority tier from a fixed doc-ID prefix
table, following the architecture's order (policy > standard > procedure > job aid >
wiki/FAQ/email). It is a label only: nothing uses it to resolve conflicts yet.
"""

import re
from collections.abc import Sequence
from typing import Final, NamedTuple

from app.ingestion.inventory import RegistryRecord
from app.ingestion.metadata import MetadataField
from app.ingestion.reconciliation import (
    FieldReconciliation,
    Outcome,
    RegistryRowResult,
    RowStatus,
    SelectionBasis,
)
from app.storage.catalog_models import (
    DOC_ID,
    AuthorityTier,
    CatalogField,
    Classification,
    Confirmation,
    FieldEvidence,
    FieldValue,
    IdentityStatus,
    MappingIdentity,
    version_key,
)

EMAIL_FILE_NAME: Final = re.compile(
    r"^email/[0-9]{4}-[0-9]{2}/(?P<doc_id>EML-[0-9]{3}) [^/]*\.eml$"
)
EMAIL_BASIS: Final = "email_filename_convention"
WHOLE_NUMBER: Final = re.compile(r"^[1-9][0-9]*$")
CLASSIFICATION_BASIS: Final = "provisional: fixed doc_id prefix table v1; not used for conflicts"

# (prefix, document type, authority tier); a prefix matches the whole ID or the part before "-".
PREFIXES: Final[tuple[tuple[str, str, AuthorityTier], ...]] = (
    ("CPS-SOP", "procedure", AuthorityTier.PROCEDURE),
    ("CCC-MIN", "committee_minutes", AuthorityTier.UNCLASSIFIED),
    ("QA-RPT", "assurance_report", AuthorityTier.UNCLASSIFIED),
    ("POL", "policy", AuthorityTier.POLICY),
    ("DOP", "procedure", AuthorityTier.PROCEDURE),
    ("JA", "job_aid", AuthorityTier.JOB_AID),
    ("WI", "wiki_page", AuthorityTier.WIKI_FAQ_EMAIL),
    ("PAGE", "wiki_page", AuthorityTier.WIKI_FAQ_EMAIL),
    ("FAQ", "faq", AuthorityTier.WIKI_FAQ_EMAIL),
    ("EML", "email", AuthorityTier.WIKI_FAQ_EMAIL),
    ("TERMS", "customer_agreement", AuthorityTier.UNCLASSIFIED),
    ("MEMO", "memo", AuthorityTier.UNCLASSIFIED),
    ("OB", "ops_bulletin", AuthorityTier.UNCLASSIFIED),
    ("LTR", "letter_template", AuthorityTier.UNCLASSIFIED),
    ("CT", "assurance_report", AuthorityTier.UNCLASSIFIED),
    ("IA", "assurance_report", AuthorityTier.UNCLASSIFIED),
    ("RCSA", "assurance_report", AuthorityTier.UNCLASSIFIED),
    ("VDD", "assurance_report", AuthorityTier.UNCLASSIFIED),
    ("XLS", "spreadsheet", AuthorityTier.UNCLASSIFIED),
)
DISPUTING_OUTCOMES: Final = frozenset({Outcome.CONFLICT, Outcome.DOCUMENT_CONFLICT})


class RowEvidence(NamedTuple):
    """One registry row as supplied, and its Task 10 reconciliation result."""

    record: RegistryRecord
    result: RegistryRowResult


def _field(result: RegistryRowResult, field: MetadataField) -> FieldReconciliation:
    return next(item for item in result.fields if item.field is field)


def file_identity(path: str, rows: Sequence[RowEvidence]) -> MappingIdentity:
    """What the file at ``path`` is a location of, from its registry rows' Task 10 results.

    A resolved identity is not yet checked against other files claiming the same key; collisions
    are decided over the whole snapshot (``app.ingestion.catalog_build``).
    """
    if len(rows) > 1:
        return MappingIdentity(
            status=IdentityStatus.AMBIGUOUS_PATH, version_key=None, confirmation=None
        )
    if not rows or rows[0].result.status is not RowStatus.COMPARED:
        return MappingIdentity(
            status=IdentityStatus.UNRESOLVED, version_key=None, confirmation=None
        )

    result = rows[0].result
    doc = _field(result, MetadataField.DOC_ID)
    ver = _field(result, MetadataField.VERSION)
    doc_id, doc_basis = doc.selected_value, doc.selection_basis.value
    email = EMAIL_FILE_NAME.fullmatch(path)
    if doc_id is None and doc.outcome is Outcome.NEITHER and email:
        doc_id, doc_basis = email.group("doc_id"), EMAIL_BASIS
    number = ver.selected_value
    version = int(number) if number is not None and WHOLE_NUMBER.fullmatch(number) else None
    unresolved = MappingIdentity(
        status=IdentityStatus.UNRESOLVED,
        version_key=None,
        confirmation=None,
        doc_id_candidate=doc_id,
        doc_id_basis=doc_basis if doc_id is not None else None,
        version_candidate=version,
        version_basis=ver.selection_basis.value if version is not None else None,
    )
    if doc_id is None or version is None or len(doc_id) > 64 or not DOC_ID.fullmatch(doc_id):
        return unresolved
    agreed = doc.selection_basis is SelectionBasis.AGREEMENT
    agreed = agreed and ver.selection_basis is SelectionBasis.AGREEMENT
    return unresolved.model_copy(
        update={
            "status": IdentityStatus.RESOLVED,
            "version_key": version_key(doc_id, version),
            "confirmation": Confirmation.CONFIRMED if agreed else Confirmation.PROVISIONAL,
        }
    )


def _combine(
    field: CatalogField, evidence: list[FieldEvidence], disputed: bool, agreed: bool
) -> FieldValue:
    selected = {e.selected_value for e in evidence if e.selected_value is not None}
    if disputed or len(selected) > 1:
        return FieldValue(
            field=field,
            selected_value=None,
            confirmation=Confirmation.DISPUTED,
            evidence=tuple(evidence),
        )
    if not selected:
        return FieldValue(
            field=field,
            selected_value=None,
            confirmation=Confirmation.UNKNOWN,
            evidence=tuple(evidence),
        )
    return FieldValue(
        field=field,
        selected_value=selected.pop(),
        confirmation=Confirmation.CONFIRMED if agreed else Confirmation.PROVISIONAL,
        evidence=tuple(evidence),
    )


def combine_field(field: CatalogField, rows: Sequence[RowEvidence]) -> FieldValue:
    """One version's value for ``field`` over all its registry rows, with the evidence kept."""
    evidence: list[FieldEvidence] = []
    if field is CatalogField.SOURCE_SYSTEM:
        for record, _ in rows:
            system = record.source_system
            evidence.append(
                FieldEvidence(
                    row_number=record.row_number,
                    outcome="registry_value",
                    selection_basis="registry_only" if system.strip() else "none",
                    selected_value=system.strip() or None,
                    registry_raw=system,
                )
            )
        return _combine(field, evidence, disputed=False, agreed=False)

    metadata_field = MetadataField(field.value)
    disputed = agreed = False
    for record, result in rows:
        raw: str = getattr(record, field.value)
        if result.status is not RowStatus.COMPARED:
            evidence.append(
                FieldEvidence(
                    row_number=record.row_number,
                    outcome=result.status.value,
                    selection_basis=SelectionBasis.NONE.value,
                    selected_value=None,
                    registry_raw=raw,
                )
            )
            continue
        item = _field(result, metadata_field)
        disputed = disputed or item.outcome in DISPUTING_OUTCOMES
        agreed = agreed or item.selection_basis is SelectionBasis.AGREEMENT
        evidence.append(
            FieldEvidence(
                row_number=record.row_number,
                outcome=item.outcome.value,
                selection_basis=item.selection_basis.value,
                selected_value=item.selected_value,
                registry_raw=raw,
            )
        )
    return _combine(field, evidence, disputed=disputed, agreed=agreed)


def classify(doc_id: str) -> Classification:
    """Provisional document type and authority tier from the document ID's prefix."""
    for prefix, document_type, tier in PREFIXES:
        if doc_id == prefix or doc_id.startswith(prefix + "-"):
            return Classification(
                document_type=document_type, authority_tier=tier, basis=CLASSIFICATION_BASIS
            )
    return Classification(
        document_type="unclassified",
        authority_tier=AuthorityTier.UNCLASSIFIED,
        basis=CLASSIFICATION_BASIS,
    )
