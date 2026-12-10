"""Explicit lineage links from canonical text (Task 18): code only, no model, no inference.

Documents are hand-made with the parsers' own ``assemble`` (``metadata_builders``), so offsets and
blocks are real. Nothing is read from the supplied corpus.
"""

import hashlib

import pytest

from app.knowledge_graph.lineage import extract_lineage
from app.knowledge_graph.models import (
    GraphLink,
    Relation,
    TargetKind,
    UnresolvedReason,
    verify_link,
)
from tests.unit.metadata_builders import document, para, row

KNOWN_VERSIONS = frozenset(
    {"DOP-201@v1", "DOP-201@v2", "CPS-SOP-211@v1", "CPS-SOP-211@v2", "POL-001@v1", "POL-001@v2"}
)
KNOWN_DOCUMENTS = frozenset({"DOP-201", "CPS-SOP-211", "POL-001"})


def extract(source_key: str, *rows: tuple[str, str], ocr: bool = False):  # type: ignore[no-untyped-def]
    doc = document(
        para("Document control"), *[row(k, v, index=i) for i, (k, v) in enumerate(rows)], ocr=ocr
    )
    return doc, extract_lineage(source_key, doc, KNOWN_VERSIONS, KNOWN_DOCUMENTS)


def only_link(result) -> GraphLink:  # type: ignore[no-untyped-def]
    assert result.unresolved == ()
    assert len(result.links) == 1
    return result.links[0]


def test_replaces_a_document_links_to_the_document_not_a_guessed_version() -> None:
    doc, result = extract("CPS-SOP-211@v1", ("Replaces", "DOP-201"))
    link = only_link(result)
    assert link.relation is Relation.REPLACES
    assert link.target_kind is TargetKind.DOCUMENT
    assert link.target_doc_id == "DOP-201"
    assert link.target_version is None
    assert link.quote == "Replaces | DOP-201"
    assert doc.canonical_text[link.start : link.end] == link.quote


@pytest.mark.parametrize(
    ("value", "doc_id", "version"),
    [
        ("CPS-SOP-211 v1.0 dated 2023-06-05", "CPS-SOP-211", 1),
        ("POL-001 v1.0, effective 2017-03-01", "POL-001", 1),
        ("DOP-201 v2 (2019-04-01)", "DOP-201", 2),
        ("Version 1 dated 2023-06-05", "CPS-SOP-211", 1),
        ("Version 1.0, effective 2017-03-01", "CPS-SOP-211", 1),
        ("Version 1, dated 2017-03-01", "CPS-SOP-211", 1),
    ],
)
def test_supersedes_a_named_version_links_to_that_version(
    value: str, doc_id: str, version: int
) -> None:
    _, result = extract("CPS-SOP-211@v2", ("Supersedes", value))
    link = only_link(result)
    assert link.relation is Relation.SUPERSEDES
    assert link.target_kind is TargetKind.VERSION
    assert (link.target_doc_id, link.target_version) == (doc_id, version)
    assert link.target_key == f"{doc_id}@v{version}"
    assert link.quote == f"Supersedes | {value}"


@pytest.mark.parametrize("value", ["New", "New document", "None", "none"])
def test_an_explicit_no_predecessor_statement_creates_no_link(value: str) -> None:
    _, result = extract("DOP-201@v1", ("Supersedes", value))
    assert result.links == ()
    assert result.unresolved == ()
    assert result.no_predecessor == 1


def test_a_named_version_missing_from_the_catalog_is_unresolved_not_downgraded() -> None:
    _, result = extract("POL-001@v2", ("Supersedes", "POL-001 v9.0, effective 2017-03-01"))
    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.TARGET_VERSION_NOT_IN_CATALOG
    assert unresolved.requested_target == "POL-001@v9"
    assert unresolved.quote == "Supersedes | POL-001 v9.0, effective 2017-03-01"


def test_an_unknown_document_is_unresolved() -> None:
    _, result = extract("CPS-SOP-211@v1", ("Replaces", "DOP-999"))
    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.TARGET_DOCUMENT_NOT_IN_CATALOG
    assert unresolved.requested_target == "DOP-999"


@pytest.mark.parametrize("value", ["POL-001 v1.1", "the old procedure", "v2", "DOP-201, DOP-202"])
def test_a_value_that_is_not_one_explicit_target_is_unresolved(value: str) -> None:
    _, result = extract("POL-001@v2", ("Supersedes", value))
    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.UNPARSED_VALUE


def test_a_version_cannot_supersede_itself() -> None:
    _, result = extract("POL-001@v2", ("Supersedes", "Version 2, effective 2019-04-01"))
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.SELF_REFERENCE


def test_recognized_only_ocr_text_never_becomes_a_link() -> None:
    _, result = extract("CPS-SOP-211@v1", ("Replaces", "DOP-201"), ocr=True)
    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.NOT_QUOTABLE


def test_only_metadata_rows_count_not_prose_mentions() -> None:
    doc = document(
        para("This procedure replaces DOP-201 and supersedes nothing else."),
        para("Oral notification does not replace the written notice."),
    )
    result = extract_lineage("CPS-SOP-211@v1", doc, KNOWN_VERSIONS, KNOWN_DOCUMENTS)
    assert (result.links, result.unresolved, result.no_predecessor) == ((), (), 0)


def test_links_keep_exact_evidence_and_verify_against_the_text() -> None:
    doc, result = extract(
        "CPS-SOP-211@v2",
        ("Replaces", "DOP-201"),
        ("Supersedes", "CPS-SOP-211 v1.0 dated 2023-06-05"),
    )
    assert len(result.links) == 2
    expected_sha = hashlib.sha256(doc.canonical_text.encode("utf-8")).hexdigest()
    for link in result.links:
        assert link.source_key == "CPS-SOP-211@v2"
        assert link.canonical_sha256 == expected_sha
        assert doc.canonical_text[link.start : link.end] == link.quote
        verify_link(link, doc)
    assert len({link.claim_id for link in result.links}) == 2


def test_verification_fails_on_any_evidence_drift() -> None:
    doc, result = extract("CPS-SOP-211@v1", ("Replaces", "DOP-201"))
    link = only_link(result)
    other = document(para("Different text entirely, long enough to hold the span."))
    with pytest.raises(ValueError, match="hash"):
        verify_link(link, other)
    shifted = link.model_copy(update={"start": link.start + 1})
    with pytest.raises(ValueError, match="quote"):
        verify_link(shifted, doc)


def test_claim_ids_are_deterministic() -> None:
    _, first = extract("CPS-SOP-211@v1", ("Replaces", "DOP-201"))
    _, second = extract("CPS-SOP-211@v1", ("Replaces", "DOP-201"))
    assert first.links[0].claim_id == second.links[0].claim_id


def test_lineage_links_never_carry_eligibility() -> None:
    fields = set(GraphLink.model_fields)
    assert not fields & {"valid_from", "valid_to", "status", "eligible", "retrieval_eligibility"}
