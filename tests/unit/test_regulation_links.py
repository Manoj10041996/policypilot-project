"""Regulation links from canonical text (Task 18): code only, checked against the supplied index.

The regulation index is a small synthetic CSV in the supplied column layout; nothing is read from
the corpus.
"""

from pathlib import Path

import pytest

from app.knowledge_graph.models import Relation, TargetKind, UnresolvedReason, verify_link
from app.knowledge_graph.regulation_links import RegulationIndex, extract_regulation_links
from tests.unit.metadata_builders import document, para

INDEX_CSV = (
    "regulation,part,section_id,title,version_effective_date,next_version_date,substantive,"
    "removed_flag_in_ecfr,file,chars,source_url\n"
    "reg-e,1005,1005.11,§ 1005.11 Procedures.,2017-01-01,,True,False,f,1,u\n"
    "reg-e,1005,1005.18,§ 1005.18 Prepaid.,2017-01-01,2019-04-01,True,False,f,1,u\n"
    "reg-e,1005,1005.18,§ 1005.18 Prepaid.,2019-04-01,,True,False,f,1,u\n"
    "reg-z,1026,1026.13,§ 1026.13 Billing error.,2017-01-01,,True,False,f,1,u\n"
    "reg-cc,229,229.10,§ 229.10 Next-day.,2017-01-01,,True,False,f,1,u\n"
)


@pytest.fixture
def index(tmp_path: Path) -> RegulationIndex:
    path = tmp_path / "versions_index.csv"
    path.write_text(INDEX_CSV, encoding="utf-8")
    return RegulationIndex.from_csv(path)


def test_the_index_lists_sections_and_parts(index: RegulationIndex) -> None:
    assert index.sections == frozenset(
        {("reg-e", "1005.11"), ("reg-e", "1005.18"), ("reg-z", "1026.13"), ("reg-cc", "229.10")}
    )
    assert index.parts == frozenset({("reg-e", "1005"), ("reg-z", "1026"), ("reg-cc", "229")})


@pytest.mark.parametrize(
    ("text", "kind", "target_key", "quote"),
    [
        (
            "Follow 12 CFR 1005.11(c) here.",
            TargetKind.REGULATION_SECTION,
            "reg-e:1005.11",
            "12 CFR 1005.11(c)",
        ),
        (
            "See 12CFR 1005.18 for prepaid.",
            TargetKind.REGULATION_SECTION,
            "reg-e:1005.18",
            "12CFR 1005.18",
        ),
        (
            "Under §1026.13 billing errors apply.",
            TargetKind.REGULATION_SECTION,
            "reg-z:1026.13",
            "§1026.13",
        ),
        (
            "Under § 229.10 funds are available.",
            TargetKind.REGULATION_SECTION,
            "reg-cc:229.10",
            "§ 229.10",
        ),
        (
            "Scope is 12 CFR Part 1005 only.",
            TargetKind.REGULATION_PART,
            "reg-e:1005",
            "12 CFR Part 1005",
        ),
        ("Regulation E applies.", TargetKind.REGULATION_PART, "reg-e:1005", "Regulation E"),
        ("Reg Z disputes.", TargetKind.REGULATION_PART, "reg-z:1026", "Reg Z"),
        ("REG E claims.", TargetKind.REGULATION_PART, "reg-e:1005", "REG E"),
        ("Reg. CC holds.", TargetKind.REGULATION_PART, "reg-cc:229", "Reg. CC"),
    ],
)
def test_references_link_to_the_cited_section_or_part(
    index: RegulationIndex, text: str, kind: TargetKind, target_key: str, quote: str
) -> None:
    doc = document(para(text))
    result = extract_regulation_links("POL-001@v3", doc, index)
    assert result.unresolved == ()
    (link,) = result.links
    assert link.relation is Relation.CITES_REGULATION
    assert (link.target_kind, link.target_key, link.quote) == (kind, target_key, quote)
    assert doc.canonical_text[link.start : link.end] == quote
    verify_link(link, doc)


def test_every_mention_is_its_own_evidence(index: RegulationIndex) -> None:
    doc = document(para("Regulation E and 12 CFR 1005.11 apply."), para("Regulation E again."))
    result = extract_regulation_links("POL-001@v3", doc, index)
    assert [link.target_key for link in result.links] == [
        "reg-e:1005",
        "reg-e:1005.11",
        "reg-e:1005",
    ]
    assert len({link.claim_id for link in result.links}) == 3


def test_an_unknown_section_is_unresolved_not_linked_to_its_part(index: RegulationIndex) -> None:
    result = extract_regulation_links("POL-001@v3", document(para("See 12 CFR 1005.99.")), index)
    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.UNKNOWN_REGULATION_SECTION
    assert unresolved.requested_target == "reg-e:1005.99"


@pytest.mark.parametrize(
    "text",
    ["Regulatory change E-2.", "Region E office.", "12 CFR 10050 typo.", "Reg Expressions here."],
)
def test_lookalikes_are_not_references(index: RegulationIndex, text: str) -> None:
    result = extract_regulation_links("POL-001@v3", document(para(text)), index)
    assert (result.links, result.unresolved) == ((), ())


def test_recognized_only_ocr_text_never_becomes_a_link(index: RegulationIndex) -> None:
    doc = document(para("Regulation E applies."), ocr=True)
    result = extract_regulation_links("POL-001@v3", doc, index)
    assert result.links == ()
    (unresolved,) = result.unresolved
    assert unresolved.reason is UnresolvedReason.NOT_QUOTABLE


def test_a_malformed_index_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("regulation,part,section_id\nreg-q,1,1.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reg-q"):
        RegulationIndex.from_csv(path)
