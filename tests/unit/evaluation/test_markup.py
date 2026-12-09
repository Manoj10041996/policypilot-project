"""The third matching tier: controlled markup-insensitive normalisation."""

import pytest

from app.evaluation.dataset import GoldCitation, GoldRecord
from app.evaluation.embedding.labels import CitationStatus, build_labels
from app.evaluation.embedding.markup import MIN_ALNUM, normalise_markup, normalised_needle
from app.evaluation.embedding.pool import PoolText, build_pool

MARKUP = CitationStatus.MATCHED_MARKUP


def _label(text: str, quote: str, *, version: int = 1, cited: int = 1, target: int = 400):  # type: ignore[no-untyped-def]
    pool = build_pool(
        [PoolText("D", version, text)], chunk_target_chars=target, chunk_overlap_chars=20
    )
    gold = GoldRecord(
        id="q",
        qtype="fact",
        citations=(GoldCitation(doc_id="D", version=cited, quote=quote),),
        requires=(),
    )
    return build_labels([gold], pool).labels["q"].citations[0]


def _norm(text: str) -> str:
    return normalise_markup(text)[0].strip()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The **Owner** is Sofia", "The Owner is Sofia"),
        ("__bold__ and `code` and ~~gone~~", "bold and code and gone"),
        ("*italic* and _also italic_", "italic and also italic"),
        ("| Field | Value |", "Field Value"),
        ("|---|:--:|\n| a | b |", "a b"),
        ("## Heading text", "Heading text"),
        ("> quoted words", "quoted words"),
        ("included: - screenshots", "included: screenshots"),
        ("- first\n- second", "first second"),
        ("see card number, 2. account number", "see card number, account number"),
        ("the holiday cal . Owner", "the holiday cal. Owner"),
        ("( spaced )", "(spaced)"),
        ("“quoted” – dash", '"quoted" - dash'),
    ],
)
def test_formatting_syntax_is_removed(raw: str, expected: str) -> None:
    assert _norm(raw) == expected


@pytest.mark.parametrize(
    "preserved",
    [
        "balance of -50 dollars",
        "a net -5% change",
        "10 - 5 = 5",
        "net +5% and 3 * 4 and 3*4",
        "rate < 2.5% and amount >= $1,200.00",
        "due 2026-01-15 under 12 CFR 1005.11(b)",
        "CPS-SOP-231 and Reg-E and ID_2024_03",
        "section 2. 5% applies",
        "Mon - Fri 30 - 60 days",
        "1.5 times; 2) 7 items",
    ],
)
def test_numbers_signs_dates_and_identifiers_are_never_removed(preserved: str) -> None:
    assert _norm(preserved) == preserved


def test_digits_are_only_ever_removed_as_a_list_enumerator_before_a_letter() -> None:
    for text in ("1. full card number, 2. account", "total 30 days - see 5 items"):
        kept = [c for c in _norm(text) if c.isdigit()]
        original = [c for c in text if c.isdigit()]
        assert kept == original or text.startswith("1. full")
    assert [c for c in _norm("1. 30 days") if c.isdigit()] == list("130")  # digit follows: kept


def test_offsets_point_at_the_original_characters() -> None:
    raw = "a **b**  | c"
    normalised, offsets = normalise_markup(raw)
    assert normalised == "a b c"
    assert [raw[i] for i in offsets] == ["a", " ", "b", " ", "c"]
    assert offsets == sorted(offsets) and len(offsets) == len(normalised)


def test_a_needle_needs_enough_letters_and_digits() -> None:
    assert normalised_needle("**ab**") is None
    assert normalised_needle("**" + "a" * MIN_ALNUM + "**") == "a" * MIN_ALNUM


def test_markdown_bold_in_the_quote_matches_plain_canonical_text() -> None:
    cited = _label(
        "Intro line.\n\nThe Owner is Sofia Lindqvist today.",
        "The **Owner** is **Sofia Lindqvist** today.",
    )
    assert cited.status is MARKUP and cited.relevant == {"D@v1#00000"}


def test_markup_in_the_canonical_text_matches_a_plain_quote() -> None:
    cited = _label(
        "Intro.\n\nThe **Owner** is Sofia Lindqvist today.", "The Owner is Sofia Lindqvist today."
    )
    assert cited.status is MARKUP


def test_table_rows_with_delimiters_and_separators_match() -> None:
    text = "Team table\n\nCredit Card Investigations CMP-CREDITCARD Assigned analyst\n\nend"
    quote = "| Credit Card Investigations | **CMP-CREDITCARD** | Assigned analyst |"
    assert _label(text, quote).status is MARKUP
    separated = "| Field | Value |\n|---|---|\n| Owner | Sofia Lindqvist |"
    assert _label("Field Value Owner Sofia Lindqvist", separated).status is MARKUP


def test_list_markers_and_enumerators_in_the_quote_match_plain_text() -> None:
    text = "Evidence included: screenshots from CardView showing account details."
    assert (
        _label(
            text, "Evidence included: - screenshots from CardView showing account details."
        ).status
        is MARKUP
    )
    plain = "Provide when available: full or partial card number, account number, date."
    assert (
        _label(
            plain,
            "Provide when available: 1. full or partial card number, 2. account number, date.",
        ).status
        is MARKUP
    )


def test_space_before_punctuation_matches() -> None:
    text = "Maintain the Fed holiday calendar. Owner of this SOP maintains procedures."
    assert (
        _label(
            text, "Maintain the Fed holiday calendar . Owner of this SOP maintains procedures ."
        ).status
        is MARKUP
    )


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        (
            "Requests are due within 60 days of the statement.",
            "Requests are due within **30** days of the statement.",
        ),
        (
            "The fee is 5% of the amount charged to you.",
            "The fee is **6%** of the amount charged to you.",
        ),
        (
            "The adjustment was a credit of 50 dollars today.",
            "The adjustment was a credit of -50 dollars today.",
        ),
        (
            "The adjustment was a credit of -50 dollars today.",
            "The adjustment was a credit of 50 dollars today.",
        ),
        (
            "Net change over the quarter was 10 - 5 = 5 total.",
            "Net change over the quarter was 10 5 = 5 total.",
        ),
        (
            "Limit is 1,200 dollars per account holder here.",
            "Limit is **1,500** dollars per account holder here.",
        ),
        (
            "Effective 2026-01-15 for all new accounts only.",
            "Effective **2026-01-16** for all new accounts only.",
        ),
    ],
)
def test_a_wrong_number_or_sign_never_matches_even_with_markup(text: str, quote: str) -> None:
    assert _label(text, quote).status is CitationStatus.UNMATCHED


def test_the_wrong_version_never_matches_at_any_tier() -> None:
    text = "The Owner is Sofia Lindqvist today."
    quote = "The **Owner** is Sofia Lindqvist today."
    assert _label(text, quote, version=1, cited=1).status is MARKUP
    wrong = _label(text, quote, version=1, cited=2)
    assert wrong.status is CitationStatus.VERSION_ABSENT and wrong.relevant == frozenset()


def test_the_same_quote_in_another_version_of_the_document_is_not_used() -> None:
    pool = build_pool(
        [
            PoolText("D", 1, "Intro. The Owner is Sofia Lindqvist today."),
            PoolText("D", 2, "Different text entirely here."),
        ],
        chunk_target_chars=400,
        chunk_overlap_chars=20,
    )
    gold = GoldRecord(
        id="q",
        qtype="fact",
        citations=(
            GoldCitation(doc_id="D", version=2, quote="The **Owner** is Sofia Lindqvist today."),
        ),
        requires=(),
    )
    assert build_labels([gold], pool).labels["q"].citations[0].status is CitationStatus.UNMATCHED


def test_ambiguous_markup_matches_use_every_occurrence_once() -> None:
    block = "The Owner is Sofia Lindqvist today."
    text = block + "\n\n" + "x" * 500 + "\n\n" + block
    cited = _label(text, "The **Owner** is Sofia Lindqvist today.", target=300)
    assert cited.status is MARKUP and cited.occurrences == 2 and cited.ambiguous
    assert cited.relevant == {"D@v1#00000", "D@v1#00001"}  # one chunk per occurrence


def test_repeated_characters_do_not_inflate_the_occurrence_count() -> None:
    cited = _label("a" * 14 + " end of the text here", "a" * 10)
    assert cited.occurrences == 1 and not cited.ambiguous  # overlapping windows are not counted


def test_a_markup_quote_crossing_a_chunk_boundary_labels_chunks_by_overlap_in_original_text() -> (
    None
):
    sentence = (
        "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho"
    )
    text = "Intro words here.\n\n" + sentence + "\n\nTrailing words afterwards."
    quote = "**" + sentence.replace("kappa", "**kappa**") + "**"
    cited = _label(text, quote, target=60)
    assert cited.status is MARKUP and len(cited.relevant) >= 2
    assert (
        cited.strict_relevant == frozenset()
    )  # no single 60-character chunk holds the whole quote
    assert all(c.startswith("D@v1#") for c in cited.relevant)


def test_a_formatted_quote_inside_one_chunk_also_has_a_strict_label() -> None:
    cited = _label(
        "Intro.\n\nThe Owner is Sofia Lindqvist today.\n\nEnd.",
        "The **Owner** is Sofia Lindqvist today.",
    )
    assert cited.relevant == cited.strict_relevant == {"D@v1#00000"}


def test_exact_and_whitespace_tiers_win_over_the_markup_tier() -> None:
    assert (
        _label("The Owner is Sofia Lindqvist.", "The Owner is Sofia Lindqvist.").status
        is CitationStatus.MATCHED
    )
    spaced = _label("The Owner   is Sofia\nLindqvist.", "The Owner is Sofia Lindqvist.")
    assert spaced.status is CitationStatus.MATCHED_NORMALISED


def test_a_quote_that_is_only_formatting_is_not_matched() -> None:
    assert _label("Some text | with pipes", "| --- | --- |").status is CitationStatus.UNMATCHED


def test_coverage_is_reported_per_tier_and_never_double_counted() -> None:
    texts = [
        PoolText("E", 1, "The exact sentence appears here in full."),
        PoolText("W", 1, "The spaced   sentence appears\nhere in full."),
        PoolText("M", 1, "The marked sentence appears here in full."),
        PoolText("X", 1, "Nothing relevant lives in this document."),
    ]
    pool = build_pool(texts, chunk_target_chars=400, chunk_overlap_chars=20)

    def gold(qid: str, doc: str, quote: str) -> GoldRecord:
        return GoldRecord(
            id=qid,
            qtype="fact",
            citations=(GoldCitation(doc_id=doc, version=1, quote=quote),),
            requires=(),
        )

    report = build_labels(
        [
            gold("e", "E", "The exact sentence appears here in full."),
            gold("w", "W", "The spaced sentence appears here in full."),
            gold("m", "M", "The **marked** sentence appears here in full."),
            gold("x", "X", "A **missing** sentence that is nowhere."),
        ],
        pool,
    ).report
    assert report.coverage_by_tier == {"exact": 1, "exact_plus_whitespace": 2, "all_tiers": 3}
    assert report.evaluable == 3 and report.exclusions == {"unmatched_quotes": 1}
    assert report.citation_statuses == {
        "matched": 1,
        "matched_whitespace_normalised": 1,
        "matched_markup_insensitive": 1,
        "unmatched": 1,
    }
    counts = report.counts()
    assert (
        counts["evaluable_if_exact_only"],
        counts["evaluable_if_exact_plus_whitespace"],
        counts["evaluable_all_tiers"],
    ) == (1, 2, 3)


def test_repeated_characters_do_not_inflate_markup_tier_occurrences() -> None:
    cited = _label("a" * 14 + " end of the text here", "**" + "a" * 10 + "**")
    assert cited.status is MARKUP and cited.occurrences == 1 and not cited.ambiguous


def test_a_hyphen_before_a_digit_is_never_treated_as_a_list_marker() -> None:
    text = "Claims reviewed: 7 cases lacked a sufficiently clear narrative."
    quote = "Claims reviewed: - 7 cases lacked a sufficiently clear narrative."
    assert _label(text, quote).status is CitationStatus.UNMATCHED  # could be a minus sign


def test_mapped_span_covers_exactly_the_matched_original_characters() -> None:
    from app.evaluation.embedding.markup import markup_occurrences

    text = "Intro. The **Owner** is Sofia Lindqvist today. End."
    normalised, offsets = normalise_markup(text)
    ((start, end),) = markup_occurrences(normalised, offsets, "The Owner is Sofia Lindqvist")
    assert text[start:end] == "The **Owner** is Sofia Lindqvist"
    plain = "xx **abcdefghij** yy"
    n2, o2 = normalise_markup(plain)
    ((s2, e2),) = markup_occurrences(n2, o2, "abcdefghij")
    assert plain[s2:e2] == "abcdefghij"


def test_the_typographic_minus_sign_is_the_same_sign_as_a_hyphen_minus() -> None:
    text = "The adjustment was a credit of −50 dollars today."
    assert _label(text, "The adjustment was a **credit** of -50 dollars today.").status is MARKUP
    wrong = _label(text, "The adjustment was a **credit** of 50 dollars today.")
    assert wrong.status is CitationStatus.UNMATCHED
