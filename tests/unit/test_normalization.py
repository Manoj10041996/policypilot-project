"""The normalized view of extracted text: rules, safeguards, the map back and fingerprints."""

import hashlib
import unicodedata

import pytest

from app.ingestion.normalization import (
    NORMALIZATION_VERSION,
    content_preserved,
    fingerprint,
    normalize_text,
)
from tests.unit.metadata_builders import document, para


def text_of(value: str) -> str:
    return normalize_text(value).text


@pytest.mark.parametrize(
    ("original", "normalized"),
    [
        ("“Notice” of the bank’s ‘error’", "\"Notice\" of the bank's 'error'"),
        ("60‑day window, e‐mail", "60-day window, e-mail"),
        ("Owner — Disputes – Operations", "Owner - Disputes - Operations"),
        ("and so on…", "and so on..."),
        ("10 business days\there", "10 business days here"),
        ("pro­visional cre​dit﻿", "provisional credit"),
        ("  one   two  \n\n\n   three \r\nfour\rfive  ", "one two\nthree\nfour\nfive"),
        ("café", "café"),
        ("Å and Ω", "Å and Ω"),
    ],
)
def test_typography_and_spacing_become_one_form(original: str, normalized: str) -> None:
    assert text_of(original) == normalized


@pytest.mark.parametrize(
    "kept",
    [
        "a balance of −$50",  # mathematical minus
        "within 5–10 business days",  # a range
        "an adjustment of –$25.00",  # an en dash that may be a minus sign
        "temperature — 5 below",
        "$1,250.50 (3.5%) § 1005.11(c)(2) 12 CFR 1026.13 x² ½ ≤ 30",
        "Reg E · Reg Z → «draft»",
    ],
)
def test_numbers_signs_and_regulatory_symbols_are_left_as_written(kept: str) -> None:
    assert text_of(kept) == kept


def test_amounts_dates_and_references_keep_their_value_among_typography() -> None:
    original = "By June 3, 2024 — pay “$500” under 12 CFR 1005.11(c)."
    # the dash follows a year, so it is left alone: beside a number it is never rewritten
    assert text_of(original) == 'By June 3, 2024 — pay "$500" under 12 CFR 1005.11(c).'


@pytest.mark.parametrize(
    "original",
    [
        "“A” — b… –60",
        " e​́ \r\n\r\n x ",  # an invisible character between a letter and its accent
        "각 क़ q̣̇",  # composes, decomposes and reorders under NFC
        "",
    ],
)
def test_the_result_is_composed_and_normalizing_again_changes_nothing(original: str) -> None:
    once = text_of(original)
    assert text_of(once) == once
    assert unicodedata.is_normalized("NFC", once)


def mapped(original: str, fragment: str) -> str:
    view = normalize_text(original)
    start = view.text.index(fragment)
    begin, end = view.canonical_span(start, start + len(fragment))
    return original[begin:end]


def test_a_span_maps_back_through_one_to_many_replacements() -> None:
    assert mapped("wait… now", "...") == "…"
    assert mapped("wait… now", ".") == "…"  # any part of the expansion is the whole
    assert mapped("a क़ b", "क़") == "क़"  # NFC splits one code point in two


def test_a_span_maps_back_through_many_to_one_replacements() -> None:
    assert mapped("10   business\r\n\r\ndays", "10 business\ndays") == "10   business\r\n\r\ndays"
    assert mapped("the café rule", "café") == "café"


def test_a_span_maps_back_across_removed_characters() -> None:
    assert mapped("the pro­visional credit", "provisional") == "pro­visional"
    assert mapped("​  credit  ​", "credit") == "credit"  # removed edges are left out


@pytest.mark.parametrize(("start", "end"), [(-1, 1), (0, 0), (2, 99)])
def test_a_span_outside_the_normalized_text_is_refused(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="outside"):
        normalize_text("abc").canonical_span(start, end)


@pytest.mark.parametrize(
    ("original", "altered"),
    [
        ("10 days", "11 days"),
        ("−$50", "$50"),
        ("-5 degrees", "5 degrees"),
        ("§ 1005", " 1005"),
        ("5–10", "510"),
        ("shall not apply", "shall apply"),
    ],
)
def test_the_content_check_catches_a_change_of_meaning(original: str, altered: str) -> None:
    assert not content_preserved(original, altered)


def test_a_dash_on_the_line_above_a_number_is_not_its_sign() -> None:
    """An empty table cell shown as a dash, followed by a numbered heading (seen in the corpus)."""
    original = "None recorded | — | —\n3. Quorum"
    assert text_of(original) == "None recorded | - | -\n3. Quorum"
    assert content_preserved(original, text_of(original))
    assert not content_preserved("a change of — 3", "a change of - 3")  # same line: a sign


def test_the_content_check_accepts_canonical_equivalence_and_typography() -> None:
    original = "café Å “10‑day” — 5…"
    assert content_preserved(original, text_of(original))


def test_a_fingerprint_names_the_bytes_the_text_the_view_and_the_rules() -> None:
    parsed = document(para("The bank’s 10 day rule."))
    result = fingerprint(parsed)
    assert result.source_sha256 == parsed.input_sha256
    assert result.canonical_sha256 == hashlib.sha256(parsed.canonical_text.encode()).hexdigest()
    assert result.normalized_sha256 == hashlib.sha256(b"The bank's 10 day rule.").hexdigest()
    assert result.rules_version == NORMALIZATION_VERSION
    assert fingerprint(parsed) == result
    assert parsed.canonical_text == "The bank’s 10 day rule."  # the original is untouched


def test_layout_differences_share_a_normalized_hash_but_not_the_text_hash() -> None:
    first = fingerprint(document(para("The bank’s rule — timely notice.")))
    second = fingerprint(document(para("The bank's rule - timely  notice.")))
    assert first.normalized_sha256 == second.normalized_sha256
    assert first.canonical_sha256 != second.canonical_sha256


def test_a_dash_beside_a_number_still_distinguishes_two_texts() -> None:
    """The price of never rewriting a possible minus sign: some copies are not matched."""
    first = fingerprint(document(para("Within — 10 days.")))
    second = fingerprint(document(para("Within - 10 days.")))
    assert first.normalized_sha256 != second.normalized_sha256
