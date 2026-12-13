"""A normalized view of extracted text (Task 11).

**The canonical text stays authoritative.** Retrieval, embeddings and citations use it, never this
view. The view exists for fingerprinting, duplicate detection and ingestion readiness, so that the
same wording with different typography or spacing is recognised.

The rules (``NORMALIZATION_VERSION``) are deliberately narrow:

* invisible characters (soft hyphen, zero-width space, word joiner, BOM) are removed;
* line breaks become ``\\n`` and the text is composed (NFC; never compatibility folding);
* every space separator and tab becomes a space; runs of spaces and blank lines collapse, and
  line edges are trimmed;
* curly quotes, the two hyphen characters and the ellipsis take their plain forms;
* a long dash takes the plain form only when no number, currency sign or percent sign is next to
  it: beside one it may be a minus sign or a range, so it stays. The minus sign is never changed.

Letters, case, digits, symbols, markup and word breaks are left as written. Every character of the
view remembers the span of canonical text it came from.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import ParsedDocument

NORMALIZATION_VERSION: Final = "nfc-typography/1"

_INVISIBLE: Final = frozenset("­​⁠﻿")
_LINE_BREAKS: Final = frozenset("\n\r\x0b\x0c\x85  ")
_DASHES: Final = frozenset("‒–—―")  # U+2212, the minus sign, is not one
_PLAIN: Final = {
    **dict.fromkeys("‘’‚‛", "'"),
    **dict.fromkeys("“”„‟", '"'),
    **dict.fromkeys("‐‑", "-"),  # hyphen and non-breaking hyphen: never a minus sign
    "…": "...",
}

_Piece = tuple[str, int, int]  # one character and the canonical span it came from


@dataclass(frozen=True, slots=True)
class NormalizedText:
    text: str
    starts: tuple[int, ...]  # canonical start of each character of ``text``
    ends: tuple[int, ...]  # canonical end of each character of ``text``

    def canonical_span(self, start: int, end: int) -> tuple[int, int]:
        """The canonical span that produced ``text[start:end]``.

        A replacement is indivisible: any part of it maps to the whole source. Characters removed
        inside the span are included in it; removed characters at its edges are not.
        """
        if not 0 <= start < end <= len(self.text):
            raise ValueError("the span lies outside the normalized text")
        return self.starts[start], self.ends[end - 1]


def _visible(text: str) -> list[_Piece]:
    pieces: list[_Piece] = []
    position = 0
    while position < len(text):
        character, end = text[position], position + 1
        if character == "\r" and text[end : end + 1] == "\n":
            end += 1
        if character not in _INVISIBLE:
            pieces.append(("\n" if character in _LINE_BREAKS else character, position, end))
        position = end
    return pieces


def _joins(cluster: str, character: str) -> bool:
    """Whether NFC would treat ``character`` together with the characters before it."""
    nfc = unicodedata.normalize
    return bool(unicodedata.combining(character)) or nfc("NFC", cluster + character) != nfc(
        "NFC", cluster
    ) + nfc("NFC", character)


def _composed(pieces: list[_Piece]) -> list[_Piece]:
    if unicodedata.is_normalized("NFC", "".join(piece[0] for piece in pieces)):
        return pieces
    result: list[_Piece] = []
    first = 0
    while first < len(pieces):
        cluster, after = pieces[first][0], first + 1
        while after < len(pieces) and _joins(cluster, pieces[after][0]):
            cluster += pieces[after][0]
            after += 1
        start, end = pieces[first][1], pieces[after - 1][2]
        result.extend((c, start, end) for c in unicodedata.normalize("NFC", cluster))
        first = after
    return result


def _is_space(character: str) -> bool:
    return character == "\t" or unicodedata.category(character) == "Zs"


def _numeric(character: str) -> bool:
    category = unicodedata.category(character)
    return category.startswith("N") or category == "Sc" or character == "%"


def _beside_a_number(pieces: list[_Piece], index: int) -> bool:
    for step in (-1, 1):
        other = index + step
        while 0 <= other < len(pieces) and _is_space(pieces[other][0]):
            other += step
        if 0 <= other < len(pieces) and _numeric(pieces[other][0]):
            return True
    return False


def _plain_forms(pieces: list[_Piece]) -> list[_Piece]:
    result: list[_Piece] = []
    for index, (character, start, end) in enumerate(pieces):
        if _is_space(character):
            form = " "
        elif character in _DASHES:
            form = character if _beside_a_number(pieces, index) else "-"
        else:
            form = _PLAIN.get(character, character)
        result.extend((c, start, end) for c in form)
    return result


def _collapsed(pieces: list[_Piece]) -> list[_Piece]:
    """One space or one line break between words, and none at the edges."""
    result: list[_Piece] = []
    gap: tuple[int, int, bool] | None = None  # start, end, holds a line break
    for character, start, end in pieces:
        if character in " \n":
            broken = character == "\n"
            gap = (start, end, broken) if gap is None else (gap[0], end, gap[2] or broken)
            continue
        if gap is not None and result:
            result.append(("\n" if gap[2] else " ", gap[0], gap[1]))
        gap = None
        result.append((character, start, end))
    return result


def normalize_text(text: str) -> NormalizedText:
    """The same text always gives the same view, and normalizing the view changes nothing."""
    pieces = _collapsed(_plain_forms(_composed(_visible(text))))
    return NormalizedText(
        text="".join(piece[0] for piece in pieces),
        starts=tuple(piece[1] for piece in pieces),
        ends=tuple(piece[2] for piece in pieces),
    )


# --- independent check --------------------------------------------------------------------------

_GAP: Final = r"[^\S\n\r\x0b\x0c\x85  ]*"  # space within one line
_NUMERIC_EXPRESSION: Final = re.compile(
    rf"(?:[-‒-―−+]{_GAP})?(?:[$¢-¥€]{_GAP})?"
    rf"\d(?:[\d,.]*\d)?(?:{_GAP}%)?"
)


def _meaning(text: str) -> tuple[str, list[str]]:
    """Letters, digits, marks and symbols, and every number with its sign, under NFD."""
    decomposed = unicodedata.normalize("NFD", "".join(c for c in text if c not in _INVISIBLE))
    characters = "".join(
        c for c in decomposed if unicodedata.category(c)[0] in "LNMS" or c in "%§#&@*/"
    )
    hyphenated = decomposed.replace("‐", "-").replace("‑", "-")
    numbers = ["".join(found.split()) for found in _NUMERIC_EXPRESSION.findall(hyphenated)]
    return characters, numbers


def content_preserved(original: str, normalized: str) -> bool:
    """Whether two texts carry the same content, treating canonically equivalent forms as equal.

    Written separately from the rules above, so that a faulty rule fails closed.
    """
    return _meaning(original) == _meaning(normalized)


# --- fingerprints -------------------------------------------------------------------------------


class ContentFingerprint(BaseModel):
    """Equal normalized hashes mark *candidate* duplicates, never one document identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_sha256: str  # of the original file bytes
    canonical_sha256: str  # of the extracted text, the authoritative evidence
    normalized_sha256: str
    rules_version: str


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(document: ParsedDocument) -> ContentFingerprint:
    return ContentFingerprint(
        source_sha256=document.input_sha256,
        canonical_sha256=_sha256(document.canonical_text),
        normalized_sha256=_sha256(normalize_text(document.canonical_text).text),
        rules_version=NORMALIZATION_VERSION,
    )
