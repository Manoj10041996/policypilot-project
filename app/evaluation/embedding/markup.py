"""Controlled markup-insensitive normalisation: the third relevance-label matching tier.

Gold quotes are sometimes written with formatting syntax (Markdown emphasis, table pipes, list
markers, stray spaces before punctuation) that the canonical text of the same version does not
carry. This module removes *formatting syntax only*, so a quote can still be located in the
canonical text of its exact cited ``(doc_id, version)``. It is used only to generate evaluation
labels; it never changes a canonical text, a parser or production citation validation.

Everything is deterministic and rule based: no similarity score, no fuzzy matching, no model.
Matching stays case-sensitive. The rules, applied in this order to both the text and the quote:

1. fold typographic characters (curly quotes, en/em dashes and the minus sign to ASCII, no-break
   space to space) and drop zero-width characters;
2. delete emphasis delimiters ``**``, ``__``, ``~~``, backticks, and single ``*`` or ``_`` that
   wrap a word (``*word*``, ``_word_``);
3. turn table pipes into spaces and drop table separator or rule tokens (``---``, ``:--:``,
   ``===``);
4. delete heading markers (``## `` at line start) and block-quote markers (``> `` at line start)
   when a letter follows;
5. turn bullet glyphs into spaces; delete list markers (``-``, ``*``, ``+``) at line start or after
   ``:`` or ``;``, and enumerators (``1.``, ``2)``) at line start or after ``:``, ``;`` or ``,``,
   only when a space and then a letter, bracket or quote follows;
6. delete spaces before closing punctuation and after an opening bracket;
7. collapse whitespace runs to one space.

Never removed: digits (the single exception is a list enumerator as described in rule 5, which is
followed by a letter, never by a digit), signs (``-5``, ``+5``, ``10 - 5``, ``%``, ``$``, ``=``,
``<``), dates, amounts, document and regulation identifiers, hyphens inside words or identifiers.
An offset map from every kept character to its index in the original text is returned, so a match
can be located in the original canonical text.
"""

import re
from typing import Final

MIN_ALNUM: Final = 8  # a normalised quote needs this many letters or digits to be matched here
_FOLD: Final = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "−": "-",
    " ": " ",
}
_ZERO_WIDTH: Final = frozenset("​‌‍﻿")
_LIST_NEXT: Final = r"(?=[ \t]+[A-Za-z(\[\"'])"
_RULES: Final = (
    (re.compile(r"\*\*|__|~~|`"), "delete"),
    (re.compile(r"(?<![\w*])\*(?=\w)|(?<=\w)\*(?![\w*])"), "delete"),
    (re.compile(r"(?<!\w)_(?=[A-Za-z])|(?<=[A-Za-z])_(?!\w)"), "delete"),
    (re.compile(r"\|"), "space"),
    (re.compile(r"(?<!\S)(?::-+:?|-+:|-{3,})(?!\S)|(?<!\S)={3,}(?!\S)"), "space"),
    (re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+(?=[A-Za-z])"), "delete"),
    (re.compile(r"(?m)^[ \t]*>+[ \t]*(?=[A-Za-z])"), "delete"),
    (re.compile("[•●▪◦■]"), "space"),
    (re.compile(r"(?m)(?:^[ \t]*|(?<=[:;][ \t]))[-*+]" + _LIST_NEXT), "delete"),
    (re.compile(r"(?m)(?:^[ \t]*|(?<=[:;,][ \t]))\d{1,2}[.)]" + _LIST_NEXT), "delete"),
    (re.compile(r"[ \t]+(?=[.,;:!?)\]])"), "delete"),
    (re.compile(r"(?<=[(\[])[ \t]+"), "delete"),
)


def normalise_markup(text: str) -> tuple[str, list[int]]:
    """Return the normalised text and, for every kept character, its index in ``text``."""
    entries = [(_FOLD.get(c, c), i) for i, c in enumerate(text) if c not in _ZERO_WIDTH]
    for pattern, mode in _RULES:
        joined = "".join(c for c, _ in entries)
        drop: set[int] = set()
        space: set[int] = set()
        for match in pattern.finditer(joined):
            if match.end() == match.start():
                continue
            if mode == "space":
                space.add(match.start())
                drop.update(range(match.start() + 1, match.end()))
            else:
                drop.update(range(match.start(), match.end()))
        if drop or space:
            entries = [
                (" " if k in space else c, i) for k, (c, i) in enumerate(entries) if k not in drop
            ]
    out: list[str] = []
    offsets: list[int] = []
    previous_space = False
    for char, index in entries:
        if char.isspace():
            if previous_space:
                continue
            out.append(" ")
            previous_space = True
        else:
            out.append(char)
            previous_space = False
        offsets.append(index)
    return "".join(out), offsets


def normalised_needle(quote: str) -> str | None:
    """The quote after normalisation, or None if too little is left to match safely."""
    needle = normalise_markup(quote)[0].strip()
    return needle if sum(ch.isalnum() for ch in needle) >= MIN_ALNUM else None


def markup_occurrences(
    normalised_text: str, offsets: list[int], quote: str
) -> list[tuple[int, int]]:
    """Non-overlapping occurrences as (start, end) spans in the original text."""
    needle = normalised_needle(quote)
    if needle is None:
        return []
    spans: list[tuple[int, int]] = []
    start = normalised_text.find(needle)
    while start != -1:
        stop = start + len(needle)
        spans.append((offsets[start], offsets[stop - 1] + 1))
        start = normalised_text.find(needle, stop)
    return spans
