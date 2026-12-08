"""Measure OCR output against reference transcriptions, with pre-registered targets.

Each sampled page is measured on separate axes, so that one kind of error never hides another:

- recognition of body text (headings, paragraphs and list items; list labels excluded): character
  error rate after collapsing whitespace, the same with typographic look-alikes folded (reported
  only), and word errors;
- critical tokens (dates, identifiers, numbers) anywhere on the page, matched exactly;
- running headers and footers, line for line exact; and, separately, the metadata fields printed in
  them (document ID, version, owner): candidates are located tolerantly (``furniture``) in the
  reference and the recognised line, then compared exactly; the recognised text is never changed;
- table structure (row and column counts), cell assignment (the reference text landed in the same
  cell, allowing recognition errors) and cell text (exact), each counted separately;
- block segmentation and kind (each reference block found as one block of the same kind);
- page-1 metadata fields (printed label -> value), exact;
- engine confidence against correctness, to show that confidence is not proof of exact text.

``TARGETS`` were fixed before the held-out pages were measured and must not be changed to make a
run pass; an unmet target is a failure.
"""

import difflib
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import AccuracyStatus, BlockKind, ParsedDocument, TextBlock
from app.ingestion.ocr.furniture import furniture_fields
from app.ingestion.ocr.layout import DocumentLayout
from app.ingestion.ocr.reference import ReferencePage

CRITICAL_TOKEN: Final = re.compile(
    r"\d{4}-\d{2}-\d{2}|[A-Z]{2,}(?:-[A-Z0-9]+)+|\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?"
)
FOLD: Final = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "·": ".", "•": "*"}
)
SIMILAR: Final = 0.8  # folded similarity for "the same block" and "the same cell"
HIGH_CONFIDENCE: Final = 90.0
EXAMPLES: Final = 20  # listed errors per page and kind


@dataclass(frozen=True, slots=True)
class Target:
    metric: str
    description: str
    comparison: Literal["<=", ">="]
    threshold: float


TARGETS: Final = (
    Target("body_cer", "body character error rate", "<=", 0.01),
    Target("critical_tokens", "dates, identifiers and numbers recognised exactly", ">=", 1.0),
    Target("metadata_fields", "page-1 metadata fields exact", ">=", 1.0),
    Target("furniture_exact", "running header and footer lines exact", ">=", 0.95),
    # Added in the Task 09B corrections, before the fresh held-out pages were measured.
    Target(
        "furniture_fields",
        "document ID, version and owner in running headers and footers exact",
        ">=",
        1.0,
    ),
    Target("table_shape", "tables with the reference row and column counts", ">=", 1.0),
    Target("cell_assignment", "reference cell text found in the same cell", ">=", 1.0),
    Target("cell_text_exact", "table cells with exact text", ">=", 0.95),
    Target("block_kind", "reference blocks found as one block of the same kind", ">=", 0.95),
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TargetResult(_Frozen):
    metric: str
    description: str
    comparison: Literal["<=", ">="]
    threshold: float
    value: float | None  # None: nothing on the measured pages to measure
    passed: bool | None


def evaluate(values: Mapping[str, float]) -> list[TargetResult]:
    results = []
    for target in TARGETS:
        value = values.get(target.metric)
        passed = None
        if value is not None:
            passed = (
                value <= target.threshold
                if target.comparison == "<="
                else value >= target.threshold
            )
        results.append(
            TargetResult(
                metric=target.metric,
                description=target.description,
                comparison=target.comparison,
                threshold=target.threshold,
                value=value,
                passed=passed,
            )
        )
    return results


def _norm(text: str) -> str:
    return " ".join(text.split())


def _fold(text: str) -> str:
    return _norm(text).translate(FOLD)


def _levenshtein(a: str, b: str) -> int:
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    a, b = a[start:], b[start:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edit distance, reference length) after collapsing whitespace."""
    ref, hyp = _norm(reference), _norm(hypothesis)
    return _levenshtein(ref, hyp), max(len(ref), 1)


def critical_tokens(text: str) -> list[str]:
    return CRITICAL_TOKEN.findall(text)


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(a=_fold(a), b=_fold(b), autojunk=False).ratio()


class PageResult(_Frozen):
    document: str
    page: int
    role: str
    body_chars: int
    body_edits: int
    body_edits_folded: int
    body_words: int
    body_word_errors: int
    critical_expected: int
    critical_matched: int
    critical_missing: tuple[str, ...]
    critical_unexpected: tuple[str, ...]
    furniture_expected: int
    furniture_exact: int
    furniture_errors: tuple[tuple[str, str, str], ...]  # (name, expected, recognised)
    furniture_fields_expected: int
    furniture_fields_exact: int
    furniture_field_errors: tuple[tuple[str, str, str, str], ...]  # (line, field, expected, found)
    tables_expected: int
    tables_found: int
    tables_shape_ok: int
    cells_expected: int
    cells_assigned: int
    cells_exact: int
    cell_errors: tuple[tuple[str, str], ...]  # (expected, recognised)
    blocks_expected: int
    blocks_kind_ok: int
    block_errors: tuple[tuple[str, str, str], ...]  # (expected kind, found kind, text)
    metadata_expected: int
    metadata_exact: int
    metadata_errors: tuple[tuple[str, str, str], ...]  # (label, expected, recognised)
    ocr_words: int
    wrong_words: int
    wrong_words_confidence_ge_90: int
    wrong_word_examples: tuple[tuple[str, float], ...]


def _page_tables(blocks: Sequence[TextBlock]) -> list[list[list[str]]]:
    tables: dict[int, list[TextBlock]] = {}
    for block in blocks:
        if block.kind is BlockKind.TABLE_ROW and block.locator.table_index is not None:
            tables.setdefault(block.locator.table_index, []).append(block)
    return [
        [[cell.text for cell in row.cells] for row in sorted(rows, key=_row_index)]
        for rows in tables.values()
    ]


def _row_index(block: TextBlock) -> int:
    return block.locator.row_index or 0


def _furniture(doc: ParsedDocument, name: str, page: int) -> str:
    return " ".join(h.value for h in doc.headers if h.name == name and page in h.pages)


def measure_page(doc: ParsedDocument, layout: DocumentLayout, ref: ReferencePage) -> PageResult:
    blocks = [b for b in doc.blocks if b.locator.page == ref.page]
    text_blocks = [b for b in blocks if b.kind is not BlockKind.TABLE_ROW]
    ref_text = [b for b in ref.blocks if b.text is not None]
    ref_tables = [b.rows for b in ref.blocks if b.rows is not None]

    ref_body = " ".join(b.text for b in ref_text if b.text)
    ocr_body = " ".join(b.text for b in text_blocks)
    edits, chars = character_error_rate(ref_body, ocr_body)
    folded_edits, _ = character_error_rate(_fold(ref_body), _fold(ocr_body))
    ref_words, ocr_words = _norm(ref_body).split(), _norm(ocr_body).split()
    word_match = difflib.SequenceMatcher(a=ref_words, b=ocr_words, autojunk=False)
    matched_words = sum(m.size for m in word_match.get_matching_blocks())

    furniture_errors = []
    furniture_expected = furniture_exact = 0
    field_errors: list[tuple[str, str, str, str]] = []
    fields_expected = fields_exact = 0
    for name, expected in (("page_header", ref.page_header), ("page_footer", ref.page_footer)):
        if not expected:
            continue
        furniture_expected += 1
        found = _furniture(doc, name, ref.page)
        if _norm(found) == _norm(expected):
            furniture_exact += 1
        else:
            furniture_errors.append((name, expected, found))
        recognised_fields = furniture_fields(found)
        for field, value in furniture_fields(expected).items():
            fields_expected += 1
            candidate = recognised_fields.get(field)
            if candidate == value:
                fields_exact += 1
            else:
                field_errors.append((name, field, value, candidate or "<missing>"))

    ref_all = " ".join(
        [ref.page_header, ref.page_footer, ref_body]
        + [cell for rows in ref_tables for row in rows for cell in row]
    )
    ocr_all = " ".join(
        [_furniture(doc, "page_header", ref.page), _furniture(doc, "page_footer", ref.page)]
        + [b.text for b in blocks]
    )
    expected_tokens, found_tokens = (
        Counter(critical_tokens(ref_all)),
        Counter(critical_tokens(ocr_all)),
    )

    ocr_tables = _page_tables(blocks)
    shape_ok = cells_expected = assigned = exact = 0
    cell_errors: list[tuple[str, str]] = []
    for position, ref_rows in enumerate(ref_tables):
        got = ocr_tables[position] if position < len(ocr_tables) else []
        if len(got) == len(ref_rows) and all(
            len(g) == len(r) for g, r in zip(got, ref_rows, strict=False)
        ):
            shape_ok += 1
        for r, row in enumerate(ref_rows):
            for c, expected in enumerate(row):
                cells_expected += 1
                actual = got[r][c] if r < len(got) and c < len(got[r]) else None
                if actual is None:
                    cell_errors.append((expected, "<missing>"))
                    continue
                if (not _norm(expected) and not _norm(actual)) or _similar(
                    expected, actual
                ) >= SIMILAR:
                    assigned += 1
                if _norm(expected) == _norm(actual):
                    exact += 1
                else:
                    cell_errors.append((expected, actual))

    used: set[int] = set()
    kind_ok = 0
    block_errors: list[tuple[str, str, str]] = []
    for ref_block in ref_text:
        assert ref_block.text is not None
        scored = [
            (_similar(ref_block.text, block.text), index)
            for index, block in enumerate(text_blocks)
            if index not in used
        ]
        best = max(scored, default=(0.0, -1))
        if best[0] >= SIMILAR:
            used.add(best[1])
            found_kind = text_blocks[best[1]].kind.value
            if found_kind == ref_block.kind:
                kind_ok += 1
                continue
        else:
            found_kind = "<not one block>"
        block_errors.append((ref_block.kind, found_kind, ref_block.text[:80]))

    metadata_errors = []
    metadata_expected = metadata_exact = 0
    if ref.metadata_table:
        rows = ocr_tables[0] if ocr_tables else []
        printed = {_norm(row[0]): _norm(" ".join(row[1:])) for row in rows if row}
        for label, value in ref.metadata_table.items():
            metadata_expected += 1
            printed_value = printed.get(_norm(label))
            if printed_value == _norm(value):
                metadata_exact += 1
            else:
                metadata_errors.append((label, value, printed_value or "<missing>"))

    words = [
        w
        for block in layout.blocks
        if block.page == ref.page and block.kind is not BlockKind.TABLE_ROW
        for w in block.words
    ]
    word_texts = [w.text for w in words]
    confidence_match = difflib.SequenceMatcher(a=ref_words, b=word_texts, autojunk=False)
    correct = {
        index for m in confidence_match.get_matching_blocks() for index in range(m.b, m.b + m.size)
    }
    wrong = [(w.text, w.confidence) for index, w in enumerate(words) if index not in correct]

    return PageResult(
        document=ref.document,
        page=ref.page,
        role=ref.role,
        body_chars=chars,
        body_edits=edits,
        body_edits_folded=folded_edits,
        body_words=len(ref_words),
        body_word_errors=len(ref_words) - matched_words,
        critical_expected=sum(expected_tokens.values()),
        critical_matched=sum((expected_tokens & found_tokens).values()),
        critical_missing=tuple(sorted((expected_tokens - found_tokens).elements())),
        critical_unexpected=tuple(sorted((found_tokens - expected_tokens).elements())),
        furniture_expected=furniture_expected,
        furniture_exact=furniture_exact,
        furniture_errors=tuple(furniture_errors),
        furniture_fields_expected=fields_expected,
        furniture_fields_exact=fields_exact,
        furniture_field_errors=tuple(field_errors),
        tables_expected=len(ref_tables),
        tables_found=len(ocr_tables),
        tables_shape_ok=shape_ok,
        cells_expected=cells_expected,
        cells_assigned=assigned,
        cells_exact=exact,
        cell_errors=tuple(cell_errors[:EXAMPLES]),
        blocks_expected=len(ref_text),
        blocks_kind_ok=kind_ok,
        block_errors=tuple(block_errors[:EXAMPLES]),
        metadata_expected=metadata_expected,
        metadata_exact=metadata_exact,
        metadata_errors=tuple(metadata_errors),
        ocr_words=len(words),
        wrong_words=len(wrong),
        wrong_words_confidence_ge_90=sum(1 for _, conf in wrong if conf >= HIGH_CONFIDENCE),
        wrong_word_examples=tuple(sorted(wrong, key=lambda item: -item[1])[:EXAMPLES]),
    )


def _ratio(pages: Iterable[PageResult], numerator: str, denominator: str) -> float | None:
    items = list(pages)
    total: int = sum(getattr(p, denominator) for p in items)
    if not total:
        return None
    matched: int = sum(getattr(p, numerator) for p in items)
    return matched / total


def aggregate(pages: Sequence[PageResult]) -> dict[str, float]:
    """Metric values over ``pages`` (character-, cell- and block-weighted, not page averages)."""
    values = {
        "body_cer": _ratio(pages, "body_edits", "body_chars"),
        "critical_tokens": _ratio(pages, "critical_matched", "critical_expected"),
        "metadata_fields": _ratio(pages, "metadata_exact", "metadata_expected"),
        "furniture_exact": _ratio(pages, "furniture_exact", "furniture_expected"),
        "furniture_fields": _ratio(pages, "furniture_fields_exact", "furniture_fields_expected"),
        "table_shape": _ratio(pages, "tables_shape_ok", "tables_expected"),
        "cell_assignment": _ratio(pages, "cells_assigned", "cells_expected"),
        "cell_text_exact": _ratio(pages, "cells_exact", "cells_expected"),
        "block_kind": _ratio(pages, "blocks_kind_ok", "blocks_expected"),
    }
    return {name: round(value, 6) for name, value in values.items() if value is not None}


def document_status(pages: Sequence[PageResult]) -> AccuracyStatus:
    if not pages:
        return AccuracyStatus.UNMEASURED
    results = evaluate(aggregate(pages))
    if any(result.passed is False for result in results):
        return AccuracyStatus.MEASURED_FAILED
    return AccuracyStatus.MEASURED_PASSED
