"""Layout of recognised words into page furniture, headings, paragraphs, list items and table rows.

Pages are synthetic transcripts with hand-placed words (preprocessed pixels, 2400 x 3100 image),
so every expected block follows from the geometry here, independently of the code under test.
"""

import hashlib

from app.ingestion.models import BlockKind
from app.ingestion.ocr.layout import layout_document
from app.ingestion.ocr.models import (
    TRANSCRIPT_FORMAT_VERSION,
    Box,
    FingerprintInput,
    OcrPage,
    OcrSettings,
    OcrTranscript,
    OcrWord,
    PageTransform,
    Placement,
    RuledTable,
    compute_fingerprint,
)
from tests.unit.test_ocr_models import runtime

WIDTH, HEIGHT = 2400, 3100  # preprocessed pixels; furniture bands are the top and bottom 7%
SHA = hashlib.sha256(b"page").hexdigest()
BODY_INK, HEADING_INK = 50.0, 120.0
LINE = 40  # height of a text line
REGULAR, BOLD = 0.18, 0.30  # dark_fraction of regular and bold words


def word(
    text: str,
    x0: float,
    top: float,
    *,
    width: float | None = None,
    height: float = LINE,
    ink: float = BODY_INK,
    dark: float = REGULAR,
    line: int = 1,
    block: int = 1,
    confidence: float = 95.0,
) -> OcrWord:
    box = Box(x0=x0, y0=top, x1=x0 + (width or 22 * len(text)), y1=top + height)
    scaled = Box(x0=box.x0 / 2.75, y0=box.y0 / 2.75, x1=box.x1 / 2.75, y1=box.y1 / 2.75)
    return OcrWord(
        text=text,
        confidence=confidence,
        block=block,
        paragraph=1,
        line=line,
        word=1,
        box=box,
        original_box=scaled,
        pdf_box=scaled,
        ink=ink,
        dark_fraction=dark,
    )


def text_line(
    text: str, top: float, x0: float = 200, line: int = 1, block: int = 1, **kwargs: float
) -> list[OcrWord]:
    """Words of ``text`` laid out left to right with one space (12 px) between them."""
    words, x = [], x0
    for part in text.split():
        found = word(part, x, top, line=line, block=block, **kwargs)  # type: ignore[arg-type]
        words.append(found)
        x = found.box.x1 + 12
    return words


def page(
    number: int,
    words: list[OcrWord],
    tables: tuple[RuledTable, ...] = (),
    marks: tuple[Box, ...] = (),
) -> OcrPage:
    return OcrPage(
        number=number,
        image_sha256=SHA,
        placement=Placement(
            page_width=WIDTH / 2.75,
            page_height=HEIGHT / 2.75,
            x0=0.0,
            top=0.0,
            x1=WIDTH / 2.75,
            bottom=HEIGHT / 2.75,
        ),
        transform=PageTransform(
            original_width=round(WIDTH / 2.75),
            original_height=round(HEIGHT / 2.75),
            output_width=WIDTH,
            output_height=HEIGHT,
            rotation_degrees=0.0,
        ),
        preprocessed_sha256=SHA,
        tsv_sha256=SHA,
        words=tuple(words),
        tables=tables,
        marks=marks,
    )


def transcript(*pages: OcrPage) -> OcrTranscript:
    source = FingerprintInput(
        format_version=TRANSCRIPT_FORMAT_VERSION,
        input_sha256=SHA,
        settings=OcrSettings(),
        runtime=runtime(),
    )
    return OcrTranscript(
        fingerprint=compute_fingerprint(source), fingerprint_input=source, pages=pages
    )


def kinds_and_texts(*pages: OcrPage) -> list[tuple[BlockKind, str]]:
    return [(b.kind, b.text) for b in layout_document(transcript(*pages)).blocks]


# --- furniture ------------------------------------------------------------------------------------


def test_header_and_footer_bands_become_furniture_not_body() -> None:
    words = [
        *text_line("Harborline Bank, N.A. — Internal Use Only", 150, line=1, block=1),
        *text_line("Body text.", 400, line=1, block=2),
        *text_line("CT-2023-03 v1 · Uncontrolled when printed", 2950, line=1, block=3),
    ]
    layout = layout_document(transcript(page(1, words)))
    assert [(b.kind, b.text) for b in layout.blocks] == [(BlockKind.PARAGRAPH, "Body text.")]
    assert [(f.name, f.text, f.page) for f in layout.furniture] == [
        ("page_header", "Harborline Bank, N.A. — Internal Use Only", 1),
        ("page_footer", "CT-2023-03 v1 · Uncontrolled when printed", 1),
    ]


# --- paragraphs -----------------------------------------------------------------------------------


def test_close_lines_form_one_paragraph_and_a_wide_gap_starts_another() -> None:
    words = [
        *text_line("The review was", 400, line=1),
        *text_line("performed under POL-006.", 455, line=2),
        *text_line("Overall, the framework", 560, line=3),
    ]
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.PARAGRAPH, "The review was performed under POL-006."),
        (BlockKind.PARAGRAPH, "Overall, the framework"),
    ]


def test_a_line_ending_in_a_hyphen_joins_the_next_without_a_space() -> None:
    words = [
        *text_line("handling and foreign-", 400, line=1),
        *text_line("initiated transfer claims", 455, line=2),
        *text_line("ends with a dash —", 510, line=3),
        *text_line("then continues", 565, line=4),
    ]
    assert kinds_and_texts(page(1, words)) == [
        (
            BlockKind.PARAGRAPH,
            "handling and foreign-initiated transfer claims ends with a dash — then continues",
        )
    ]


def test_words_from_separate_tesseract_lines_on_one_visual_line_are_merged() -> None:
    words = [
        *text_line("right part", 402, x0=500, block=3, line=1),
        *text_line("Left part", 400, x0=200, block=1, line=1),
    ]
    assert kinds_and_texts(page(1, words)) == [(BlockKind.PARAGRAPH, "Left part right part")]


# --- headings -------------------------------------------------------------------------------------


def test_grey_lines_are_headings_with_levels_by_size() -> None:
    words = [
        *text_line("Harborline Bank, N.A.", 300, height=70, ink=HEADING_INK, line=1),
        *text_line("Executive Summary", 420, height=52, ink=HEADING_INK, line=2),
        *text_line("Sample design", 520, height=LINE, ink=HEADING_INK, line=3),
        *text_line("Body text follows.", 600, line=4),
    ]
    blocks = layout_document(transcript(page(1, words))).blocks
    assert [(b.kind, b.heading_level) for b in blocks] == [
        (BlockKind.HEADING, 1),
        (BlockKind.HEADING, 2),
        (BlockKind.HEADING, 3),
        (BlockKind.PARAGRAPH, None),
    ]
    assert blocks[-1].section_path == (
        "Harborline Bank, N.A.",
        "Executive Summary",
        "Sample design",
    )


def test_a_heading_that_wraps_stays_one_heading() -> None:
    words = [
        *text_line("Compliance Testing: New Account and", 300, height=60, ink=HEADING_INK, line=1),
        *text_line("Foreign Transfer Timelines", 368, height=60, ink=HEADING_INK, line=2),
    ]
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.HEADING, "Compliance Testing: New Account and Foreign Transfer Timelines")
    ]


def test_bold_black_words_inside_a_paragraph_are_not_headings() -> None:
    words = text_line("Overall, the rating is", 400) + text_line(
        "Needs Improvement.", 400, x0=800, dark=BOLD
    )
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.PARAGRAPH, "Overall, the rating is Needs Improvement.")
    ]


def test_a_grey_tail_close_under_a_paragraph_continues_it() -> None:
    """A one-word wrapped tail can measure grey; close below at the same indent, it is text."""
    words = [
        *text_line("Isolated or administrative weakness requiring", 400, line=1),
        *text_line("correction.", 452, ink=HEADING_INK, line=2),
        *text_line("Rating Framework", 560, ink=HEADING_INK, line=3),
    ]
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.PARAGRAPH, "Isolated or administrative weakness requiring correction."),
        (BlockKind.HEADING, "Rating Framework"),
    ]


# --- lists ----------------------------------------------------------------------------------------


def bullet_item(label: str, text: str, top: float, line: int) -> list[OcrWord]:
    return [word(label, 200, top, width=18, line=line), *text_line(text, top, x0=350, line=line)]


def test_bullets_become_list_items_without_their_label() -> None:
    words = [
        *bullet_item("•", "reviewed CPS-SOP-201;", 400, 1),
        *bullet_item("*", "interviewed management and", 455, 2),
        *text_line("Quality Assurance;", 510, x0=350, line=3),
        *bullet_item("»", "observed intake.", 565, 4),
    ]
    blocks = layout_document(transcript(page(1, words))).blocks
    assert [(b.kind, b.text, b.list_ordinal) for b in blocks] == [
        (BlockKind.LIST_ITEM, "reviewed CPS-SOP-201;", None),
        (BlockKind.LIST_ITEM, "interviewed management and Quality Assurance;", None),
        (BlockKind.LIST_ITEM, "observed intake.", None),
    ]


def test_numbered_items_keep_their_number_as_ordinal() -> None:
    words = [
        *bullet_item("16.", "Creating one or more QA attributes", 400, 1),
        *bullet_item("17.", "Sampling QuickSend scam cases", 455, 2),
    ]
    blocks = layout_document(transcript(page(1, words))).blocks
    assert [(b.kind, b.list_ordinal) for b in blocks] == [
        (BlockKind.LIST_ITEM, 16),
        (BlockKind.LIST_ITEM, 17),
    ]
    assert blocks[0].text == "Creating one or more QA attributes"


def test_a_number_label_needs_only_a_moderately_wide_gap() -> None:
    words = [word("2.", 200, 400, width=30), *text_line("Evaluate consistency", 400, x0=258)]
    assert kinds_and_texts(page(1, words)) == [(BlockKind.LIST_ITEM, "Evaluate consistency")]


def mark_at(top: float, x0: float = 300) -> Box:
    return Box(x0=x0, y0=top + 12, x1=x0 + 14, y1=top + 26)


def test_a_mark_left_of_a_line_starts_a_list_item_when_the_bullet_was_not_read() -> None:
    words = [
        *text_line("Reviewed claim initiation details", 400, x0=350, line=1),
        *text_line("and product coding.", 455, x0=350, line=2),
        *text_line("Compared selected files.", 510, x0=350, line=3),
    ]
    marks = (mark_at(400), mark_at(510))
    blocks = layout_document(transcript(page(1, words, marks=marks))).blocks
    assert [(b.kind, b.text) for b in blocks] == [
        (BlockKind.LIST_ITEM, "Reviewed claim initiation details and product coding."),
        (BlockKind.LIST_ITEM, "Compared selected files."),
    ]
    assert blocks[0].words[0].text == "Reviewed"  # no label to drop


def test_a_mark_inside_a_line_is_not_a_bullet() -> None:
    words = text_line("Left part", 400, x0=200) + text_line("right part", 400, x0=600, block=2)
    marks = (mark_at(400, x0=480),)
    assert kinds_and_texts(page(1, words, marks=marks)) == [
        (BlockKind.PARAGRAPH, "Left part right part")
    ]


def test_a_number_at_the_start_of_a_sentence_is_not_a_list_label() -> None:
    words = text_line("2025 was a year with 3. findings", 400)
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.PARAGRAPH, "2025 was a year with 3. findings")
    ]


def test_a_paragraph_after_a_list_starts_a_new_block() -> None:
    words = [
        *bullet_item("•", "last item;", 400, 1),
        *text_line("The targeted lookback sample", 510, x0=200, line=2),
    ]
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.LIST_ITEM, "last item;"),
        (BlockKind.PARAGRAPH, "The targeted lookback sample"),
    ]


# --- tables ---------------------------------------------------------------------------------------

TABLE = RuledTable(row_lines=(1000.0, 1080.0, 1220.0, 1300.0), column_lines=(150.0, 900.0, 2200.0))


def table_words(header_dark: float = BOLD) -> list[OcrWord]:
    return [
        *text_line("Population", 1020, x0=180, dark=header_dark, line=1, block=5),
        *text_line("Sample Size", 1020, x0=930, dark=header_dark, line=1, block=6),
        *text_line("Claims coded as new", 1100, x0=180, line=1, block=7),
        *text_line("account under CPS-", 1150, x0=180, line=2, block=7),
        *text_line("SOP-215", 1180, x0=180, height=30, line=3, block=7),
        *text_line("40", 1100, x0=930, line=1, block=8),
    ]


def test_words_inside_a_ruled_table_become_rows_of_cells() -> None:
    blocks = layout_document(transcript(page(1, table_words(), (TABLE,)))).blocks
    rows = [b for b in blocks if b.kind is BlockKind.TABLE_ROW]
    assert [b.text for b in rows] == [
        "Population | Sample Size",
        "Claims coded as new account under CPS-SOP-215 | 40",
    ]
    assert [b.row_index for b in rows] == [0, 1]  # the empty third row is skipped
    assert {b.table_index for b in rows} == {0}


def test_a_bold_first_row_is_the_header_and_names_the_cells_below() -> None:
    rows = layout_document(transcript(page(1, table_words(), (TABLE,)))).blocks
    assert rows[0].is_header_row and not rows[1].is_header_row
    assert [(c.header, c.text) for c in rows[1].cells] == [
        ("Population", "Claims coded as new account under CPS-SOP-215"),
        ("Sample Size", "40"),
    ]
    assert all(c.header is None for c in rows[0].cells)


def test_a_regular_first_row_is_data() -> None:
    rows = layout_document(transcript(page(1, table_words(REGULAR), (TABLE,)))).blocks
    assert not any(b.is_header_row for b in rows)
    assert all(c.header is None for b in rows for c in b.cells)


def test_tables_and_text_keep_reading_order() -> None:
    words = [
        *text_line("Before the table.", 800, line=1, block=1),
        *table_words(),
        *text_line("After the table.", 1400, line=1, block=9),
    ]
    kinds = [b.kind for b in layout_document(transcript(page(1, words, (TABLE,)))).blocks]
    assert kinds == [
        BlockKind.PARAGRAPH,
        BlockKind.TABLE_ROW,
        BlockKind.TABLE_ROW,
        BlockKind.PARAGRAPH,
    ]


def test_a_table_continued_on_the_next_page_keeps_its_index_and_header() -> None:
    first = page(1, [*text_line("Intro.", 800, block=1), *table_words()], (TABLE,))
    continued = RuledTable(row_lines=(300.0, 420.0), column_lines=(150.0, 900.0, 2200.0))
    second = page(
        2,
        [
            *text_line("FlexCard prepaid claims", 320, x0=180, block=1),
            *text_line("10", 320, x0=930, block=2),
            *text_line("Total files reviewed: 95", 600, block=3),
        ],
        (continued,),
    )
    blocks = layout_document(transcript(first, second)).blocks
    rows = [b for b in blocks if b.kind is BlockKind.TABLE_ROW]
    assert [(b.table_index, b.row_index, b.page) for b in rows] == [(0, 0, 1), (0, 1, 1), (0, 3, 2)]
    assert [(c.header, c.text) for c in rows[-1].cells] == [
        ("Population", "FlexCard prepaid claims"),
        ("Sample Size", "10"),
    ]


def test_a_table_after_text_on_the_next_page_is_a_new_table() -> None:
    first = page(1, table_words(), (TABLE,))
    later = RuledTable(row_lines=(700.0, 800.0), column_lines=(150.0, 900.0, 2200.0))
    second = page(
        2,
        [
            *text_line("Some text first.", 400, block=1),
            *text_line("A", 720, x0=180, block=2),
            *text_line("B", 720, x0=930, block=3),
        ],
        (later,),
    )
    rows = [
        b for b in layout_document(transcript(first, second)).blocks if b.table_index is not None
    ]
    assert [b.table_index for b in rows] == [0, 0, 1]


# --- evidence -------------------------------------------------------------------------------------


def test_each_block_keeps_its_words_for_evidence() -> None:
    words = text_line("The review was", 400, line=1) + text_line("performed.", 455, line=2)
    (block,) = layout_document(transcript(page(1, words))).blocks
    assert [w.text for w in block.words] == ["The", "review", "was", "performed."]
    assert block.page == 1


def test_an_empty_page_has_no_blocks() -> None:
    assert layout_document(transcript(page(1, []))).blocks == ()


def test_specks_are_not_text() -> None:
    """Tesseract reads dust and rule remnants as tiny punctuation; they belong to no block."""
    words = [
        *text_line("Random with oversample of files", 400, line=1),
        word(";", 1000, 420, width=2, height=2, line=1),
        word("i", 700, 430, width=2, height=2, line=1),
    ]
    assert kinds_and_texts(page(1, words)) == [
        (BlockKind.PARAGRAPH, "Random with oversample of files")
    ]
