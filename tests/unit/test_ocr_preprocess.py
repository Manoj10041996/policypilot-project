"""Image preprocessing for OCR: deskew, scaling, ruled tables (with gap merging) and rule erasure.

All images are synthetic, so every expected value is known independently of the code under test.
"""

import pytest
from PIL import Image, ImageDraw

from app.ingestion.ocr.models import Box, OcrSettings
from app.ingestion.ocr.preprocess import (
    detect_tables,
    erase_rules,
    estimate_skew,
    find_marks,
    ink_measures,
    preprocess,
)

WIDTH, HEIGHT = 2400, 3000
LEFT, RIGHT = 200, 2200


def text_page(width: int = 900, height: int = 1200) -> Image.Image:
    """Dark bars on white, spaced like lines of text."""
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for top in range(100, height - 100, 40):
        draw.rectangle((80, top, width - 80, top + 12), fill=30)
    return image


def grid(
    rows: list[int],
    columns: list[int],
    image: Image.Image | None = None,
    breaks: tuple[tuple[int, int, int], ...] = (),
) -> Image.Image:
    """A ruled table: 3-px rules at the given positions; ``breaks`` = (row y, x, gap) gaps."""
    page = image or Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(page)
    for y in rows:
        draw.rectangle((columns[0], y, columns[-1] + 2, y + 2), fill=0)
    for x in columns:
        draw.rectangle((x, rows[0], x + 2, rows[-1] + 2), fill=0)
    for y, x, gap in breaks:
        draw.rectangle((x, y - 1, x + gap - 1, y + 3), fill=255)
    return page


# --- deskew and scaling ---------------------------------------------------------------------------


def test_straight_page_needs_no_rotation() -> None:
    assert estimate_skew(text_page(), OcrSettings()) == 0.0


def test_skew_is_estimated_as_the_correcting_angle() -> None:
    tilted = text_page().rotate(1.2, resample=Image.Resampling.BICUBIC, fillcolor=255)
    assert abs(estimate_skew(tilted, OcrSettings()) - (-1.2)) <= 0.15


def test_preprocess_scales_and_records_the_transform() -> None:
    original = text_page()
    image, transform = preprocess(original, OcrSettings())
    assert image.mode == "L"
    assert image.size == (round(900 * 2.0), round(1200 * 2.0))  # the pinned scale
    assert (transform.original_width, transform.original_height) == (900, 1200)
    assert (transform.output_width, transform.output_height) == image.size
    assert transform.rotation_degrees == 0.0


def test_preprocess_rotation_matches_the_estimate_and_can_be_disabled() -> None:
    tilted = text_page().rotate(-0.8, resample=Image.Resampling.BICUBIC, fillcolor=255)
    _, deskewed = preprocess(tilted, OcrSettings())
    assert abs(deskewed.rotation_degrees - 0.8) <= 0.15
    _, kept = preprocess(tilted, OcrSettings(deskew=False))
    assert kept.rotation_degrees == 0.0


def test_preprocess_maps_a_mark_to_where_the_transform_says() -> None:
    original = text_page()
    ImageDraw.Draw(original).rectangle((40, 300, 60, 320), fill=255)  # clear room for the mark
    ImageDraw.Draw(original).rectangle((48, 308, 52, 312), fill=0)
    tilted = original.rotate(-0.8, resample=Image.Resampling.BICUBIC, fillcolor=255)
    region = tilted.crop((30, 290, 71, 331))
    dark = [(i % 41, i // 41) for i, v in enumerate(region.tobytes()) if v < 100]
    mark_x = 30 + sum(p[0] for p in dark) / len(dark) + 0.5
    mark_y = 290 + sum(p[1] for p in dark) / len(dark) + 0.5
    image, transform = preprocess(tilted, OcrSettings())
    assert transform.rotation_degrees != 0.0
    x, y = transform.forward(mark_x, mark_y)
    assert image.getpixel((int(x), int(y))) < 100  # the mark is where the transform puts it


def test_preprocess_is_deterministic() -> None:
    first, _ = preprocess(text_page(), OcrSettings())
    second, _ = preprocess(text_page(), OcrSettings())
    assert first.tobytes() == second.tobytes()


# --- tables ---------------------------------------------------------------------------------------

ROWS = [400, 520, 640, 760]
COLUMNS = [LEFT, 900, 1500, RIGHT]


def test_a_ruled_grid_is_found_with_its_rule_positions() -> None:
    """Positions are continuous pixel coordinates (pixel i spans i..i+1), as in Tesseract boxes:
    a 3-px rule drawn on pixels y..y+2 is centred at y + 1.5."""
    (table,) = detect_tables(grid(ROWS, COLUMNS), OcrSettings())
    assert table.table.row_lines == pytest.approx([y + 1.5 for y in ROWS])
    assert table.table.column_lines == pytest.approx([x + 1.5 for x in COLUMNS])


def test_a_small_break_in_a_rule_is_bridged() -> None:
    """The held-out spike page lost its last table row to a 1-px break in the bottom rule."""
    broken = grid(ROWS, COLUMNS, breaks=((760, 1305, 1), (520, 1000, 4)))
    (table,) = detect_tables(broken, OcrSettings())
    assert len(table.table.row_lines) == 4


def test_without_gap_merging_a_broken_rule_is_lost() -> None:
    broken = grid(ROWS, COLUMNS, breaks=((760, 1201, 4),))
    (table,) = detect_tables(broken, OcrSettings(rule_gap_px=0))
    assert len(table.table.row_lines) == 3


def test_a_gap_longer_than_the_setting_is_not_bridged() -> None:
    broken = grid(ROWS, COLUMNS, breaks=((760, 1201, 30),))
    (table,) = detect_tables(broken, OcrSettings())
    assert len(table.table.row_lines) == 3


def test_two_tables_of_equal_width_stay_separate() -> None:
    page = grid([300, 420, 540], COLUMNS)
    page = grid([900, 1020, 1140], COLUMNS, image=page)
    draw = ImageDraw.Draw(page)
    for top in range(600, 860, 40):  # text between the tables
        draw.rectangle((LEFT, top, RIGHT, top + 12), fill=30)
    tables = detect_tables(page, OcrSettings())
    assert [len(t.table.row_lines) for t in tables] == [3, 3]


def test_a_vertical_rule_with_a_small_gap_still_separates_columns() -> None:
    page = grid(ROWS, COLUMNS)
    ImageDraw.Draw(page).rectangle((899, 600, 903, 603), fill=255)
    (table,) = detect_tables(page, OcrSettings())
    assert len(table.table.column_lines) == 4


def test_lines_without_column_rules_are_not_a_table() -> None:
    page = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(page)
    for y in (400, 520):
        draw.rectangle((LEFT, y, RIGHT, y + 2), fill=0)
    assert detect_tables(page, OcrSettings()) == []


def test_erasing_rules_keeps_cell_content() -> None:
    page = grid(ROWS, COLUMNS)
    ImageDraw.Draw(page).rectangle((300, 450, 340, 480), fill=0)  # "text" in a cell
    tables = detect_tables(page, OcrSettings())
    erased = erase_rules(page, tables, OcrSettings())
    assert erased.crop((LEFT - 2, 399, RIGHT + 4, 404)).getextrema() == (255, 255)
    assert erased.crop((899, 400, 904, 763)).getextrema() == (255, 255)
    assert erased.crop((300, 450, 341, 481)).getextrema()[0] == 0
    assert page.crop((LEFT, 400, RIGHT, 403)).getextrema()[0] == 0  # the input is unchanged


# --- ink ------------------------------------------------------------------------------------------


def test_ink_measures_tell_dark_from_grey_and_bold_from_regular() -> None:
    page = Image.new("L", (300, 100), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((10, 10, 49, 49), fill=40)  # black, solid
    draw.rectangle((110, 10, 149, 49), fill=130)  # grey heading ink
    for x in range(210, 250, 4):  # thin strokes
        draw.line((x, 10, x, 49), fill=40)
    black = ink_measures(page, Box(x0=10, y0=10, x1=50, y1=50))
    grey = ink_measures(page, Box(x0=110, y0=10, x1=150, y1=50))
    thin = ink_measures(page, Box(x0=210, y0=10, x1=250, y1=50))
    assert black[0] == 40 and grey[0] == 130
    assert black[1] > thin[1] > 0


def test_ink_measures_of_an_empty_or_outside_box_are_blank() -> None:
    page = Image.new("L", (100, 100), 255)
    assert ink_measures(page, Box(x0=200, y0=200, x1=210, y1=210)) == (255.0, 0.0)


def test_erasing_a_rule_keeps_letters_that_touch_it() -> None:
    """A capital or ascender touching the rule from below must keep its top: erasing the whole
    padded band turned "Field" into "Flela" on a development page."""
    page = grid(ROWS, COLUMNS)
    draw = ImageDraw.Draw(page)
    draw.rectangle((300, 403, 305, 440), fill=0)  # a stem rising from the cell into the rule
    draw.rectangle((600, 360, 605, 440), fill=0)  # a stroke crossing the rule
    tables = detect_tables(page, OcrSettings())
    erased = erase_rules(page, tables, OcrSettings())
    stem = erased.crop((300, 402, 306, 441))
    assert stem.getextrema()[0] == 0
    assert all(erased.getpixel((302, y)) == 0 for y in range(403, 441))  # the stem is whole
    assert erased.crop((600, 360, 606, 441)).getextrema() == (0, 0)  # the crossing is kept
    assert erased.crop((400, 398, 500, 406)).getextrema() == (255, 255)  # the rule is gone


# --- list marks -----------------------------------------------------------------------------------

LINE_BOX = Box(x0=200, y0=50, x1=500, y1=90)  # a recognised text line, 40 px high


def marked_page(*shapes: tuple[int, int, int, int]) -> Image.Image:
    page = Image.new("L", (600, 200), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((200, 55, 499, 85), fill=30)  # the line's text
    for shape in shapes:
        draw.ellipse(shape, fill=20)
    return page


def test_a_bullet_left_of_a_line_is_found() -> None:
    (mark,) = find_marks(marked_page((143, 63, 157, 77)), [LINE_BOX])
    assert abs(mark.x0 - 143) <= 1 and abs(mark.x1 - 158) <= 1
    assert abs(mark.y0 - 63) <= 1 and abs(mark.y1 - 78) <= 1


def test_specks_and_large_shapes_are_not_bullets() -> None:
    assert find_marks(marked_page((160, 70, 162, 72)), [LINE_BOX]) == [None]
    assert find_marks(marked_page((120, 52, 150, 88)), [LINE_BOX]) == [None]
    assert find_marks(marked_page(), [LINE_BOX]) == [None]


def test_marks_far_from_the_line_are_ignored() -> None:
    assert find_marks(marked_page((20, 63, 34, 77)), [LINE_BOX]) == [None]
