"""Page-image preprocessing for OCR: deskew, scaling, ruled tables and rule erasure.

Runs inside the pinned OCR container (Pillow only). ``preprocess`` converts the original page image
to greyscale, estimates its skew, upscales it and rotates it level, and returns the
``PageTransform`` that maps original pixels to preprocessed pixels so every recognised word can be
located on the original page.

``find_marks`` looks just left of each recognised text line for a compact dark blob: Tesseract
often drops bullet glyphs, and without them list items cannot be told apart.

Ruled tables are found in the preprocessed image from long dark runs: horizontal and vertical rule
segments in the same pixel row (or column) separated by at most ``rule_gap_px`` are joined (gap
merging), so a rule broken by a scanning defect stays one rule. Consecutive aligned horizontal
rules joined by at least two vertical rules form one table; a vertical rule is a column boundary
when it covers at least ``COLUMN_COVERAGE`` of the table's height. The rules are then erased before
recognition, because Tesseract reads them as characters.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from PIL import Image, ImageFilter

from app.ingestion.ocr.models import Box, OcrSettings, PageTransform, RuledTable

SKEW_INK_LEVEL: Final = 140  # grey levels below this count as ink when measuring skew
SEGMENT_MIN_PX: Final = 12  # shortest dark run that can be part of a rule
LINE_JOIN_PX: Final = 2  # runs in pixel rows this close, overlapping, belong to one rule
MAX_RULE_THICKNESS_PX: Final = 16
COLUMN_MERGE_PX: Final = 15  # vertical rules this close are one column boundary
COLUMN_COVERAGE: Final = 0.9
DARK_LEVEL: Final = 128  # grey levels below this count as dark for ``dark_fraction``
# List marks: a compact blob left of a text line, sized relative to the line's height.
MARK_SEARCH: Final = 3.0  # how far left of the line to look, in line heights
MARK_GAP: Final = 0.15  # space kept clear just left of the line's first word
MARK_MIN: Final = 0.15  # smallest bullet side, in line heights (smaller blobs are specks)
MARK_MAX: Final = 0.6  # largest bullet side
MARK_ASPECT: Final = 1.6  # longest side / shortest side
MARK_FILL: Final = 0.5  # share of the blob's box that is dark
INK_PERCENTILE: Final = 0.10


def estimate_skew(image: Image.Image, settings: OcrSettings) -> float:
    """The rotation (degrees, Pillow convention) that makes text lines horizontal.

    Projection profile: the angle whose row sums of ink vary the most. Ties keep the smaller angle.
    """
    grey = image.convert("L")
    small = grey.resize((max(grey.width // 2, 1), max(grey.height // 2, 1)), Image.Resampling.BOX)
    ink = small.point(lambda value: 255 if value < SKEW_INK_LEVEL else 0)
    steps = round(settings.deskew_max_degrees / settings.deskew_step_degrees)
    best_angle, best_score = 0.0, -1.0
    for step in sorted(range(-steps, steps + 1), key=lambda k: (abs(k), k)):
        angle = round(step * settings.deskew_step_degrees, 4)
        rotated = ink.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        profile = rotated.resize((1, rotated.height), Image.Resampling.BOX).tobytes()
        mean = sum(profile) / len(profile)
        score = sum((value - mean) ** 2 for value in profile)
        if score > best_score:
            best_angle, best_score = angle, score
    return best_angle


def preprocess(original: Image.Image, settings: OcrSettings) -> tuple[Image.Image, PageTransform]:
    """Greyscale, deskew and upscale a page image; return it with its coordinate transform."""
    image = original.convert("L")
    width, height = round(image.width * settings.scale), round(image.height * settings.scale)
    angle = estimate_skew(image, settings) if settings.deskew else 0.0
    if settings.median_filter:
        image = image.filter(ImageFilter.MedianFilter(settings.median_filter))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    if angle:
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    transform = PageTransform(
        original_width=original.width,
        original_height=original.height,
        output_width=width,
        output_height=height,
        rotation_degrees=angle,
    )
    return image, transform


@dataclass(frozen=True, slots=True)
class Rule:
    """A rule in image pixels. ``start``/``end`` run along it (end exclusive); ``near``/``far``
    are its first and last pixel across it. For vertical rules, along = y and across = x."""

    start: int
    end: int
    near: int
    far: int

    @property
    def position(self) -> float:
        return (self.near + self.far + 1) / 2


@dataclass(frozen=True, slots=True)
class DetectedTable:
    table: RuledTable
    horizontal: tuple[Rule, ...]
    vertical: tuple[Rule, ...]


def _row_segments(binary: Image.Image, min_length: int, gap: int) -> list[tuple[int, int, int]]:
    """(row, start, end) of dark runs per pixel row, joined across gaps of at most ``gap``."""
    data, width = binary.tobytes(), binary.width
    pattern = re.compile(rb"\x00{%d,}" % SEGMENT_MIN_PX)
    found: list[tuple[int, int, int]] = []
    for y in range(binary.height):
        offset = y * width
        merged: list[list[int]] = []
        for match in pattern.finditer(data, offset, offset + width):
            start, end = match.start() - offset, match.end() - offset
            if merged and start - merged[-1][1] <= gap:
                merged[-1][1] = end
            else:
                merged.append([start, end])
        found.extend((y, start, end) for start, end in merged if end - start >= min_length)
    return found


def _rules(segments: Sequence[tuple[int, int, int]]) -> list[Rule]:
    groups: list[list[int]] = []  # [near, far, start, end]
    for y, start, end in segments:
        for group in reversed(groups):
            if y - group[1] > LINE_JOIN_PX:
                continue
            if start < group[3] and end > group[2]:
                group[1], group[2], group[3] = y, min(start, group[2]), max(end, group[3])
                break
        else:
            groups.append([y, y, start, end])
    return [
        Rule(start=start, end=end, near=near, far=far)
        for near, far, start, end in groups
        if far - near + 1 <= MAX_RULE_THICKNESS_PX
    ]


def _binary(image: Image.Image, settings: OcrSettings) -> Image.Image:
    threshold = settings.rule_threshold
    binary = image.convert("L").point(lambda value: 0 if value < threshold else 255)
    return binary.filter(ImageFilter.MinFilter(3))


def _covered(segments: Sequence[Rule], top: float, bottom: float) -> float:
    spans = sorted((max(s.start, top), min(s.end, bottom)) for s in segments)
    total, reach = 0.0, top
    for start, end in spans:
        if end > reach:
            total += end - max(start, reach)
            reach = end
    return total


def _columns(
    verticals: Sequence[Rule], top: float, bottom: float, left: float, right: float
) -> list[list[Rule]]:
    inside = sorted(
        (v for v in verticals if left - COLUMN_MERGE_PX <= v.position <= right + COLUMN_MERGE_PX),
        key=lambda v: v.position,
    )
    clusters: list[list[Rule]] = []
    for rule in inside:
        if clusters and rule.position - clusters[-1][-1].position <= COLUMN_MERGE_PX:
            clusters[-1].append(rule)
        else:
            clusters.append([rule])
    needed = COLUMN_COVERAGE * (bottom - top)
    return [c for c in clusters if _covered(c, top, bottom) >= needed]


def _connected(verticals: Sequence[Rule], upper: Rule, lower: Rule, tolerance: float) -> bool:
    left, right = min(upper.start, lower.start), max(upper.end, lower.end)
    joining = [
        v
        for v in verticals
        if left - tolerance <= v.position <= right + tolerance
        and v.start <= upper.position + tolerance
        and v.end >= lower.position - tolerance
    ]
    return len(joining) >= 2


def detect_tables(image: Image.Image, settings: OcrSettings) -> list[DetectedTable]:
    """Ruled tables of a preprocessed page image, top to bottom."""
    binary = _binary(image, settings)
    gap = settings.rule_gap_px
    horizontals = sorted(
        _rules(
            _row_segments(binary, math.ceil(image.width * settings.horizontal_rule_fraction), gap)
        ),
        key=lambda rule: rule.position,
    )
    transposed = binary.transpose(Image.Transpose.TRANSPOSE)
    verticals = _rules(
        _row_segments(transposed, math.ceil(image.height * settings.vertical_rule_fraction), gap)
    )
    tolerance = settings.rule_alignment_px
    groups: list[list[Rule]] = []
    for rule in horizontals:
        if groups:
            current = groups[-1]
            aligned = (
                abs(rule.start - current[0].start) <= tolerance
                and abs(rule.end - current[0].end) <= tolerance
            )
            if aligned and _connected(verticals, current[-1], rule, tolerance):
                current.append(rule)
                continue
        groups.append([rule])
    tables = []
    for group in groups:
        if len(group) < 2:
            continue
        top, bottom = group[0].position, group[-1].position
        left, right = min(r.start for r in group), max(r.end for r in group)
        columns = _columns(verticals, top, bottom, left, right)
        if len(columns) < 3:
            continue
        positions = [sum(r.position for r in c) / len(c) for c in columns]
        tables.append(
            DetectedTable(
                table=RuledTable(
                    row_lines=tuple(r.position for r in group), column_lines=tuple(positions)
                ),
                horizontal=tuple(group),
                vertical=tuple(rule for column in columns for rule in column),
            )
        )
    return tables


def _erase_across(
    pixels: Any,
    along: range,
    near: int,
    far: int,
    centre: float,
    dark: int,
    size: tuple[int, int],
    vertical: bool,
) -> None:
    """Paint one rule white, column by column, keeping strokes that leave the band.

    For every position along the rule, the pixels just beyond each side of the band are looked at:
    if a stroke continues on one side (a letter touching the rule), only the half of the band away
    from it is erased; if strokes continue on both sides (a crossing), nothing is erased there.
    """
    width, height = size
    limit = width if vertical else height
    middle = int(centre)

    def at(t: int, c: int) -> int:
        if not 0 <= c < limit:
            return 255
        return int(pixels[c, t] if vertical else pixels[t, c])

    for t in along:
        if not (0 <= t < (height if vertical else width)):
            continue
        before, after = at(t, near - 1) < dark, at(t, far + 1) < dark
        if before and after:
            continue
        first, last = near, far
        if after:
            last = middle
        elif before:
            first = middle + 1
        for c in range(max(first, 0), min(last, limit - 1) + 1):
            if vertical:
                pixels[c, t] = 255
            else:
                pixels[t, c] = 255


def erase_rules(
    image: Image.Image, tables: Sequence[DetectedTable], settings: OcrSettings
) -> Image.Image:
    """A copy of ``image`` with every table rule painted white (``erase_rules_pad`` beyond it),
    except where a letter stroke touches or crosses the rule (see ``_erase_across``)."""
    erased = image.convert("L").copy()
    pixels = erased.load()
    pad = settings.erase_rules_pad
    dark = settings.rule_threshold
    for table in tables:
        for rule in table.horizontal:
            _erase_across(
                pixels,
                range(rule.start - pad, rule.end + pad),
                rule.near - pad,
                rule.far + pad,
                rule.position,
                dark,
                erased.size,
                vertical=False,
            )
    for table in tables:
        for rule in table.vertical:
            _erase_across(
                pixels,
                range(rule.start - pad, rule.end + pad),
                rule.near - pad,
                rule.far + pad,
                rule.position,
                dark,
                erased.size,
                vertical=True,
            )
    return erased


def ink_measures(original: Image.Image, box: Box) -> tuple[float, float]:
    """(10th-percentile grey level, share of dark pixels) of ``original`` inside ``box``.

    The first separates grey heading text from black body text; the second separates bold from
    regular text. An empty or off-page box gives (255.0, 0.0).
    """
    x0, y0 = max(math.floor(box.x0), 0), max(math.floor(box.y0), 0)
    x1, y1 = min(math.ceil(box.x1), original.width), min(math.ceil(box.y1), original.height)
    if x1 <= x0 or y1 <= y0:
        return 255.0, 0.0
    values = sorted(original.convert("L").crop((x0, y0, x1, y1)).tobytes())
    ink = float(values[int(len(values) * INK_PERCENTILE)])
    dark = sum(1 for value in values if value < DARK_LEVEL) / len(values)
    return ink, dark


def _components(crop: Image.Image) -> list[tuple[int, int, int, int, int]]:
    """(x0, y0, x1, y1, pixel count) of 8-connected dark components of a small crop."""
    width, height = crop.size
    data = crop.tobytes()
    seen = bytearray(width * height)
    found = []
    for start in range(width * height):
        if seen[start] or data[start] >= DARK_LEVEL:
            continue
        seen[start] = 1
        stack, count = [start], 0
        x0 = x1 = start % width
        y0 = y1 = start // width
        while stack:
            index = stack.pop()
            count += 1
            x, y = index % width, index // width
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        neighbour = ny * width + nx
                        if not seen[neighbour] and data[neighbour] < DARK_LEVEL:
                            seen[neighbour] = 1
                            stack.append(neighbour)
        found.append((x0, y0, x1 + 1, y1 + 1, count))
    return found


def find_marks(image: Image.Image, lines: Sequence[Box]) -> list[Box | None]:
    """For each text line box, the bullet-like blob just left of it, or None."""
    grey = image.convert("L")
    marks: list[Box | None] = []
    for line in lines:
        height = line.height
        left = max(math.floor(line.x0 - MARK_SEARCH * height), 0)
        right = math.floor(line.x0 - MARK_GAP * height)
        top, bottom = max(math.floor(line.y0), 0), min(math.ceil(line.y1), grey.height)
        best: Box | None = None
        if right > left and bottom > top:
            for x0, y0, x1, y1, count in _components(grey.crop((left, top, right, bottom))):
                w, h = x1 - x0, y1 - y0
                if not (MARK_MIN * height <= min(w, h) and max(w, h) <= MARK_MAX * height):
                    continue
                if max(w, h) / min(w, h) > MARK_ASPECT or count / (w * h) < MARK_FILL:
                    continue
                if best is None or left + x0 > best.x0:
                    best = Box(x0=left + x0, y0=top + y0, x1=left + x1, y1=top + y1)
        marks.append(best)
    return marks
