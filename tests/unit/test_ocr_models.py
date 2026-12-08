"""OCR settings, runtime identity, transcript fingerprint and the page coordinate transform."""

import hashlib
import math

import pytest
from pydantic import ValidationError

from app.ingestion.ocr.models import (
    PINNED_ENGINE,
    PINNED_MODEL_SHA256,
    PINNED_RUNTIME_PACKAGES_SHA256,
    PINNED_THREAD_LIMIT,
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
    RuntimeIdentity,
    compute_fingerprint,
    pipeline_code_sha256,
    runtime_problems,
    transcript_problems,
)

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()


def runtime(**changes: object) -> RuntimeIdentity:
    values: dict[str, object] = {
        "tesseract_version": PINNED_ENGINE,
        "leptonica_version": "leptonica-1.84.1",
        "model_sha256": PINNED_MODEL_SHA256,
        "runtime_packages_sha256": PINNED_RUNTIME_PACKAGES_SHA256,
        "python_version": "3.13.12",
        "pillow_version": "12.0.0",
        "pdfplumber_version": "0.11.11",
        "thread_limit": PINNED_THREAD_LIMIT,
        "pipeline_code_sha256": pipeline_code_sha256(),
    }
    values.update(changes)
    return RuntimeIdentity.model_validate(values)


def fingerprint_input(**changes: object) -> FingerprintInput:
    values: dict[str, object] = {
        "format_version": TRANSCRIPT_FORMAT_VERSION,
        "input_sha256": SHA_B,
        "settings": OcrSettings(),
        "runtime": runtime(),
    }
    values.update(changes)
    return FingerprintInput.model_validate(values)


def transform(angle: float = 0.0) -> PageTransform:
    return PageTransform(
        original_width=1000,
        original_height=1300,
        output_width=2750,
        output_height=3575,
        rotation_degrees=angle,
    )


def page(number: int = 1, words: tuple[OcrWord, ...] = ()) -> OcrPage:
    return OcrPage(
        number=number,
        image_sha256=SHA_A,
        placement=Placement(
            page_width=612.0, page_height=792.0, x0=0.0, top=0.0, x1=612.0, bottom=792.0
        ),
        transform=transform(),
        preprocessed_sha256=SHA_A,
        tsv_sha256=SHA_A,
        words=words,
        tables=(),
    )


def transcript(pages: tuple[OcrPage, ...] = (), **changes: object) -> OcrTranscript:
    source = fingerprint_input(**changes)
    return OcrTranscript(
        fingerprint=compute_fingerprint(source),
        fingerprint_input=source,
        pages=pages or (page(),),
    )


# --- settings -------------------------------------------------------------------------------------


def test_default_settings_are_the_frozen_settings() -> None:
    # The spike settings, with scale/dpi from Task 09B tuning iteration 2 (was 2.75/302).
    settings = OcrSettings()
    assert (settings.scale, settings.median_filter, settings.deskew) == (2.0, 0, True)
    assert (settings.thresholding_method, settings.page_segmentation_mode) == (0, 3)
    assert (settings.engine_mode, settings.dpi, settings.language) == (1, 220, "eng")
    assert (settings.preserve_interword_spaces, settings.erase_rules_pad) == (0, 2)
    assert settings.thread_limit == 1


@pytest.mark.parametrize("field", ["scale", "dpi", "thread_limit", "timeout_seconds"])
def test_settings_reject_non_positive_values(field: str) -> None:
    with pytest.raises(ValidationError):
        OcrSettings.model_validate({field: 0})


def test_settings_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        OcrSettings.model_validate({"band": 0.07})


# --- fingerprint ----------------------------------------------------------------------------------


def test_fingerprint_is_deterministic() -> None:
    assert compute_fingerprint(fingerprint_input()) == compute_fingerprint(fingerprint_input())


@pytest.mark.parametrize(
    "changes",
    [
        {"input_sha256": SHA_A},
        {"settings": OcrSettings(scale=3.0)},
        {"settings": OcrSettings(thread_limit=4)},
        {"settings": OcrSettings(erase_rules_pad=4)},
        {"settings": OcrSettings(rule_gap_px=0)},
        {"runtime": runtime(thread_limit="4")},
        {"runtime": runtime(model_sha256=SHA_A)},
        {"runtime": runtime(tesseract_version="tesseract 5.3.0")},
        {"runtime": runtime(runtime_packages_sha256=SHA_B)},
        {"runtime": runtime(pipeline_code_sha256=SHA_A)},
    ],
)
def test_fingerprint_covers_input_settings_threads_model_and_runtime(
    changes: dict[str, object],
) -> None:
    assert compute_fingerprint(fingerprint_input(**changes)) != compute_fingerprint(
        fingerprint_input()
    )


def test_transcript_rejects_a_fingerprint_that_does_not_match_its_input() -> None:
    good = transcript()
    with pytest.raises(ValidationError, match="fingerprint"):
        OcrTranscript(fingerprint=SHA_A, fingerprint_input=good.fingerprint_input, pages=good.pages)


def test_transcript_pages_are_numbered_from_one_without_gaps() -> None:
    with pytest.raises(ValidationError, match="pages"):
        transcript((page(1), page(3)))


def test_transcript_round_trips_through_json() -> None:
    word = OcrWord(
        text="Purpose",
        confidence=96.5,
        block=1,
        paragraph=1,
        line=1,
        word=1,
        box=Box(x0=100, y0=200, x1=300, y1=240),
        original_box=Box(x0=36.4, y0=72.7, x1=109.1, y1=87.3),
        pdf_box=Box(x0=22.3, y0=44.5, x1=66.8, y1=53.4),
        ink=60.0,
        dark_fraction=0.21,
    )
    original = transcript((page(1, (word,)),))
    assert OcrTranscript.model_validate_json(original.model_dump_json()) == original


# --- staleness ------------------------------------------------------------------------------------


def test_a_transcript_made_with_the_current_pins_has_no_problems() -> None:
    assert transcript_problems(transcript(), SHA_B) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"settings": OcrSettings(scale=3.0)}, "settings"),
        ({"runtime": runtime(thread_limit="4")}, "thread limit"),
        ({"runtime": runtime(model_sha256=SHA_A)}, "model"),
        ({"runtime": runtime(tesseract_version="tesseract 5.3.0")}, "engine"),
        ({"runtime": runtime(pipeline_code_sha256=SHA_A)}, "pipeline code"),
        ({"runtime": runtime(runtime_packages_sha256=SHA_A)}, "package list"),
        ({"format_version": TRANSCRIPT_FORMAT_VERSION + 1}, "format"),
        ({"input_sha256": SHA_A}, "input"),
    ],
)
def test_stale_or_mismatched_transcripts_are_reported(
    changes: dict[str, object], problem: str
) -> None:
    problems = transcript_problems(transcript(**changes), SHA_B)
    assert any(problem in item for item in problems), problems


def test_pipeline_code_hash_is_stable() -> None:
    assert pipeline_code_sha256() == pipeline_code_sha256()


# --- coordinates ----------------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [-1.3, -0.4, 0.0, 0.7, 2.9])
def test_transform_round_trip_is_exact(angle: float) -> None:
    move = transform(angle)
    for x, y in [(0.0, 0.0), (999.0, 1299.0), (512.3, 640.8), (10.0, 1200.0)]:
        back = move.inverse(*move.forward(x, y))
        assert math.isclose(back[0], x, abs_tol=1e-9)
        assert math.isclose(back[1], y, abs_tol=1e-9)


def test_transform_without_rotation_only_scales() -> None:
    assert transform().forward(100.0, 200.0) == pytest.approx((275.0, 550.0))


def test_positive_angles_rotate_counter_clockwise_like_pillow() -> None:
    """Pillow's rotate(angle) turns the image counter-clockwise about its centre."""
    move = transform(90.0)
    centre_x, centre_y = 2750 / 2, 3575 / 2
    # A point to the right of the centre moves above it.
    x, y = move.forward((centre_x + 100 * 1) / 2.75, centre_y / 2.75)
    assert x == pytest.approx(centre_x)
    assert y == pytest.approx(centre_y - 100)


def test_inverse_box_contains_every_transformed_corner() -> None:
    move = transform(1.3)
    box = Box(x0=500, y0=600, x1=900, y1=660)
    back = move.inverse_box(box)
    for x, y in [(500, 600), (900, 600), (500, 660), (900, 660)]:
        ox, oy = move.inverse(x, y)
        assert back.x0 <= ox <= back.x1
        assert back.y0 <= oy <= back.y1


def test_placement_maps_image_pixels_to_pdf_points() -> None:
    placement = Placement(
        page_width=612.0, page_height=792.0, x0=10.0, top=20.0, x1=510.0, bottom=670.0
    )
    pdf = placement.to_points(Box(x0=0, y0=0, x1=1000, y1=1300), 1000, 1300)
    assert pdf == Box(x0=10.0, y0=20.0, x1=510.0, y1=670.0)


def test_boxes_must_not_be_inverted() -> None:
    with pytest.raises(ValidationError):
        Box(x0=2, y0=0, x1=1, y1=1)


def test_ruled_tables_need_two_row_lines_and_three_column_lines_in_order() -> None:
    RuledTable(row_lines=(10.0, 50.0), column_lines=(5.0, 100.0, 200.0))
    with pytest.raises(ValidationError):
        RuledTable(row_lines=(10.0,), column_lines=(5.0, 100.0, 200.0))
    with pytest.raises(ValidationError):
        RuledTable(row_lines=(10.0, 50.0), column_lines=(5.0, 100.0))
    with pytest.raises(ValidationError):
        RuledTable(row_lines=(50.0, 10.0), column_lines=(5.0, 100.0, 200.0))


def test_runtime_problems_check_a_runtime_before_any_recognition() -> None:
    assert runtime_problems(OcrSettings(), runtime()) == []
    problems = runtime_problems(OcrSettings(thread_limit=2), runtime(thread_limit="2"))
    assert any("settings" in p for p in problems)
    assert any("thread limit" in p for p in problems)
