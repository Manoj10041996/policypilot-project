"""The recognition stage: one scanned PDF in, one ``OcrTranscript`` out.

Runs only inside the pinned OCR container. A scanned page must have no text layer and exactly one
JPEG image; anything else is refused with ``OcrInputError`` rather than guessed at. For each page
the image stream is decoded exactly as stored, preprocessed (``preprocess``), its ruled tables are
found and erased, and the result is recognised by Tesseract; bullet-like marks left of the
recognised lines are recorded. Every word keeps its preprocessed box, the box mapped back to the
original image through the page transform, and the box in PDF points, plus ink measures taken from
the original pixels (used later to tell headings and bold text).
"""

import hashlib
import io
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pdfplumber
from PIL import Image

from app.ingestion.ocr.models import (
    TRANSCRIPT_FORMAT_VERSION,
    Box,
    FingerprintInput,
    OcrPage,
    OcrSettings,
    OcrTranscript,
    OcrWord,
    Placement,
    RuntimeIdentity,
    compute_fingerprint,
    pipeline_code_sha256,
)
from app.ingestion.ocr.preprocess import (
    detect_tables,
    erase_rules,
    find_marks,
    ink_measures,
    preprocess,
)
from app.ingestion.ocr.tesseract import Runner, engine_versions, parse_tsv, run_tesseract

MODEL_FILE: Final = "eng.traineddata"
JPEG_FILTER: Final = "DCTDecode"
DECIMALS: Final = 2  # rounding of mapped coordinates


class OcrInputError(Exception):
    """The input is not a plain scanned PDF, or the OCR runtime is incomplete."""


@dataclass(frozen=True, slots=True)
class PageImage:
    number: int
    data: bytes  # the image stream exactly as stored (JPEG)
    placement: Placement


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _filter_names(stream: object) -> list[str]:
    get_filters = getattr(stream, "get_filters", None)
    if get_filters is None:
        return []
    return [str(name).strip("/'") for name, _ in get_filters()]


def page_images(data: bytes) -> list[PageImage]:
    """The single JPEG of every page, with where it is drawn on the page."""
    found = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            number = page.page_number
            if any(char["text"].strip() for char in page.chars):
                raise OcrInputError(f"page {number} has a text layer; it is not a scan")
            images = page.images
            if len(images) != 1:
                raise OcrInputError(f"page {number} has {len(images)} images; one expected")
            image = images[0]
            stream = image["stream"]
            if _filter_names(stream) != [JPEG_FILTER]:
                raise OcrInputError(f"page {number} image is not a JPEG ({JPEG_FILTER})")
            found.append(
                PageImage(
                    number=number,
                    data=stream.get_rawdata(),
                    placement=Placement(
                        page_width=float(page.width),
                        page_height=float(page.height),
                        x0=float(image["x0"]),
                        top=float(image["top"]),
                        x1=float(image["x1"]),
                        bottom=float(image["bottom"]),
                    ),
                )
            )
    return found


def runtime_identity(
    settings: OcrSettings, tessdata_dir: Path, packages_file: Path, runner: Runner = subprocess.run
) -> RuntimeIdentity:
    """Identify the engine, model, installed packages, thread limit and recognition code."""
    model = tessdata_dir / MODEL_FILE
    if not model.is_file():
        raise OcrInputError(f"recognition model {MODEL_FILE} not found in the tessdata folder")
    if not packages_file.is_file():
        raise OcrInputError("runtime package list not found; build the OCR image")
    engine, leptonica = engine_versions(runner)
    return RuntimeIdentity(
        tesseract_version=engine,
        leptonica_version=leptonica,
        model_sha256=_sha256(model.read_bytes()),
        runtime_packages_sha256=_sha256(packages_file.read_bytes()),
        python_version=platform.python_version(),
        pillow_version=Image.__version__,  # type: ignore[attr-defined]
        pdfplumber_version=pdfplumber.__version__,
        thread_limit=str(settings.thread_limit),
        pipeline_code_sha256=pipeline_code_sha256(),
    )


def _rounded(box: Box) -> Box:
    return Box(
        x0=round(box.x0, DECIMALS),
        y0=round(box.y0, DECIMALS),
        x1=round(box.x1, DECIMALS),
        y1=round(box.y1, DECIMALS),
    )


def recognise_page(
    page: PageImage, settings: OcrSettings, tessdata_dir: Path, runner: Runner = subprocess.run
) -> OcrPage:
    original = Image.open(io.BytesIO(page.data))
    original.load()
    grey = original.convert("L")
    image, transform = preprocess(grey, settings)
    tables = detect_tables(image, settings)
    erased = erase_rules(image, tables, settings)
    buffer = io.BytesIO()
    erased.save(buffer, format="PNG", compress_level=1)
    png = buffer.getvalue()
    tsv = run_tesseract(png, settings, tessdata_dir, runner)
    recognised = parse_tsv(tsv)
    lines: dict[tuple[int, int, int], list[Box]] = {}
    for found in recognised:
        lines.setdefault((found.block, found.paragraph, found.line), []).append(found.box)
    line_boxes = [
        Box(
            x0=min(b.x0 for b in boxes),
            y0=min(b.y0 for b in boxes),
            x1=max(b.x1 for b in boxes),
            y1=max(b.y1 for b in boxes),
        )
        for boxes in lines.values()
    ]
    marks = tuple(dict.fromkeys(m for m in find_marks(erased, line_boxes) if m is not None))
    words = []
    for found in recognised:
        original_box = _rounded(transform.inverse_box(found.box))
        ink, dark = ink_measures(grey, original_box)
        words.append(
            OcrWord(
                text=found.text,
                confidence=found.confidence,
                block=found.block,
                paragraph=found.paragraph,
                line=found.line,
                word=found.word,
                box=found.box,
                original_box=original_box,
                pdf_box=_rounded(page.placement.to_points(original_box, grey.width, grey.height)),
                ink=ink,
                dark_fraction=round(dark, 4),
            )
        )
    return OcrPage(
        number=page.number,
        image_sha256=_sha256(page.data),
        placement=page.placement,
        transform=transform,
        preprocessed_sha256=_sha256(png),
        tsv_sha256=_sha256(tsv.encode("utf-8")),
        words=tuple(words),
        tables=tuple(table.table for table in tables),
        marks=marks,
    )


def recognise_pdf(
    data: bytes,
    settings: OcrSettings,
    tessdata_dir: Path,
    runtime: RuntimeIdentity,
    runner: Runner = subprocess.run,
    pages: Sequence[PageImage] | None = None,
) -> OcrTranscript:
    """Recognise every page of a scanned PDF and fingerprint the result."""
    source = FingerprintInput(
        format_version=TRANSCRIPT_FORMAT_VERSION,
        input_sha256=_sha256(data),
        settings=settings,
        runtime=runtime,
    )
    images = page_images(data) if pages is None else pages
    return OcrTranscript(
        fingerprint=compute_fingerprint(source),
        fingerprint_input=source,
        pages=tuple(recognise_page(page, settings, tessdata_dir, runner) for page in images),
    )
