"""OCR settings, runtime identity, transcript format and coordinate transforms.

A transcript is the raw result of recognising one scanned PDF: per page, the words Tesseract found
(with confidence and boxes) and the ruled tables found in the image. Coordinates exist in three
spaces: the preprocessed image (``box``, scaled and deskewed, where Tesseract ran), the original
page image (``original_box``) and the PDF page in points (``pdf_box``). ``PageTransform`` maps the
original image to the preprocessed one and back; ``Placement`` maps the original image to the page.

``fingerprint`` is the SHA-256 of ``fingerprint_input``: the PDF's SHA-256, every preprocessing and
OCR setting (thread limit included), and the runtime identity (engine and Leptonica versions, model
hash, installed package list hash, Python, Pillow and pdfplumber versions, the container's
``OMP_THREAD_LIMIT`` and the hash of the recognition code). ``transcript_problems`` compares a
transcript with the current pins so that a stale transcript is never used silently.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TRANSCRIPT_FORMAT_VERSION: Final = 2  # 2: list marks
PINNED_ENGINE: Final = "tesseract 5.5.0"
# tessdata_best eng.traineddata at commit e12c65a915945e4c28e237a9b52bc4a8f39a0cec (Apache-2.0)
PINNED_MODEL_SHA256: Final = "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba"
PINNED_THREAD_LIMIT: Final = "1"
# SHA-256 of /opt/runtime-packages.txt in policypilot-ocr:1 (Debian snapshot 20261207T000000Z);
# identical to the package list of the spike image.
PINNED_RUNTIME_PACKAGES_SHA256: Final = (
    "68ce91f65965658d40a704b370f59ac1066f57bca37571a4e9f9c750887536f1"
)
# The recognition stage: a change to any of these files changes every fingerprint.
PIPELINE_MODULES: Final = ("models.py", "preprocess.py", "tesseract.py", "runner.py")

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Finite = Annotated[float, Field(allow_inf_nan=False)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PositiveInt = Annotated[int, Field(ge=1)]
NonNegative = Annotated[int, Field(ge=0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OcrSettings(_Frozen):
    """Every setting that affects recognition. Defaults are the settings frozen after the spike,
    except ``scale``/``dpi`` (2.75/302 until Task 09B tuning iteration 2 chose 2.0/220 on the
    development pages; see docs/TASK_09B_OCR.md)."""

    scale: PositiveFloat = 2.0  # upscaling of the page image before recognition
    median_filter: Annotated[int, Field(ge=0)] = 0  # kernel size; 0 = none (it erases table rules)
    deskew: bool = True
    deskew_max_degrees: PositiveFloat = 3.0
    deskew_step_degrees: PositiveFloat = 0.1
    rule_threshold: Annotated[int, Field(ge=1, le=255)] = 160  # darker pixels count as ink
    horizontal_rule_fraction: PositiveFloat = 0.15  # shortest horizontal rule, of image width
    vertical_rule_fraction: PositiveFloat = 0.012  # shortest vertical rule, of image height
    rule_gap_px: NonNegative = 6  # gaps up to this long inside a rule are bridged (gap merging)
    rule_alignment_px: PositiveFloat = 25.0  # rules of one table start and end within this
    erase_rules_pad: NonNegative = 2  # table rules are erased this far beyond their ink
    language: Literal["eng"] = "eng"
    engine_mode: Literal[1] = 1  # LSTM only
    page_segmentation_mode: Annotated[int, Field(ge=0, le=13)] = 3
    thresholding_method: Annotated[int, Field(ge=0, le=2)] = 0
    dpi: PositiveInt = 220
    preserve_interword_spaces: Literal[0, 1] = 0
    thread_limit: PositiveInt = 1  # OMP_THREAD_LIMIT for Tesseract
    timeout_seconds: PositiveFloat = 300.0  # per page


class RuntimeIdentity(_Frozen):
    """What ran the recognition; every field is part of the fingerprint."""

    tesseract_version: str
    leptonica_version: str
    model_sha256: Sha256
    runtime_packages_sha256: Sha256  # of the container's sorted dpkg package=version list
    python_version: str
    pillow_version: str
    pdfplumber_version: str
    thread_limit: str  # OMP_THREAD_LIMIT as set in the container environment
    pipeline_code_sha256: Sha256


class FingerprintInput(_Frozen):
    format_version: PositiveInt
    input_sha256: Sha256
    settings: OcrSettings
    runtime: RuntimeIdentity


def compute_fingerprint(source: FingerprintInput) -> str:
    canonical = json.dumps(
        source.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def pipeline_code_sha256() -> str:
    """Hash of the recognition-stage source files (names and exact bytes)."""
    digest = hashlib.sha256()
    folder = Path(__file__).parent
    for name in PIPELINE_MODULES:
        path = folder / name
        if path.is_file():
            data = path.read_bytes()
            digest.update(f"{name}\0{len(data)}\0".encode())
            digest.update(data)
    return digest.hexdigest()


class Box(_Frozen):
    x0: Finite
    y0: Finite
    x1: Finite
    y1: Finite

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError("a box needs x0 <= x1 and y0 <= y1")
        return self

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


class PageTransform(_Frozen):
    """Original page image -> preprocessed image: scale, then rotate about the scaled centre.

    ``rotation_degrees`` follows Pillow's ``Image.rotate``: positive turns counter-clockwise.
    """

    original_width: PositiveInt
    original_height: PositiveInt
    output_width: PositiveInt
    output_height: PositiveInt
    rotation_degrees: Finite

    def _parts(self) -> tuple[float, float, float, float, float, float]:
        radians = math.radians(self.rotation_degrees)
        return (
            self.output_width / self.original_width,
            self.output_height / self.original_height,
            self.output_width / 2,
            self.output_height / 2,
            math.cos(radians),
            math.sin(radians),
        )

    def forward(self, x: float, y: float) -> tuple[float, float]:
        sx, sy, cx, cy, cos, sin = self._parts()
        dx, dy = x * sx - cx, y * sy - cy
        return cx + dx * cos + dy * sin, cy - dx * sin + dy * cos

    def inverse(self, x: float, y: float) -> tuple[float, float]:
        sx, sy, cx, cy, cos, sin = self._parts()
        dx, dy = x - cx, y - cy
        return (dx * cos - dy * sin + cx) / sx, (dx * sin + dy * cos + cy) / sy

    def inverse_box(self, box: Box) -> Box:
        """The smallest original-image box that contains the four mapped corners."""
        corners = [self.inverse(x, y) for x in (box.x0, box.x1) for y in (box.y0, box.y1)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        return Box(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))


class Placement(_Frozen):
    """Where the page image is drawn on the PDF page, in points from the page's top-left corner."""

    page_width: PositiveFloat
    page_height: PositiveFloat
    x0: Finite
    top: Finite
    x1: Finite
    bottom: Finite

    def to_points(self, box: Box, image_width: int, image_height: int) -> Box:
        sx = (self.x1 - self.x0) / image_width
        sy = (self.bottom - self.top) / image_height
        return Box(
            x0=self.x0 + box.x0 * sx,
            y0=self.top + box.y0 * sy,
            x1=self.x0 + box.x1 * sx,
            y1=self.top + box.y1 * sy,
        )


class OcrWord(_Frozen):
    text: Annotated[str, Field(min_length=1)]
    confidence: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
    block: NonNegative  # Tesseract's block, paragraph, line and word numbers
    paragraph: NonNegative
    line: NonNegative
    word: NonNegative
    box: Box  # preprocessed image pixels
    original_box: Box  # original page image pixels
    pdf_box: Box  # PDF points from the page's top-left corner
    ink: Annotated[float, Field(ge=0, le=255)]  # 10th-percentile grey level in the original box
    dark_fraction: Annotated[float, Field(ge=0, le=1)]  # share of dark original pixels (boldness)


def _increasing(values: tuple[float, ...]) -> bool:
    return all(later > earlier for earlier, later in zip(values, values[1:], strict=False))


class RuledTable(_Frozen):
    """A ruled table in preprocessed pixels: positions of its horizontal and vertical rules."""

    row_lines: Annotated[tuple[Finite, ...], Field(min_length=2)]
    column_lines: Annotated[tuple[Finite, ...], Field(min_length=3)]

    @model_validator(mode="after")
    def _check_lines(self) -> Self:
        if not (_increasing(self.row_lines) and _increasing(self.column_lines)):
            raise ValueError("table rule positions must be strictly increasing")
        return self


class OcrPage(_Frozen):
    number: PositiveInt
    image_sha256: Sha256  # of the embedded image stream exactly as stored in the PDF
    placement: Placement
    transform: PageTransform
    preprocessed_sha256: Sha256  # of the PNG given to Tesseract
    tsv_sha256: Sha256  # of Tesseract's TSV output
    words: tuple[OcrWord, ...]
    tables: tuple[RuledTable, ...]
    marks: tuple[Box, ...] = ()  # bullet-like blobs left of text lines (preprocessed pixels)


class OcrTranscript(_Frozen):
    fingerprint: Sha256
    fingerprint_input: FingerprintInput
    pages: Annotated[tuple[OcrPage, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.fingerprint != compute_fingerprint(self.fingerprint_input):
            raise ValueError("fingerprint does not match fingerprint_input")
        if [page.number for page in self.pages] != list(range(1, len(self.pages) + 1)):
            raise ValueError("pages must be numbered from 1 without gaps")
        return self


def runtime_problems(
    settings: OcrSettings,
    runtime: RuntimeIdentity,
    runtime_packages_sha256: str = PINNED_RUNTIME_PACKAGES_SHA256,
) -> list[str]:
    """Reasons why ``settings`` and ``runtime`` are not the pinned OCR configuration."""
    problems = []
    if settings != OcrSettings():
        problems.append("settings differ from the current pinned settings")
    if runtime.tesseract_version != PINNED_ENGINE:
        problems.append(f"engine {runtime.tesseract_version!r} is not the pinned {PINNED_ENGINE!r}")
    if runtime.model_sha256 != PINNED_MODEL_SHA256:
        problems.append("recognition model hash differs from the pinned model")
    if runtime.thread_limit != PINNED_THREAD_LIMIT:
        problems.append(
            f"thread limit {runtime.thread_limit!r} is not the pinned {PINNED_THREAD_LIMIT!r}"
        )
    if runtime.pipeline_code_sha256 != pipeline_code_sha256():
        problems.append("recognition pipeline code has changed since the transcript was made")
    if runtime.runtime_packages_sha256 != runtime_packages_sha256:
        problems.append("container package list differs from the pinned runtime")
    return problems


def transcript_problems(
    transcript: OcrTranscript,
    input_sha256: str,
    settings: OcrSettings | None = None,
    runtime_packages_sha256: str = PINNED_RUNTIME_PACKAGES_SHA256,
) -> list[str]:
    """Reasons why ``transcript`` must not be used for the PDF with ``input_sha256``; empty if none.

    ``settings`` are the settings the caller expects (default: the pinned settings).
    """
    source = transcript.fingerprint_input
    problems = []
    if source.format_version != TRANSCRIPT_FORMAT_VERSION:
        problems.append(
            f"transcript format {source.format_version} is not {TRANSCRIPT_FORMAT_VERSION}"
        )
    if source.input_sha256 != input_sha256:
        problems.append("transcript was made from different input bytes")
    if source.settings != (settings or OcrSettings()):
        problems.append("transcript settings differ from the expected settings")
    problems.extend(
        p
        for p in runtime_problems(source.settings, source.runtime, runtime_packages_sha256)
        if not p.startswith("settings")
    )
    return problems
