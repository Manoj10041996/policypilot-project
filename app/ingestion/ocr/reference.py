"""Reference transcriptions: what a person reads on sampled scanned pages.

One JSON file per page (``<dir>/pages/<DOC>_p<NN>.json``), written by reading the page image, never
from OCR output. ``review_status`` stays ``pending_user_review`` until the user has checked the
transcription against the image; only ``reviewed`` references can make OCR text
``source_verified``. ``role`` keeps development pages (used to set layout thresholds) apart from
held-out pages (used once, after the thresholds are frozen); a held-out page that has been measured
and then used for tuning becomes ``development`` with ``former_role = "held_out"``.
``source_sha256`` binds the reference to the exact PDF bytes.
"""

import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

PAGES_FOLDER = "pages"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ReferenceBlock(_Frozen):
    kind: Literal["heading", "paragraph", "list_item", "table"]
    text: str | None = None
    label: str | None = None  # list items: the printed bullet or number, not part of the text
    rows: tuple[tuple[str, ...], ...] | None = None  # tables: cell texts row by row
    continues_from_previous_page: bool = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.kind == "table":
            if not self.rows or self.text is not None:
                raise ValueError("a table needs rows and no text")
        elif not self.text or self.rows is not None:
            raise ValueError(f"a {self.kind} needs text and no rows")
        if self.label is not None and self.kind != "list_item":
            raise ValueError("only list items have labels")
        return self


class ReferencePage(_Frozen):
    document: Annotated[str, Field(min_length=1)]
    page: Annotated[int, Field(ge=1)]
    role: Literal["development", "held_out"]
    # Set when a page changed role: "held_out" marks a page measured as held-out and then moved to
    # development/regression use (its held-out result can no longer be independent).
    former_role: Literal["held_out"] | None = None
    review_status: Literal["pending_user_review", "reviewed"]
    source_path: str  # below the corpus root: a locator
    source_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    # SHA-256 of the page image the transcription was read from (the image stream exactly as stored
    # in the PDF). A reference verifies OCR text only when this equals the recognised page's image.
    image_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    page_header: str
    page_footer: str
    metadata_table: dict[str, str] | None = None  # page 1: printed label -> printed value
    blocks: tuple[ReferenceBlock, ...]
    uncertain: tuple[str, ...] = ()

    @property
    def reviewed(self) -> bool:
        return self.review_status == "reviewed"


class ReferenceError(Exception):
    """A reference transcription file is unreadable or invalid."""


def load_references(directory: Path) -> list[ReferencePage]:
    """Every reference page in ``directory/pages``, ordered by document and page."""
    found = []
    for path in sorted((directory / PAGES_FOLDER).glob("*.json")):
        try:
            found.append(ReferencePage.model_validate(json.loads(path.read_text(encoding="utf-8"))))
        except (ValueError, ValidationError) as error:
            raise ReferenceError(f"{path.name} is not a valid reference transcription") from error
    return sorted(found, key=lambda ref: (ref.document, ref.page))
