"""Question request contract."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import CaseId, IsoDate, NonBlankText


class AskRequest(BaseModel):
    """A question, with an optional explicit as_of date and case ID.

    The question text is kept exactly as given and must never be logged.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: Annotated[NonBlankText, Field(min_length=1, max_length=4000)]
    as_of: IsoDate | None = None
    case_id: CaseId | None = None
