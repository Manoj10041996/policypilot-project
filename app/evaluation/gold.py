"""Gold answers, loaded only for scoring.

``app.evaluation.dataset.QuestionInput`` (question and date) is what the application may see.
``AnswerKey`` is read by the scorer after the answers exist; nothing here reaches the runtime
pipeline.
"""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from app.evaluation.dataset import DatasetError, GoldCitation


class AnswerKey(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    qtype: str
    answer: str
    citations: tuple[GoldCitation, ...] = ()
    reg_refs: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()


def load_answer_keys(path: Path, *, expected_sha256: str) -> dict[str, AnswerKey]:
    """The keys of the same file the inputs came from; a changed file is refused."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise DatasetError(f"cannot read {path.name}: {error.strerror}") from error
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise DatasetError(f"{path.name} changed while it was being evaluated")
    keys: dict[str, AnswerKey] = {}
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            key = AnswerKey.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as error:
            # Name the line only: the message would repeat gold text.
            raise DatasetError(
                f"{path.name} line {number}: not a usable answer key ({type(error).__name__})"
            ) from None
        keys[key.id] = key
    return keys
