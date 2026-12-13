"""Check the ``submission/`` folder against the official format (SUBMISSION.md).

It reads question ids and dates only, never reference answers, so it says whether a submission is
well formed and its quotes exist. It does not say whether an answer is right.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from app.evaluation.dataset import QuestionInput
from app.schemas.answer import Citation
from app.schemas.common import RegRef
from app.storage.catalog_models import version_key

PREDICTIONS: Final = "predictions.jsonl"
DOCUMENTS: Final = ("ARCHITECTURE.md", "EVAL_REPORT.md", "changes_applied.md")
_CREDENTIAL: Final = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|pcsk_[A-Za-z0-9_]{20,})")


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    answer: str
    as_of: str
    citations: tuple[Citation, ...]
    reg_refs: tuple[RegRef, ...]
    refused: StrictBool


def verify_submission(
    folder: Path,
    questions: Sequence[QuestionInput],
    document: Callable[[str], str | None],
) -> list[str]:
    """Every problem found, or an empty list. ``document`` returns a version's canonical text."""
    problems: list[str] = []
    for name in (*DOCUMENTS, PREDICTIONS):
        path = folder / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        if not text.strip():
            problems.append(f"{name}: missing or empty")
        if _CREDENTIAL.search(text):
            problems.append(f"{name}: looks like it holds a credential")
    path = folder / PREDICTIONS
    if path.is_file():
        problems += _predictions(path.read_text(encoding="utf-8"), questions, document)
    return problems


def _predictions(
    text: str, questions: Sequence[QuestionInput], document: Callable[[str], str | None]
) -> list[str]:
    problems: list[str] = []
    expected = {q.id: q.as_of for q in questions}
    seen: Counter[str] = Counter()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = Prediction.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError):
            problems.append(f"line {number}: not a prediction in the official format")
            continue
        seen[item.id] += 1
        if item.id not in expected:
            problems.append(f"{item.id}: not a public question")
            continue
        if item.as_of != expected[item.id]:
            problems.append(f"{item.id}: as_of {item.as_of} is not the question's date")
        if not item.answer.strip():
            problems.append(f"{item.id}: empty answer")
        if not item.refused and not item.citations and not item.reg_refs:
            # A case or calculator answer may rest on a regulation alone.
            problems.append(f"{item.id}: an answer with no citation or regulation reference")
        for citation in item.citations:
            key = version_key(citation.doc_id, citation.version)
            source = document(key)
            if source is None:
                problems.append(f"{item.id}: {key} is not in the corpus")
            elif citation.quote not in source:
                problems.append(f"{item.id}: a quote is not in {key}, word for word")
    problems += [f"{i}: no prediction" for i in expected if not seen[i]]
    problems += [f"{i}: predicted {n} times" for i, n in seen.items() if n > 1]
    return problems
