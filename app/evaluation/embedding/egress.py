"""Stage-specific egress allowlists based on approved provenance and content hashes.

What may leave the machine is decided by *where a text came from*, not by scanning it for gold
values (legitimate corpus text can contain the same words as a gold quote). A ``PayloadPlan`` lists
every approved text as ``(kind, source_ref, sha256)``: a chunk of an eligible catalog version, an
evaluable question of the stage's own split, a derivation-validation chunk, or a synthetic
availability string. ``EgressGuard`` wraps any ``EmbeddingClient`` and refuses a request before
it is passed on if a text's SHA-256 is not in the plan, or if the (model, dimensions) call is
not approved.
A held-out question, a gold answer, a relevance label or excluded OCR text has no entry in a
development plan, so it cannot be sent whatever it says. The plan's own SHA-256 is what an approval
binds.
"""

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from app.evaluation.embedding.client import EmbeddingClient, EmbeddingRequest, EmbeddingResponse
from app.evaluation.embedding.config import RunConfig
from app.evaluation.embedding.pool import Pool

SYNTHETIC_TEXTS: Final = (
    "alpha availability check sentence number one",
    "bravo synthetic sentence number two for ordering",
    "charlie third synthetic sentence about nothing in particular",
)


class EgressViolationError(Exception):
    """A request contained a text or call that the stage's approved payload does not allow."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class PayloadItem:
    kind: str  # chunk | question | validation | synthetic
    source_ref: str
    text_sha256: str


@dataclass(frozen=True)
class PayloadPlan:
    stage: str
    items: tuple[PayloadItem, ...]
    calls: frozenset[tuple[str, int | None]]  # approved (model, requested dimensions)

    @property
    def sha256(self) -> str:
        lines = sorted(f"{i.kind}|{i.source_ref}|{i.text_sha256}" for i in self.items)
        lines += sorted(f"call|{model}|{dims}" for model, dims in self.calls)
        return hashlib.sha256((self.stage + "\n" + "\n".join(lines)).encode()).hexdigest()

    def allowed_hashes(self) -> frozenset[str]:
        return frozenset(i.text_sha256 for i in self.items)

    def counts(self) -> dict[str, int]:
        unique: dict[str, set[str]] = {}
        for item in self.items:
            unique.setdefault(item.kind, set()).add(item.text_sha256)
        return {kind: len(hashes) for kind, hashes in sorted(unique.items())}

    def calls_as_strings(self) -> list[str]:
        return sorted(f"{model}:{'native' if dims is None else dims}" for model, dims in self.calls)


def development_payload(
    pool: Pool,
    questions: Sequence[tuple[str, str]],
    validation_texts: Iterable[str],
    config: RunConfig,
) -> PayloadPlan:
    """Eligible chunks, the evaluable *development* questions and the validation sample."""
    items = [PayloadItem("chunk", c.chunk_id, c.text_sha256) for c in pool.chunks]
    items += [PayloadItem("question", qid, sha256_text(text)) for qid, text in questions]
    items += [
        PayloadItem("validation", f"validation:{sha256_text(t)[:16]}", sha256_text(t))
        for t in validation_texts
    ]
    calls: set[tuple[str, int | None]] = {(run.model, None) for run in config.runs}
    calls |= {
        (c.model, c.dimensions) for c in config.candidates if c.id in config.index_candidate_ids
    }
    return PayloadPlan("development", tuple(items), frozenset(calls))


def confirmation_payload(
    questions: Sequence[tuple[str, str]], model: str, dimensions: int | None = None
) -> PayloadPlan:
    """Only the evaluable *held-out* question strings, for the chosen candidate's model.

    ``dimensions`` is set when the candidate's vectors are requested directly at that dimension."""
    items = [PayloadItem("question", qid, sha256_text(text)) for qid, text in questions]
    return PayloadPlan("confirmation", tuple(items), frozenset({(model, dimensions)}))


def availability_payload(config: RunConfig) -> PayloadPlan:
    """Three synthetic strings; no corpus text, question or gold."""
    items = [
        PayloadItem("synthetic", f"synthetic:{n}", sha256_text(text))
        for n, text in enumerate(SYNTHETIC_TEXTS, start=1)
    ]
    calls: set[tuple[str, int | None]] = {(run.model, None) for run in config.runs}
    calls |= {
        (c.model, c.dimensions) for c in config.candidates if c.id in config.index_candidate_ids
    }
    return PayloadPlan("availability", tuple(items), frozenset(calls))


class EgressGuard:
    """An ``EmbeddingClient`` that forwards only what its payload plan allows."""

    def __init__(self, inner: EmbeddingClient, payload: PayloadPlan) -> None:
        self._inner = inner
        self._allowed = payload.allowed_hashes()
        self._calls = payload.calls
        self.stage = payload.stage

    def retrieve_model(self, model: str) -> dict[str, object]:
        """Model lookup carries no payload; only models of an approved call may be asked about."""
        if model not in {m for m, _ in self._calls}:
            raise EgressViolationError(f"{self.stage}: model {model!r} is not approved")
        lookup = getattr(self._inner, "retrieve_model", None)
        if lookup is None:
            raise EgressViolationError("the underlying client cannot look models up")
        result: dict[str, object] = lookup(model)
        return result

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        if (request.model, request.dimensions) not in self._calls:
            raise EgressViolationError(
                f"{self.stage}: the call ({request.model}, dimensions={request.dimensions}) is not "
                "approved for this stage; nothing was sent"
            )
        for text in request.inputs:
            if sha256_text(text) not in self._allowed:
                raise EgressViolationError(
                    f"{self.stage}: a text with SHA-256 {sha256_text(text)[:12]}… is not in the "
                    "approved payload; nothing was sent"
                )
        return self._inner.embed(request)
