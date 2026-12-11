"""Structure-aware chunking over a parsed document's own blocks (Task 19).

Chunks are built only from a document's already-extracted blocks (``app.ingestion.models``),
never by re-splitting raw text: a chunk's boundary always falls on a block boundary, so a table
row or a heading is never torn across two chunks (ingestion rules §6). Every chunk's offsets are
exact positions in the document's own ``canonical_text``, so a chunk's text is always a verbatim
substring — never reconstructed, never paraphrased.

Only blocks eligible for verbatim quotation (``app.ingestion.models.QUOTABLE``) are chunked. A
``recognized_only`` OCR block (D57: not itself evidence) is skipped entirely and never appears in
any chunk sent anywhere, including to a model.
"""

import hashlib
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ingestion.models import QUOTABLE, ParsedDocument, TextBlock

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class ChunkConfig(BaseModel):
    """Chunk-size settings. ``overlap_chars`` must be smaller than ``target_chars``."""

    model_config = _FROZEN

    target_chars: int = Field(gt=0)
    overlap_chars: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_overlap(self) -> Self:
        if self.overlap_chars >= self.target_chars:
            raise ValueError("overlap_chars must be smaller than target_chars")
        return self


class Chunk(BaseModel):
    """One chunk: an exact substring of its document's canonical text, with its offsets."""

    model_config = _FROZEN

    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int

    @model_validator(mode="after")
    def _check_span(self) -> Self:
        if self.end - self.start != len(self.text):
            raise ValueError("end - start must equal the length of text")
        return self


def _make_chunk(document: ParsedDocument, blocks: list[TextBlock]) -> Chunk:
    start, end = blocks[0].char_start, blocks[-1].char_end
    return Chunk(text=document.canonical_text[start:end], start=start, end=end)


def _overlap_seed(blocks: list[TextBlock], overlap_chars: int) -> list[TextBlock]:
    """The closed chunk's trailing blocks whose combined span fits within ``overlap_chars``."""
    closed_end = blocks[-1].char_end
    seed: list[TextBlock] = []
    for prior in reversed(blocks):
        if closed_end - prior.char_start <= overlap_chars:
            seed.insert(0, prior)
        else:
            break
    return seed


def chunk_blocks(document: ParsedDocument, config: ChunkConfig) -> tuple[Chunk, ...]:
    """Chunk ``document``'s quotable blocks in order; never split a block, never invent text.

    A non-quotable block (``recognized_only`` OCR) always closes the current chunk first and is
    itself skipped: a chunk's offset span can only ever slice text that is wholly its own
    included blocks, so a skipped block's text can never be bridged across and included by
    accident. No overlap is carried across that boundary either (a hard reset, not a size-based
    continuation).
    """
    chunks: list[Chunk] = []
    current: list[TextBlock] = []
    for block in document.blocks:
        if block.citation_eligibility not in QUOTABLE:
            if current:
                chunks.append(_make_chunk(document, current))
                current = []
            continue
        if current:
            projected = block.char_end - current[0].char_start
        else:
            projected = block.char_end - block.char_start
        if current and projected > config.target_chars:
            chunks.append(_make_chunk(document, current))
            current = _overlap_seed(current, config.overlap_chars)
        current.append(block)
    if current:
        chunks.append(_make_chunk(document, current))
    return tuple(chunks)


def config_fingerprint(
    config: ChunkConfig,
    *,
    embedding_model: str,
    embedding_dim: int,
    chat_model: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    output_token_param: str,
    fallback_max_output_tokens: int | None = None,
) -> str:
    """A deterministic identity for a chunking-and-model configuration.

    Changing any element (chunk size, overlap, embedding model or dimension, chat model, the
    output-token allowance, reasoning effort, which Chat Completions parameter carries that
    allowance, or the adaptive fallback ceiling) changes this fingerprint, so a stale index
    built under a different configuration is never silently reused (CLAUDE.md §7: no silent
    fallback or substitution). ``max_output_tokens``/``reasoning_effort``/``output_token_param``
    were added after a real run showed a change invisible to the identity (a higher token
    allowance or a lower reasoning effort) would otherwise be silently skipped as "no config
    change" by ``decide_action`` (Task 19 correction, 2026-12-10). ``fallback_max_output_tokens``
    (the adaptive extraction policy's one escalated retry ceiling, Task 19 correction,
    2026-12-11) follows the same reasoning: it changes what a real run can produce, so it must
    be part of the same identity. ``None`` (no adaptive fallback configured) is distinct from
    any real ceiling value.
    """
    payload = "\x1f".join(
        (
            str(config.target_chars),
            str(config.overlap_chars),
            embedding_model,
            str(embedding_dim),
            chat_model,
            str(max_output_tokens),
            reasoning_effort or "",
            output_token_param,
            str(fallback_max_output_tokens) if fallback_max_output_tokens is not None else "",
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
