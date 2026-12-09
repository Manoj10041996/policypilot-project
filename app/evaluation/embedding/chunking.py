"""Temporary, deterministic chunker used only to compare embedding models like for like.

This is not the production chunker (Task 11). Chunks are exact slices of the canonical text, so
character offsets are always valid. A chunk ends at the last paragraph break in the second half of
the window, else the last line break, else the last space, else at the window size; the next chunk
starts ``overlap_chars`` before the previous end.
"""

import hashlib
from dataclasses import dataclass
from typing import Final

CHUNKER_VERSION: Final = "chunker/v1"
DEFAULT_TARGET_CHARS: Final = 1200
DEFAULT_OVERLAP_CHARS: Final = 150
_SEPARATORS: Final = ("\n\n", "\n", " ")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    version: int
    index: int
    start: int
    end: int
    text: str
    text_sha256: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}@v{self.version}#{self.index:05d}"


def chunk_text(
    doc_id: str,
    version: int,
    text: str,
    *,
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> tuple[Chunk, ...]:
    if target_chars < 1 or overlap_chars < 0 or overlap_chars * 2 >= target_chars:
        raise ValueError(
            "chunk size must be positive and the overlap non-negative and below half of it"
        )
    chunks: list[Chunk] = []
    position = 0
    while position < len(text):
        end = _end(text, position, target_chars)
        piece = text[position:end]
        if piece.strip():
            chunks.append(
                Chunk(
                    doc_id,
                    version,
                    len(chunks),
                    position,
                    end,
                    piece,
                    hashlib.sha256(piece.encode()).hexdigest(),
                )
            )
        if end >= len(text):
            break
        position = end - overlap_chars
    return tuple(chunks)


def _end(text: str, position: int, target: int) -> int:
    hard_end = min(position + target, len(text))
    if hard_end >= len(text):
        return len(text)
    low = position + target // 2
    for separator in _SEPARATORS:
        found = text.rfind(separator, low, hard_end)
        if found != -1:
            return found + len(separator)
    return hard_end


def chunk_set_sha256(chunks: tuple[Chunk, ...]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.doc_id}\0{chunk.version}\0{chunk.start}\0{chunk.end}\0".encode())
        digest.update(chunk.text_sha256.encode())
        digest.update(b"\n")
    return digest.hexdigest()
