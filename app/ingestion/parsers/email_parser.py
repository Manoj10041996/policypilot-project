"""Email (``.eml``) parser using only the standard-library ``email`` package.

``canonical_text`` is the decoded ``text/plain`` body exactly as sent: the transfer encoding (for
example quoted-printable) and the declared charset are decoded strictly, and nothing else changes,
not even line endings. Envelope headers are kept in order as decoded text; dates are never parsed.

The supplied emails are threads: one body holds several messages, newest first, separated by a line
``---`` that is followed (after optional blank lines) by a ``From:`` line. Each message keeps its
own in-body header lines (``From``, ``To``, ``Cc``, ``Date``, ``Subject``...) as written, and its
body is split into paragraphs at blank lines. Envelope and in-body values are never reconciled.
"""

import email.policy
import platform
import re
from collections.abc import Sequence
from dataclasses import dataclass
from email.message import EmailMessage as StdlibEmailMessage
from email.parser import BytesParser
from typing import Final

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import (
    BlockKind,
    EmailMessage,
    HeaderField,
    ParsedDocument,
    SourceLocator,
    TextBlock,
)
from app.ingestion.parsers.base import DocumentParseError, sha256_hex

PARSER_NAME: Final = "eml"
PARSER_VERSION: Final = f"1+python-{platform.python_version()}"
SEPARATOR: Final = "---"
FIRST_HEADER: Final = "From:"
LINE: Final = re.compile(r"[^\n]*\n|[^\n]+\Z")  # splits on "\n" only, keeping the terminator
HEADER_LINE: Final = re.compile(r"([A-Za-z][A-Za-z0-9-]*):(.*)")


@dataclass(frozen=True, slots=True)
class _Line:
    start: int  # offset of the first character
    content: str  # without "\n" and a preceding "\r"

    @property
    def is_blank(self) -> bool:
        return not self.content.strip()

    @property
    def end(self) -> int:
        """Offset just after the line's last non-whitespace character."""
        return self.start + len(self.content.rstrip())


def _lines(text: str) -> list[_Line]:
    return [
        _Line(match.start(), match.group().removesuffix("\n").removesuffix("\r"))
        for match in LINE.finditer(text)
    ]


def _decoded_body(message: StdlibEmailMessage) -> str:
    part = message.get_body(preferencelist=("plain",))
    if not isinstance(part, StdlibEmailMessage):
        raise DocumentParseError(SourceFormat.EML, "no text/plain body part")
    payload = part.get_payload(decode=True)
    if not isinstance(payload, bytes):
        raise DocumentParseError(SourceFormat.EML, "text/plain body could not be decoded")
    charset = part.get_content_charset() or "us-ascii"
    try:
        return payload.decode(charset)
    except LookupError:
        raise DocumentParseError(SourceFormat.EML, f"unknown charset {charset!r}") from None
    except UnicodeDecodeError as error:
        raise DocumentParseError(
            SourceFormat.EML,
            f"body could not be decoded as {charset} (first bad byte at offset {error.start})",
        ) from None


def _segments(lines: Sequence[_Line]) -> list[list[_Line]]:
    """Split lines into messages at each separator line that is followed by a From: line."""
    segments: list[list[_Line]] = [[]]
    for position, line in enumerate(lines):
        if line.content.rstrip() == SEPARATOR and _from_follows(lines, position + 1):
            segments.append([])
        else:
            segments[-1].append(line)
    return segments


def _from_follows(lines: Sequence[_Line], position: int) -> bool:
    while position < len(lines) and lines[position].is_blank:
        position += 1
    return position < len(lines) and lines[position].content.startswith(FIRST_HEADER)


def _header_lines(lines: Sequence[_Line]) -> tuple[list[_Line], list[HeaderField]]:
    """The header lines that open a message, and their fields (folded lines joined)."""
    if not lines or not lines[0].content.startswith(FIRST_HEADER):
        return [], []
    used: list[_Line] = []
    fields: list[tuple[str, str]] = []
    for line in lines:
        if line.is_blank:
            break
        match = HEADER_LINE.fullmatch(line.content)
        if match is not None:
            fields.append((match.group(1), match.group(2).strip()))
        elif line.content[:1] in (" ", "\t") and fields:
            name, value = fields[-1]
            fields[-1] = (name, f"{value} {line.content.strip()}".strip())
        else:
            break
        used.append(line)
    return used, [HeaderField(name=name, value=value) for name, value in fields]


def _paragraphs(lines: Sequence[_Line]) -> list[list[_Line]]:
    runs: list[list[_Line]] = []
    current: list[_Line] = []
    for line in lines:
        if line.is_blank:
            if current:
                runs.append(current)
            current = []
        else:
            current.append(line)
    if current:
        runs.append(current)
    return runs


def _split_thread(text: str) -> tuple[list[EmailMessage], list[TextBlock]]:
    messages: list[EmailMessage] = []
    blocks: list[TextBlock] = []

    def add_block(kind: BlockKind, start: int, end: int, message_index: int) -> None:
        blocks.append(
            TextBlock(
                kind=kind,
                text=text[start:end],
                char_start=start,
                char_end=end,
                locator=SourceLocator(block_index=len(blocks), message_index=message_index),
            )
        )

    for segment in _segments(_lines(text)):
        content = [line for line in segment if not line.is_blank]
        if not content:
            continue
        first = segment.index(content[0])
        segment = segment[first:]
        index = len(messages)
        header_lines, headers = _header_lines(segment)
        if header_lines:
            add_block(BlockKind.EMAIL_HEADERS, header_lines[0].start, header_lines[-1].end, index)
        paragraphs = _paragraphs(segment[len(header_lines) :])
        for run in paragraphs:
            add_block(BlockKind.PARAGRAPH, run[0].start, run[-1].end, index)
        messages.append(
            EmailMessage(
                index=index,
                headers=tuple(headers),
                char_start=content[0].start,
                char_end=content[-1].end,
                header_start=header_lines[0].start if header_lines else None,
                header_end=header_lines[-1].end if header_lines else None,
                body_start=paragraphs[0][0].start if paragraphs else None,
                body_end=paragraphs[-1][-1].end if paragraphs else None,
            )
        )
    return messages, blocks


def parse_email(data: bytes) -> ParsedDocument:
    """Parse one email file. Raises ``DocumentParseError`` with a reason when it cannot."""
    message = BytesParser(policy=email.policy.default).parsebytes(data)
    if not isinstance(message, StdlibEmailMessage):
        raise DocumentParseError(SourceFormat.EML, "unexpected message type")
    envelope = tuple(
        HeaderField(name=name, value=str(value).strip()) for name, value in message.items()
    )
    text = _decoded_body(message)
    messages, blocks = _split_thread(text)
    if not blocks:
        raise DocumentParseError(SourceFormat.EML, "no text content in the text/plain body")

    warnings = [f"email parse defect: {type(defect).__name__}" for defect in message.defects]
    for attachment in message.iter_attachments():
        name = attachment.get_filename() or attachment.get_content_type()
        warnings.append(f"attachment not parsed: {name}")
    subject = message["Subject"]
    return ParsedDocument(
        source_format=SourceFormat.EML,
        input_sha256=sha256_hex(data),
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=str(subject).strip() or None if subject is not None else None,
        canonical_text=text,
        blocks=tuple(blocks),
        headers=envelope,
        messages=tuple(messages),
        warnings=tuple(warnings),
    )
