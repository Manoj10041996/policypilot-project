"""Email parser: exact decoded body, message boundaries, raw headers and explicit failures.

All emails are synthetic; names and addresses use the reserved ``example.test`` domain.
"""

import hashlib
from email.message import EmailMessage as StdlibEmail

import pytest

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.email_parser import PARSER_NAME, PARSER_VERSION, parse_email

ENVELOPE_DATE = "Mon, 07 Jan 2030 22:18:00 -0000"

THREAD = (
    "From: Alex Analyst  \n"
    "To: Sam Lead; Pat Ops  \n"
    "Cc: Kim Audit  \n"
    "Date: Mon, Jan 7, 2030 4:18 PM  \n"
    "Subject: RE: Oral notice question\n"
    "\n"
    "Sam,\n"
    "\n"
    "First paragraph line one\n"
    "line two, we’re reviewing it.\n"
    "\n"
    "Alex\n"
    "\n"
    "---\n"
    "\n"
    "From: Sam Lead  \n"
    "To: Alex Analyst  \n"
    "Date: Mon, Jan 7, 2030 3:52 PM  \n"
    "Subject: RE: Oral notice question\n"
    "\n"
    "Alex,\n"
    "\n"
    "Short answer: yes.\n"
    "\n"
    "---\n"
    "\n"
    "\n"
    "From: Pat Ops\n"
    "Date: Mon, Jan 7, 2030 9:00 AM\n"
    "Subject: Oral notice question\n"
    "\n"
    "Original question?\n"
)


def make_email(body: str, *, subject: str = "RE: Oral notice question") -> bytes:
    message = StdlibEmail()
    message["From"] = "Alex Analyst <alex@example.test>"
    message["To"] = "Sam Lead <sam@example.test>"
    message["Subject"] = subject
    message["Date"] = ENVELOPE_DATE
    message.set_content(body, cte="quoted-printable")
    return bytes(message)


def raw_email(body: bytes, *, headers: bytes = b"", newline: bytes = b"\n") -> bytes:
    lines = [b"From: a@example.test", b"Date: " + ENVELOPE_DATE.encode(), b"Subject: s"]
    lines.extend(line for line in headers.split(b"\n") if line)
    return newline.join(lines) + newline + newline + body


def message_texts(doc: ParsedDocument, index: int) -> list[str]:
    return [b.text for b in doc.blocks if b.locator.message_index == index]


def test_thread_is_split_into_messages_in_file_order() -> None:
    doc = parse_email(make_email(THREAD))
    assert len(doc.messages) == 3
    assert [m.index for m in doc.messages] == [0, 1, 2]
    assert [m.headers[0].value for m in doc.messages] == ["Alex Analyst", "Sam Lead", "Pat Ops"]
    assert message_texts(doc, 1) == [
        "From: Sam Lead  \nTo: Alex Analyst  \nDate: Mon, Jan 7, 2030 3:52 PM  \n"
        "Subject: RE: Oral notice question",
        "Alex,",
        "Short answer: yes.",
    ]
    assert message_texts(doc, 2)[-1] == "Original question?"


def test_in_body_headers_are_kept_raw_and_in_order() -> None:
    doc = parse_email(make_email(THREAD))
    assert [(h.name, h.value) for h in doc.messages[0].headers] == [
        ("From", "Alex Analyst"),
        ("To", "Sam Lead; Pat Ops"),
        ("Cc", "Kim Audit"),
        ("Date", "Mon, Jan 7, 2030 4:18 PM"),
        ("Subject", "RE: Oral notice question"),
    ]


def test_envelope_and_in_body_dates_are_both_kept_without_reconciliation() -> None:
    doc = parse_email(make_email(THREAD))
    envelope = {h.name: h.value for h in doc.headers}
    assert envelope["Date"] == ENVELOPE_DATE
    assert envelope["From"] == "Alex Analyst <alex@example.test>"
    assert dict((h.name, h.value) for h in doc.messages[0].headers)["Date"] == (
        "Mon, Jan 7, 2030 4:18 PM"
    )
    assert doc.title == "RE: Oral notice question"


def test_blocks_have_kinds_spans_and_message_locators() -> None:
    doc = parse_email(make_email(THREAD))
    first = [b for b in doc.blocks if b.locator.message_index == 0]
    assert [b.kind for b in first] == [
        BlockKind.EMAIL_HEADERS,
        BlockKind.PARAGRAPH,
        BlockKind.PARAGRAPH,
        BlockKind.PARAGRAPH,
    ]
    assert first[2].text == "First paragraph line one\nline two, we’re reviewing it."
    for m in doc.messages:
        assert m.header_start is not None and m.header_end is not None
        assert doc.canonical_text[m.header_start : m.header_end].startswith("From: ")
        assert m.char_start <= m.header_start < m.header_end <= m.char_end
    for b in doc.blocks:
        assert doc.canonical_text[b.char_start : b.char_end] == b.text
        assert "---" not in b.text
    assert [b.locator.block_index for b in doc.blocks] == list(range(len(doc.blocks)))


def test_canonical_text_is_the_exact_decoded_body() -> None:
    long_line = "This line is longer than seventy-six characters so quoted-printable must wrap it."
    data = make_email(f"Para one “quoted”.\n\n{long_line}\n")
    assert b"=E2=80=9C" in data and b"=\n" in data  # really quoted-printable with soft breaks
    doc = parse_email(data)
    assert doc.canonical_text == f"Para one “quoted”.\n\n{long_line}\n"
    assert [b.text for b in doc.blocks] == ["Para one “quoted”.", long_line]


def test_body_without_in_body_headers_is_one_message() -> None:
    doc = parse_email(make_email("Hello team,\n\nPlease review.\n"))
    (only,) = doc.messages
    assert only.headers == ()
    assert only.header_start is None and only.header_end is None
    assert message_texts(doc, 0) == ["Hello team,", "Please review."]


def test_dash_line_not_followed_by_from_does_not_split() -> None:
    doc = parse_email(make_email("Intro\n---\nNot a header\n\n---\n\nStill same message\n"))
    assert len(doc.messages) == 1
    assert message_texts(doc, 0) == ["Intro\n---\nNot a header", "---", "Still same message"]


def test_folded_in_body_header_is_joined() -> None:
    body = "From: A\nTo: B,\n  C\nSubject: s\n\nBody.\n"
    doc = parse_email(make_email(body))
    assert [(h.name, h.value) for h in doc.messages[0].headers] == [
        ("From", "A"),
        ("To", "B, C"),
        ("Subject", "s"),
    ]


def test_crlf_bodies_keep_their_line_endings() -> None:
    body = b"From: A\r\nDate: x\r\n\r\nHello.\r\n\r\n---\r\n\r\nFrom: B\r\n\r\nHi.\r\n"
    data = raw_email(body, headers=b"Content-Type: text/plain; charset=us-ascii", newline=b"\r\n")
    doc = parse_email(data)
    assert "\r\n" in doc.canonical_text
    assert len(doc.messages) == 2
    assert message_texts(doc, 1) == ["From: B", "Hi."]
    assert not any(b.text.endswith("\r") for b in doc.blocks)


def test_multipart_alternative_uses_the_plain_text_part() -> None:
    message = StdlibEmail()
    message["From"] = "a@example.test"
    message["Subject"] = "s"
    message["Date"] = ENVELOPE_DATE
    message.set_content("Plain body.\n")
    message.add_alternative("<p>HTML body</p>", subtype="html")
    doc = parse_email(bytes(message))
    assert [b.text for b in doc.blocks] == ["Plain body."]
    assert "<p>" not in doc.canonical_text


def test_attachments_are_reported_not_parsed() -> None:
    message = StdlibEmail()
    message["From"] = "a@example.test"
    message["Subject"] = "s"
    message["Date"] = ENVELOPE_DATE
    message.set_content("See attached.\n")
    message.add_attachment(
        b"%PDF-1.7", maintype="application", subtype="pdf", filename="evidence.pdf"
    )
    doc = parse_email(bytes(message))
    assert [b.text for b in doc.blocks] == ["See attached."]
    assert any("evidence.pdf" in warning for warning in doc.warnings)


def test_provenance_fields() -> None:
    data = make_email("Hello.\n")
    doc = parse_email(data)
    assert doc.source_format is SourceFormat.EML
    assert doc.input_sha256 == hashlib.sha256(data).hexdigest()
    assert (doc.parser, doc.parser_version) == (PARSER_NAME, PARSER_VERSION)
    assert PARSER_VERSION.startswith("1+python-")


def test_parsing_is_deterministic() -> None:
    data = make_email(THREAD)
    assert parse_email(data) == parse_email(data)


def html_only() -> bytes:
    message = StdlibEmail()
    message["From"] = "a@example.test"
    message.set_content("<p>Only HTML</p>", subtype="html")
    return bytes(message)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (html_only(), "text/plain"),
        (
            raw_email(
                b"caf\xe9\n",
                headers=b"Content-Type: text/plain; charset=utf-8\nContent-Transfer-Encoding: 8bit",
            ),
            "decode",
        ),
        (
            raw_email(b"hello\n", headers=b"Content-Type: text/plain; charset=x-no-such-charset"),
            "charset",
        ),
        (raw_email(b"\n  \n", headers=b"Content-Type: text/plain; charset=us-ascii"), "no text"),
    ],
)
def test_failures_are_explicit(data: bytes, reason: str) -> None:
    with pytest.raises(DocumentParseError) as error:
        parse_email(data)
    assert error.value.source_format is SourceFormat.EML
    assert reason in error.value.reason
