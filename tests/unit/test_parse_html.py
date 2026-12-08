"""HTML parser: structure, browser-style whitespace, tables, locators and explicit failures.

All pages are synthetic. Expected texts are written out by hand from the browser rules, not
produced by the parser.
"""

import hashlib

import pytest

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.html_parser import PARSER_NAME, PARSER_VERSION, parse_html


def page(body: str, *, title: str = "Synthetic page", head_extra: str = "") -> bytes:
    return (
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title>{head_extra}'
        f"</head><body>{body}</body></html>"
    ).encode()


def parse(body: str) -> ParsedDocument:
    return parse_html(page(body))


def texts(doc: ParsedDocument, kind: BlockKind | None = None) -> list[str]:
    return [b.text for b in doc.blocks if kind is None or b.kind is kind]


def block(doc: ParsedDocument, text: str) -> TextBlock:
    (match,) = [b for b in doc.blocks if b.text == text]
    return match


# --- Headings and sections -------------------------------------------------------------------


def test_headings_keep_order_and_level() -> None:
    doc = parse(
        "<h1>Title</h1><h2>Purpose</h2><p>Why.</p><h2>Procedure</h2><h3>Step one</h3><p>Do it.</p>"
    )
    assert [(b.heading_level, b.text) for b in doc.blocks if b.kind is BlockKind.HEADING] == [
        (1, "Title"),
        (2, "Purpose"),
        (2, "Procedure"),
        (3, "Step one"),
    ]


def test_section_path_follows_the_heading_hierarchy() -> None:
    doc = parse(
        "<h1>Title</h1><h2>Purpose</h2><p>Why.</p><h2>Procedure</h2><h3>Step one</h3>"
        "<p>Do it.</p><h1>Second</h1><p>Reset.</p>"
    )
    assert block(doc, "Why.").locator.section_path == ("Title", "Purpose")
    assert block(doc, "Do it.").locator.section_path == ("Title", "Procedure", "Step one")
    assert block(doc, "Procedure").locator.section_path == ("Title", "Procedure")
    assert block(doc, "Reset.").locator.section_path == ("Second",)


def test_text_before_any_heading_has_an_empty_section_path() -> None:
    doc = parse('<div class="crumbs">Wiki / Ops</div><h1>Title</h1>')
    assert block(doc, "Wiki / Ops").locator.section_path == ()
    assert block(doc, "Wiki / Ops").kind is BlockKind.PARAGRAPH


# --- Text extraction rules -------------------------------------------------------------------


def test_whitespace_collapses_like_a_browser() -> None:
    doc = parse(
        "<p>  Hello\n   <strong>bold</strong>   world </p><p>Use <b>DOP-201</b>, then stop.</p>"
    )
    assert texts(doc) == ["Hello bold world", "Use DOP-201, then stop."]


def test_line_break_elements_become_newlines() -> None:
    doc = parse(
        "<p><strong>Type:</strong> Work instruction<br />\n<strong>Version:</strong> 2<br/>\n"
        "   Indented after break</p>"
    )
    assert texts(doc) == ["Type: Work instruction\nVersion: 2\nIndented after break"]


def test_entities_punctuation_and_non_breaking_spaces_are_preserved() -> None:
    doc = parse("<p>A &amp; B &lt;C&gt; caf&eacute; &ldquo;q&rdquo; &mdash; x&nbsp;y’s</p>")
    assert texts(doc) == ["A & B <C> café “q” — x y’s"]


def test_non_content_elements_produce_no_text() -> None:
    doc = parse_html(
        page(
            "<p>Visible</p><script>var secret = 1;</script><!-- hidden comment -->"
            "<template><p>template text</p></template><noscript>no script</noscript>",
            title="Page title",
            head_extra="<style>body{color:red}</style>",
        )
    )
    assert texts(doc) == ["Visible"]
    assert doc.title == "Page title"
    for absent in ("secret", "hidden", "template", "no script", "color", "Page title"):
        assert absent not in doc.canonical_text


def test_link_text_is_kept_and_targets_are_not() -> None:
    doc = parse(
        '<p>See <a href="CPS-SOP-210">CPS-SOP-210 — Timelines</a> and <a href="#">x</a>.</p>'
    )
    assert texts(doc) == ["See CPS-SOP-210 — Timelines and x."]
    assert "href" not in doc.canonical_text


def test_preformatted_text_keeps_its_whitespace() -> None:
    doc = parse("<pre>\n  a  b\n    c\n</pre>")
    assert texts(doc) == ["  a  b\n    c"]


# --- No duplicate text from nested elements ----------------------------------------------------


def test_nested_containers_emit_each_text_once() -> None:
    doc = parse(
        '<div class="content"><blockquote><p><strong>Tip</strong></p><p>Keep it.</p></blockquote>'
        "<div>Loose text<p>Inner</p>tail</div></div><hr><div>After rule</div>"
    )
    assert texts(doc) == ["Tip", "Keep it.", "Loose text", "Inner", "tail", "After rule"]
    for text in texts(doc):
        assert doc.canonical_text.count(text) == 1


# --- Lists ---------------------------------------------------------------------------------------


def test_list_items_record_depth_and_ordinal() -> None:
    doc = parse(
        "<ol><li>Add a note:<ul><li>date,</li><li>systems</li></ul></li><li>Attach</li></ol>"
        '<ul><li>Bullet</li></ul><ol start="3"><li>Third</li></ol>'
    )
    items = [(b.text, b.list_depth, b.list_ordinal) for b in doc.blocks]
    assert items == [
        ("Add a note:", 1, 1),
        ("date,", 2, None),
        ("systems", 2, None),
        ("Attach", 1, 2),
        ("Bullet", 1, None),
        ("Third", 1, 3),
    ]
    assert {b.kind for b in doc.blocks} == {BlockKind.LIST_ITEM}
    assert "1." not in doc.canonical_text  # numbering is metadata, never inserted into text


def test_paragraphs_inside_a_list_item_stay_list_items() -> None:
    doc = parse(
        "<ol><li>\n<p><strong>Open the claim.</strong><br />\n   Sign in first.</p>\n</li>"
        "<li><p>Question?</p><p>Answer.</p></li></ol>"
    )
    assert [(b.kind, b.text, b.list_ordinal) for b in doc.blocks] == [
        (BlockKind.LIST_ITEM, "Open the claim.\nSign in first.", 1),
        (BlockKind.LIST_ITEM, "Question?", 2),
        (BlockKind.LIST_ITEM, "Answer.", 2),
    ]


# --- Tables --------------------------------------------------------------------------------------

TABLE = (
    "<h2>Limits</h2><table><thead><tr><th>Amount</th><th>Approver</th></tr></thead><tbody>"
    "<tr><td>$0&ndash;$500</td><td>Analyst</td></tr>"
    "<tr><td>Over $500</td><td>Team <strong>lead</strong></td></tr></tbody></table>"
)


def test_table_rows_keep_header_to_cell_relationships() -> None:
    doc = parse(TABLE)
    rows = [b for b in doc.blocks if b.kind is BlockKind.TABLE_ROW]
    assert [r.text for r in rows] == [
        "Amount | Approver",
        "$0–$500 | Analyst",
        "Over $500 | Team lead",
    ]
    assert [r.is_header_row for r in rows] == [True, False, False]
    assert [(c.header, c.text) for c in rows[0].cells] == [(None, "Amount"), (None, "Approver")]
    assert [(c.header, c.text) for c in rows[2].cells] == [
        ("Amount", "Over $500"),
        ("Approver", "Team lead"),
    ]
    assert [(r.locator.table_index, r.locator.row_index) for r in rows] == [(0, 0), (0, 1), (0, 2)]
    assert all(r.locator.section_path == ("Limits",) for r in rows)


def test_tables_are_numbered_in_document_order() -> None:
    doc = parse(TABLE + "<p>Between</p>" + TABLE.replace("<h2>Limits</h2>", ""))
    indexes = {b.locator.table_index for b in doc.blocks if b.kind is BlockKind.TABLE_ROW}
    assert indexes == {0, 1}


def test_first_row_of_header_cells_is_a_header_without_thead() -> None:
    doc = parse(
        "<table><tr><th>Step</th><th>Owner</th></tr><tr><td>1</td><td>Ops</td></tr></table>"
    )
    rows = [b for b in doc.blocks if b.kind is BlockKind.TABLE_ROW]
    assert rows[0].is_header_row
    assert [(c.header, c.text) for c in rows[1].cells] == [("Step", "1"), ("Owner", "Ops")]


def test_colspan_header_applies_to_every_spanned_column() -> None:
    doc = parse(
        '<table><thead><tr><th colspan="2">Limit</th><th>Notes</th></tr></thead>'
        "<tbody><tr><td>$50</td><td>$500</td><td>Reg E</td><td>extra</td></tr></tbody></table>"
    )
    data = [b for b in doc.blocks if b.kind is BlockKind.TABLE_ROW][1]
    assert [c.header for c in data.cells] == ["Limit", "Limit", "Notes", None]


def test_rowspan_is_reported_not_guessed() -> None:
    doc = parse(
        '<table><tr><th>A</th></tr><tr><td rowspan="2">x</td></tr><tr><td>y</td></tr></table>'
    )
    assert any("rowspan" in warning for warning in doc.warnings)


def test_empty_cells_are_kept_and_empty_rows_skipped() -> None:
    doc = parse(
        "<table><tr><th>A</th><th>B</th><th>C</th></tr><tr><td>a</td><td></td><td>c</td></tr>"
        "<tr><td> </td><td></td><td></td></tr><tr><td>z<br>z2</td><td>y</td><td>x</td></tr></table>"
    )
    rows = [b for b in doc.blocks if b.kind is BlockKind.TABLE_ROW]
    assert [r.text for r in rows] == ["A | B | C", "a |  | c", "z\nz2 | y | x"]
    assert [r.locator.row_index for r in rows] == [0, 1, 3]  # row 2 is empty


def test_nested_table_is_flattened_into_its_cell_with_a_warning() -> None:
    doc = parse(
        "<table><tr><th>Outer</th></tr><tr><td>before<table><tr><td>inner</td></tr></table></td></tr>"
        "</table>"
    )
    rows = [b for b in doc.blocks if b.kind is BlockKind.TABLE_ROW]
    assert [r.text for r in rows] == ["Outer", "before\ninner"]
    assert doc.canonical_text.count("inner") == 1
    assert any("nested table" in warning for warning in doc.warnings)


# --- Document-level contract -------------------------------------------------------------------


def test_offsets_slice_canonical_text_and_blocks_are_newline_separated() -> None:
    doc = parse("<h1>T</h1><p>a<br>b</p><ul><li>c</li></ul>" + TABLE)
    for b in doc.blocks:
        assert doc.canonical_text[b.char_start : b.char_end] == b.text
    assert doc.canonical_text == "\n".join(b.text for b in doc.blocks)
    assert [b.locator.block_index for b in doc.blocks] == list(range(len(doc.blocks)))


def test_provenance_fields() -> None:
    data = page("<p>x</p>")
    doc = parse_html(data)
    assert doc.source_format is SourceFormat.HTML
    assert doc.input_sha256 == hashlib.sha256(data).hexdigest()
    assert (doc.parser, doc.parser_version) == (PARSER_NAME, PARSER_VERSION)
    assert PARSER_VERSION.startswith("1+beautifulsoup4-4.15.0")
    assert doc.messages == () and doc.headers == ()


def test_parsing_is_deterministic() -> None:
    data = page(TABLE + "<ol><li>a<ul><li>b</li></ul></li></ol>")
    assert parse_html(data) == parse_html(data)


def test_utf8_byte_order_mark_is_accepted() -> None:
    assert texts(parse_html(b"\xef\xbb\xbf" + page("<p>x</p>"))) == ["x"]


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"<html><body><p>caf\xe9</p></body></html>", "UTF-8"),
        (b"<p>no body element</p>", "<body>"),
        (b"<html><body><p>  </p><script>x</script></body></html>", "no text"),
    ],
)
def test_failures_are_explicit(data: bytes, reason: str) -> None:
    with pytest.raises(DocumentParseError) as error:
        parse_html(data)
    assert error.value.source_format is SourceFormat.HTML
    assert reason in error.value.reason
