"""PDF parser: tagged structure, exact text, page ranges, page furniture and explicit failures.

PDFs are written byte by byte by ``tests.unit.pdf_builder``, so every expected value is here.
"""

import pytest

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.pdf_parser import PARSER_NAME, PARSER_VERSION, parse_pdf
from tests.unit.pdf_builder import Elem, Ref, Run, build_pdf

HEADER = "Harborline Bank, N.A. — Internal Use Only · POL-001 · Version 3"
FOOTER = "POL-001 v3 · Uncontrolled when printed"


def kinds(doc: ParsedDocument) -> list[tuple[str, str]]:
    return [(block.kind.value, block.text) for block in doc.blocks]


def only(doc: ParsedDocument, kind: BlockKind) -> list[TextBlock]:
    return [block for block in doc.blocks if block.kind is kind]


def furniture() -> list[Run]:
    return [Run(HEADER, y=760, artifact=True), Run(FOOTER, y=30, artifact=True)]


def policy_pdf() -> bytes:
    """Two pages: title, a heading, a paragraph that crosses the page break, a sub-heading."""
    pages = [
        [
            *furniture(),
            Run("POL-001 — Consumer Error Resolution Policy", y=700, mcid=0, tag="H1", bold=True),
            Run("1 Purpose", y=670, mcid=1, tag="H2", bold=True),
            Run("This policy applies to post-", y=640, mcid=2, tag="Standard"),
        ],
        [
            *furniture(),
            Run("implementation reviews of claims. ", y=700, mcid=0, tag="Standard"),
            Run("It is binding.", y=685, mcid=1, tag="Standard"),
            Run("1.1 Owners", y=650, mcid=2, tag="H3", bold=True),
            Run("Disputes Operations owns it.", y=620, mcid=3, tag="Standard"),
        ],
    ]
    structure = [
        Elem(
            "Document",
            [
                Elem("H1", [Ref(0, 0)]),
                Elem("H2", [Ref(0, 1)]),
                Elem("Standard", [Ref(0, 2), Ref(1, 0), Ref(1, 1)]),
                Elem("H3", [Ref(1, 2)]),
                Elem("Standard", [Ref(1, 3)]),
            ],
        )
    ]
    info = {
        "Title": "Consumer Error Resolution Policy",
        "Author": "Dana Whitfield",
        "CreationDate": "D:20261123033551-07'00'",
    }
    return build_pdf(pages, structure, info=info, role_map={"Standard": "P"})


# --- Text, headings, sections and pages -----------------------------------------------------------


def test_tagged_headings_and_paragraphs_in_reading_order() -> None:
    doc = parse_pdf(policy_pdf())
    assert (doc.source_format, doc.parser, doc.parser_version) == (
        SourceFormat.PDF,
        PARSER_NAME,
        PARSER_VERSION,
    )
    assert kinds(doc) == [
        ("heading", "POL-001 — Consumer Error Resolution Policy"),
        ("heading", "1 Purpose"),
        (
            "paragraph",
            "This policy applies to post-implementation reviews of claims. It is binding.",
        ),
        ("heading", "1.1 Owners"),
        ("paragraph", "Disputes Operations owns it."),
    ]
    assert [b.heading_level for b in only(doc, BlockKind.HEADING)] == [1, 2, 3]
    assert doc.blocks[4].locator.section_path == (
        "POL-001 — Consumer Error Resolution Policy",
        "1 Purpose",
        "1.1 Owners",
    )


def test_text_is_joined_exactly_as_encoded_without_invented_spaces() -> None:
    # "post-" ends page 1 and "implementation" starts page 2: no space is added between them,
    # because the PDF has none there (it does have one after "claims.").
    paragraph = parse_pdf(policy_pdf()).blocks[2]
    assert "post-implementation reviews of claims. It is binding." in paragraph.text


def test_blocks_record_their_page_and_page_range() -> None:
    doc = parse_pdf(policy_pdf())
    assert [(b.locator.page, b.locator.page_end) for b in doc.blocks] == [
        (1, None),
        (1, None),
        (1, 2),  # the paragraph crosses the page break
        (2, None),
        (2, None),
    ]


def test_offsets_point_at_the_exact_text() -> None:
    doc = parse_pdf(policy_pdf())
    assert doc.canonical_text == "\n".join(block.text for block in doc.blocks)
    for block in doc.blocks:
        assert doc.canonical_text[block.char_start : block.char_end] == block.text


# --- Page furniture and document information ------------------------------------------------------


def test_running_header_and_footer_are_kept_out_of_the_body_with_their_pages() -> None:
    doc = parse_pdf(policy_pdf())
    assert HEADER not in doc.canonical_text and FOOTER not in doc.canonical_text
    furniture_fields = [
        (f.name, f.value, f.pages) for f in doc.headers if f.name.startswith("page")
    ]
    assert furniture_fields == [
        ("page_header", HEADER, (1, 2)),
        ("page_footer", FOOTER, (1, 2)),
    ]


def test_document_information_is_kept_as_written_and_gives_the_title() -> None:
    doc = parse_pdf(policy_pdf())
    info = {f.name: f.value for f in doc.headers if f.name.startswith("pdf:")}
    assert info == {
        "pdf:Title": "Consumer Error Resolution Policy",
        "pdf:Author": "Dana Whitfield",
        "pdf:CreationDate": "D:20261123033551-07'00'",  # never parsed as a date
    }
    assert doc.title == "Consumer Error Resolution Policy"
    assert doc.warnings == ()


def test_no_title_without_document_information() -> None:
    data = build_pdf([[Run("Text.", mcid=0)]], [Elem("P", [Ref(0, 0)])])
    assert parse_pdf(data).title is None


def test_distinct_footers_are_listed_separately_in_page_order() -> None:
    pages = [
        [Run("Page 1 of 2", y=30, artifact=True), Run("One.", mcid=0)],
        [Run("Page 2 of 2", y=30, artifact=True), Run("Two.", mcid=0)],
    ]
    doc = parse_pdf(build_pdf(pages, [Elem("P", [Ref(0, 0)]), Elem("P", [Ref(1, 0)])]))
    assert [(f.name, f.value, f.pages) for f in doc.headers] == [
        ("page_footer", "Page 1 of 2", (1,)),
        ("page_footer", "Page 2 of 2", (2,)),
    ]


# --- Lists ----------------------------------------------------------------------------------------


def item(label_page_mcid: tuple[int, int], body_page_mcid: tuple[int, int], *extra: Elem) -> Elem:
    return Elem(
        "LI",
        [
            Elem("Lbl", [Ref(*label_page_mcid)]),
            Elem("LBody", [Elem("Numbering 1", [Ref(*body_page_mcid)]), *extra]),
        ],
    )


def test_numbered_and_bulleted_list_items_keep_ordinals_but_not_labels() -> None:
    page = [
        Run("1.", x=72, y=700, mcid=0, tag="Lbl"),
        Run("Acknowledge the claim.", x=90, y=700, mcid=1, tag="Numbering 1"),
        Run("2.", x=72, y=685, mcid=2, tag="Lbl"),
        Run("Investigate.", x=90, y=685, mcid=3, tag="Numbering 1"),
        Run("•", x=72, y=660, mcid=4, tag="Lbl"),  # (the corpus uses U+F0B7, see integration)
        Run("ATM claims", x=90, y=660, mcid=5, tag="List 1"),
    ]
    structure = [
        Elem("L", [item((0, 0), (0, 1)), item((0, 2), (0, 3))]),
        Elem(
            "L",
            [Elem("LI", [Elem("Lbl", [Ref(0, 4)]), Elem("LBody", [Elem("List 1", [Ref(0, 5)])])])],
        ),
    ]
    doc = parse_pdf(build_pdf([page], structure, role_map={"Numbering 1": "P", "List 1": "P"}))
    items = only(doc, BlockKind.LIST_ITEM)
    assert [(b.text, b.list_depth, b.list_ordinal) for b in items] == [
        ("Acknowledge the claim.", 1, 1),
        ("Investigate.", 1, 2),
        ("ATM claims", 1, None),
    ]
    assert "•" not in doc.canonical_text and "1." not in doc.canonical_text


def test_a_list_that_continues_numbering_keeps_the_printed_numbers() -> None:
    page = [
        Run("3.", y=700, mcid=0, tag="Lbl"),
        Run("Third step.", x=90, y=700, mcid=1, tag="P"),
    ]
    doc = parse_pdf(build_pdf([page], [Elem("L", [item((0, 0), (0, 1))])]))
    assert [b.list_ordinal for b in only(doc, BlockKind.LIST_ITEM)] == [3]


def test_nested_list_items_are_one_level_deeper() -> None:
    page = [
        Run("1.", y=700, mcid=0, tag="Lbl"),
        Run("Parent", x=90, y=700, mcid=1, tag="P"),
        Run("a.", x=90, y=685, mcid=2, tag="Lbl"),
        Run("Child", x=110, y=685, mcid=3, tag="P"),
    ]
    nested = Elem("L", [item((0, 2), (0, 3))])
    doc = parse_pdf(build_pdf([page], [Elem("L", [item((0, 0), (0, 1), nested)])]))
    assert [(b.text, b.list_depth, b.list_ordinal) for b in doc.blocks] == [
        ("Parent", 1, 1),
        ("Child", 2, None),  # a letter label is not a number
    ]


# --- Tables ---------------------------------------------------------------------------------------


def table_pdf(bold_header: bool = True) -> bytes:
    pages = [
        [
            Run("Amount", y=700, mcid=0, bold=bold_header),
            Run("Approver", x=300, y=700, mcid=1, bold=bold_header),
            Run("$500", y=685, mcid=2),
            Run("Team lead", x=300, y=685, mcid=3),
            Run("$5,000", y=670, mcid=4),
            Run("Senior", x=300, y=670, mcid=5),
        ],
        [Run("manager", x=300, y=750, mcid=0)],  # the last cell continues on page 2
    ]

    def cell(*refs: Ref) -> Elem:
        return Elem("TD", [Elem("P", list(refs))])

    rows = [
        Elem("TR", [cell(Ref(0, 0)), cell(Ref(0, 1))]),
        Elem("TR", [cell(Ref(0, 2)), cell(Ref(0, 3))]),
        Elem("TR", [cell(Ref(0, 4)), Elem("TD", [Elem("P", [Ref(0, 5)]), Elem("P", [Ref(1, 0)])])]),
    ]
    return build_pdf(pages, [Elem("Table", rows)])


def test_table_rows_keep_cells_headers_and_pages() -> None:
    rows = only(parse_pdf(table_pdf()), BlockKind.TABLE_ROW)
    assert [(r.text, r.is_header_row) for r in rows] == [
        ("Amount | Approver", True),
        ("$500 | Team lead", False),
        ("$5,000 | Senior\nmanager", False),  # two paragraphs in one cell
    ]
    assert [(c.header, c.text) for c in rows[1].cells] == [
        ("Amount", "$500"),
        ("Approver", "Team lead"),
    ]
    assert [(r.locator.table_index, r.locator.row_index) for r in rows] == [(0, 0), (0, 1), (0, 2)]
    assert [(r.locator.page, r.locator.page_end) for r in rows] == [(1, None), (1, None), (1, 2)]


def test_a_first_row_that_is_not_bold_is_not_a_header() -> None:
    rows = only(parse_pdf(table_pdf(bold_header=False)), BlockKind.TABLE_ROW)
    assert not any(r.is_header_row for r in rows)
    assert all(c.header is None for r in rows for c in r.cells)


def test_th_cells_make_a_header_row() -> None:
    page = [Run("Field", mcid=0), Run("Value", y=685, mcid=1)]
    table = Elem(
        "Table",
        [Elem("TR", [Elem("TH", [Ref(0, 0)])]), Elem("TR", [Elem("TD", [Ref(0, 1)])])],
    )
    rows = only(parse_pdf(build_pdf([page], [table])), BlockKind.TABLE_ROW)
    assert [r.is_header_row for r in rows] == [True, False]
    assert rows[1].cells[0].header == "Field"


# --- Partial extraction and failures --------------------------------------------------------------


def test_text_outside_the_structure_tree_is_reported_not_dropped_silently() -> None:
    page = [Run("Tagged.", mcid=0), Run("Loose text", y=650)]
    doc = parse_pdf(build_pdf([page], [Elem("P", [Ref(0, 0)])]))
    assert kinds(doc) == [("paragraph", "Tagged.")]
    assert doc.warnings == (
        "page 1: 10 characters are outside the structure tree and were not extracted",
    )


def test_untagged_text_pdf_falls_back_to_paragraphs_per_page_with_a_warning() -> None:
    pages = [
        [Run("First line", y=700), Run("second line", y=688), Run("New paragraph", y=640)],
        [Run("Page two", y=700)],
    ]
    doc = parse_pdf(build_pdf(pages))
    assert kinds(doc) == [
        ("paragraph", "First line\nsecond line"),
        ("paragraph", "New paragraph"),
        ("paragraph", "Page two"),
    ]
    assert [b.locator.page for b in doc.blocks] == [1, 1, 2]
    assert doc.warnings == (
        "no structure tags: headings, lists and tables are not detected; "
        "paragraphs are split by line spacing",
    )


def test_image_only_pdf_requires_ocr() -> None:
    data = build_pdf([[], []], image_pages=frozenset({0, 1}))
    with pytest.raises(DocumentParseError) as error:
        parse_pdf(data)
    assert error.value.source_format is SourceFormat.PDF
    assert error.value.reason == "no text layer on any of 2 pages (images only); OCR required"


def test_pdf_without_text_or_images_is_reported_as_empty() -> None:
    with pytest.raises(DocumentParseError, match="no text or images on any of 1 pages"):
        parse_pdf(build_pdf([[]]))


def test_image_only_pages_in_a_text_pdf_are_reported() -> None:
    pages = [[Run("Text.", mcid=0)], [], [Run("More.", mcid=0)]]
    data = build_pdf(
        pages, [Elem("P", [Ref(0, 0)]), Elem("P", [Ref(2, 0)])], image_pages=frozenset({1})
    )
    doc = parse_pdf(data)
    assert kinds(doc) == [("paragraph", "Text."), ("paragraph", "More.")]
    assert doc.warnings == ("page 2 has no text layer (images only); OCR required for it",)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"not a pdf", "missing %PDF- header in the first 1024 bytes"),
        (b"%PDF-1.7\n", "missing %%EOF marker in the last 1024 bytes"),
    ],
)
def test_structurally_invalid_input_is_rejected(data: bytes, reason: str) -> None:
    with pytest.raises(DocumentParseError) as error:
        parse_pdf(data)
    assert error.value.reason == reason


def test_unreadable_pdf_names_the_error_type_only() -> None:
    with pytest.raises(DocumentParseError, match=r"could not be opened \(\w+\)"):
        parse_pdf(b"%PDF-1.7\n1 0 obj << /Type /Catalog >> garbage\n%%EOF\n")


def test_encrypted_pdf_is_reported() -> None:
    data = build_pdf([[Run("Secret.", mcid=0)]], [Elem("P", [Ref(0, 0)])], encrypt=True)
    with pytest.raises(DocumentParseError, match=r"could not be opened \(PDFPasswordIncorrect\)"):
        parse_pdf(data)
