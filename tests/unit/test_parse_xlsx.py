"""XLSX parser: sheet names, cell coordinates, header relationships, values and failures.

Workbooks are built in memory with openpyxl, so every expected value is written out here.
"""

import io
import zipfile
from datetime import date, datetime

import pytest
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Font
from openpyxl.worksheet.worksheet import Worksheet

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.xlsx_parser import PARSER_NAME, PARSER_VERSION, parse_xlsx

BOLD = Font(bold=True)


def to_bytes(workbook: Workbook) -> bytes:
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def sheet(workbook: Workbook, title: str, first: bool = False) -> Worksheet:
    if first:
        worksheet = workbook.active
        assert isinstance(worksheet, Worksheet)
        worksheet.title = title
        return worksheet
    return workbook.create_sheet(title)


def header_row(worksheet: Worksheet, *values: str) -> None:
    worksheet.append(list(values))
    for cell in worksheet[worksheet.max_row]:
        cell.font = BOLD


def two_sheet_workbook() -> bytes:
    """A data sheet with a bold header row and an About sheet of key/value rows."""
    workbook = Workbook()
    data = sheet(workbook, "Staffing", first=True)
    header_row(data, "Team", "FTE", "Claims per FTE per day")
    data.append(["Claims Intake", 60, 22])
    data.append(["Credit Card Investigations", 85, 6.5])
    about = sheet(workbook, "About")
    about.append(["Document ID", "XLS-STAFF"])
    about.append(["Version", 3])
    about.append(["Effective", "2026-01-01"])
    return to_bytes(workbook)


def rows(doc: ParsedDocument) -> list[TextBlock]:
    return [block for block in doc.blocks if block.kind is BlockKind.TABLE_ROW]


def replace_in_part(data: bytes, part: str, old: bytes, new: bytes) -> bytes:
    source = zipfile.ZipFile(io.BytesIO(data))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == part:
                assert content.count(old) == 1
                content = content.replace(old, new)
            target.writestr(item, content)
    return buffer.getvalue()


# --- Sheets, coordinates and headers -----------------------------------------------------------


def test_sheets_in_workbook_order_open_with_name_headings() -> None:
    doc = parse_xlsx(two_sheet_workbook())
    headings = [block for block in doc.blocks if block.kind is BlockKind.HEADING]
    assert [(h.text, h.heading_level, h.locator.sheet) for h in headings] == [
        ("Staffing", 1, "Staffing"),
        ("About", 1, "About"),
    ]
    assert headings[0].locator.cell_range is None
    assert doc.blocks[0] == headings[0]
    assert [b.locator.sheet for b in doc.blocks] == ["Staffing"] * 4 + ["About"] * 4


def test_bold_first_row_is_header_and_data_cells_keep_their_column_header() -> None:
    doc = parse_xlsx(two_sheet_workbook())
    header, intake, credit = rows(doc)[:3]
    assert header.is_header_row
    assert header.text == "Team | FTE | Claims per FTE per day"
    assert [(c.ref, c.header) for c in header.cells] == [("A1", None), ("B1", None), ("C1", None)]
    assert not credit.is_header_row
    assert credit.text == "Credit Card Investigations | 85 | 6.5"
    assert [(c.ref, c.header, c.text) for c in credit.cells] == [
        ("A3", "Team", "Credit Card Investigations"),
        ("B3", "FTE", "85"),
        ("C3", "Claims per FTE per day", "6.5"),
    ]
    locator = credit.locator
    assert (locator.sheet, locator.cell_range, locator.table_index, locator.row_index) == (
        "Staffing",
        "A3:C3",
        0,
        2,
    )
    assert locator.section_path == ("Staffing",)
    assert intake.locator.row_index == 1


def test_about_sheet_rows_keep_key_value_pairs_without_headers() -> None:
    doc = parse_xlsx(two_sheet_workbook())
    about_rows = [row for row in rows(doc) if row.locator.sheet == "About"]
    assert [row.text for row in about_rows] == [
        "Document ID | XLS-STAFF",
        "Version | 3",
        "Effective | 2026-01-01",
    ]
    assert not any(row.is_header_row for row in about_rows)
    effective = about_rows[2]
    assert [(c.ref, c.header, c.text) for c in effective.cells] == [
        ("A3", None, "Effective"),
        ("B3", None, "2026-01-01"),
    ]
    assert (effective.locator.table_index, effective.locator.cell_range) == (1, "A3:B3")


def test_partly_bold_first_row_is_not_a_header() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "S", first=True)
    worksheet.append(["Bold", "Plain"])
    worksheet["A1"].font = BOLD
    worksheet.append(["x", "y"])
    first, second = rows(parse_xlsx(to_bytes(workbook)))
    assert not first.is_header_row
    assert [c.header for c in second.cells] == [None, None]


def test_header_is_the_first_non_empty_row_and_empty_header_cells_map_to_none() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "S", first=True)
    worksheet["A3"] = "Month"
    worksheet["C3"] = "Total"
    worksheet["A3"].font = BOLD
    worksheet["C3"].font = BOLD
    worksheet.append(["Jan", "unlabelled", 10, "extra"])
    header, data = rows(parse_xlsx(to_bytes(workbook)))
    assert header.is_header_row
    assert header.locator.row_index == 2
    assert [(c.ref, c.header) for c in data.cells] == [
        ("A4", "Month"),
        ("B4", None),
        ("C4", "Total"),
        ("D4", None),
    ]


def test_empty_rows_are_skipped_and_interior_empty_cells_kept() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "S", first=True)
    worksheet["A1"] = "first"
    worksheet["A4"] = "a"
    worksheet["C4"] = "c"
    worksheet["D4"] = "   "  # whitespace only: empty, so dropped at the end of the row
    first, fourth = rows(parse_xlsx(to_bytes(workbook)))
    assert first.locator.row_index == 0
    assert fourth.locator.row_index == 3  # Excel row 4; rows 2 and 3 are empty
    assert fourth.text == "a |  | c"
    assert [(c.ref, c.text) for c in fourth.cells] == [("A4", "a"), ("B4", ""), ("C4", "c")]
    assert fourth.locator.cell_range == "A4:C4"


def test_rows_start_at_the_first_used_column() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "S", first=True)
    worksheet["B2"] = "left"
    worksheet["D3"] = "right"
    second, third = rows(parse_xlsx(to_bytes(workbook)))
    assert [c.ref for c in second.cells] == ["B2"]
    assert [c.ref for c in third.cells] == ["B3", "C3", "D3"]
    assert third.locator.cell_range == "B3:D3"


def test_single_cell_row_range_is_one_coordinate() -> None:
    workbook = Workbook()
    sheet(workbook, "S", first=True)["A1"] = "only"
    (row,) = rows(parse_xlsx(to_bytes(workbook)))
    assert row.locator.cell_range == "A1"


# --- Values ----------------------------------------------------------------------------------


def test_values_are_rendered_without_further_normalisation() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "S", first=True)
    worksheet.append(
        [
            3,
            6.5,
            191.36,
            60.0,
            True,
            False,
            date(2021, 9, 1),
            datetime(2021, 9, 1, 8, 30),
            "2021-09-01",
            "  spaced  ",
            "line one\nline two",
            "$0 – $5,000",
        ]
    )
    (row,) = rows(parse_xlsx(to_bytes(workbook)))
    assert [c.text for c in row.cells] == [
        "3",
        "6.5",
        "191.36",
        "60",
        "TRUE",
        "FALSE",
        "2021-09-01",
        "2021-09-01T08:30:00",
        "2021-09-01",
        "  spaced  ",
        "line one\nline two",
        "$0 – $5,000",
    ]


def test_non_general_number_format_keeps_raw_value_and_warns() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "Rates", first=True)
    worksheet["A1"] = 0.65
    worksheet["A1"].number_format = "0%"
    doc = parse_xlsx(to_bytes(workbook))
    assert rows(doc)[0].text == "0.65"
    assert any("Rates!A1" in w and "0%" in w for w in doc.warnings)


def test_error_values_are_kept_as_text_and_reported() -> None:
    workbook = Workbook()
    sheet(workbook, "S", first=True)["B1"] = "#N/A"
    doc = parse_xlsx(to_bytes(workbook))
    assert rows(doc)[0].cells[-1].text == "#N/A"
    assert any("S!B1" in w and "error value" in w for w in doc.warnings)


# --- Formulas: never executed ------------------------------------------------------------------


def formula_workbook() -> bytes:
    workbook = Workbook()
    worksheet = sheet(workbook, "Calc", first=True)
    worksheet["A1"] = 1
    worksheet["B1"] = "=A1+1"
    return to_bytes(workbook)


def test_formula_without_cached_result_is_reported_not_executed() -> None:
    doc = parse_xlsx(formula_workbook())  # openpyxl writes no cached value
    (row,) = rows(doc)
    assert [(c.ref, c.text) for c in row.cells] == [("A1", "1"), ("B1", "")]
    assert "=A1+1" not in doc.canonical_text
    assert any("Calc!B1" in w and "no cached result" in w for w in doc.warnings)


def test_formula_with_cached_result_uses_it_and_warns_it_may_be_stale() -> None:
    data = replace_in_part(formula_workbook(), "xl/worksheets/sheet1.xml", b"<v></v>", b"<v>2</v>")
    doc = parse_xlsx(data)
    (row,) = rows(doc)
    assert [c.text for c in row.cells] == ["1", "2"]
    assert any("Calc" in w and "B1" in w and "may be stale" in w for w in doc.warnings)
    assert not any("no cached result" in w for w in doc.warnings)


# --- Partial extraction warnings ---------------------------------------------------------------


def test_merged_hidden_and_comment_warnings() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "Main", first=True)
    worksheet.append(["Merged title", None, "c"])
    worksheet.merge_cells("A1:B1")
    worksheet.append(["r2"])
    worksheet.row_dimensions[2].hidden = True
    worksheet.column_dimensions["C"].hidden = True
    worksheet["A1"].comment = Comment("reviewer note", "QA")
    secret = sheet(workbook, "Hidden")
    secret["A1"] = "kept"
    secret.sheet_state = "hidden"
    doc = parse_xlsx(to_bytes(workbook))
    assert "kept" in doc.canonical_text  # hidden content is included, not dropped
    assert "reviewer note" not in doc.canonical_text
    joined = "\n".join(doc.warnings)
    assert "Main!A1:B1" in joined and "merged" in joined
    assert "'Hidden' is hidden" in joined
    assert "hidden rows" in joined and "hidden columns" in joined
    assert "Main!A1" in joined and "comment" in joined


def test_empty_sheet_keeps_its_name_and_warns() -> None:
    workbook = Workbook()
    sheet(workbook, "Data", first=True)["A1"] = "x"
    sheet(workbook, "Blank")
    doc = parse_xlsx(to_bytes(workbook))
    assert doc.blocks[-1].text == "Blank"
    assert any("'Blank' has no values" in w for w in doc.warnings)


def test_charts_and_chart_sheets_are_reported() -> None:
    workbook = Workbook()
    worksheet = sheet(workbook, "Data", first=True)
    for value in (1, 2, 3):
        worksheet.append([value])
    chart = BarChart()
    chart.add_data(Reference(worksheet, min_col=1, min_row=1, max_row=3))
    worksheet.add_chart(chart, "C1")
    sheet_chart = BarChart()
    sheet_chart.add_data(Reference(worksheet, min_col=1, min_row=1, max_row=3))
    workbook.create_chartsheet("Chart1").add_chart(sheet_chart)
    doc = parse_xlsx(to_bytes(workbook))
    joined = "\n".join(doc.warnings)
    assert "chart sheet 'Chart1' not extracted" in joined
    assert "drawings" in joined


# --- Document properties -------------------------------------------------------------------


def test_core_properties_are_kept_as_written() -> None:
    workbook = Workbook()
    sheet(workbook, "S", first=True)["A1"] = "x"
    workbook.properties.title = "Approval Authority Matrix"
    doc = parse_xlsx(to_bytes(workbook))
    headers = {field.name: field.value for field in doc.headers}
    assert headers["dc:title"] == "Approval Authority Matrix"
    assert headers["dc:creator"] == "openpyxl"
    assert headers["dcterms:created"].endswith("Z")
    assert doc.title == "Approval Authority Matrix"


def test_missing_core_properties_are_not_invented() -> None:
    data = two_sheet_workbook()
    source = zipfile.ZipFile(io.BytesIO(data))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as target:
        for item in source.infolist():
            if item.filename != "docProps/core.xml":
                target.writestr(item, source.read(item.filename))
    doc = parse_xlsx(buffer.getvalue())
    assert doc.headers == ()
    assert doc.title is None


# --- Failures --------------------------------------------------------------------------------


def test_not_a_zip_file_fails_explicitly() -> None:
    with pytest.raises(DocumentParseError) as error:
        parse_xlsx(b"plain text, not a workbook")
    assert error.value.source_format is SourceFormat.XLSX
    assert "ZIP" in error.value.reason


def test_missing_workbook_part_fails_explicitly() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
    with pytest.raises(DocumentParseError, match="xl/workbook.xml"):
        parse_xlsx(buffer.getvalue())


def test_corrupt_workbook_fails_explicitly() -> None:
    data = replace_in_part(two_sheet_workbook(), "xl/workbook.xml", b"<sheets>", b"<sheets")
    with pytest.raises(DocumentParseError) as error:
        parse_xlsx(data)
    assert "could not be opened" in error.value.reason


def test_workbook_without_values_fails_explicitly() -> None:
    workbook = Workbook()
    sheet(workbook, "Empty", first=True)
    with pytest.raises(DocumentParseError, match="no cell values"):
        parse_xlsx(to_bytes(workbook))


# --- Contract --------------------------------------------------------------------------------


def test_offsets_provenance_and_determinism() -> None:
    data = two_sheet_workbook()
    doc = parse_xlsx(data)
    assert doc.source_format is SourceFormat.XLSX
    assert (
        (doc.parser, doc.parser_version)
        == (PARSER_NAME, PARSER_VERSION)
        == (
            "xlsx",
            "1+openpyxl-3.1.5",
        )
    )
    for block in doc.blocks:
        assert doc.canonical_text[block.char_start : block.char_end] == block.text
        for cell in block.cells:
            assert cell.text in block.text
    assert doc.canonical_text.startswith("Staffing\nTeam | FTE | Claims per FTE per day\n")
    assert parse_xlsx(data) == doc
