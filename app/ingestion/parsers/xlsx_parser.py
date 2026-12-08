"""XLSX parser (openpyxl): worksheets in workbook order, one table per sheet, one block per row.

Each sheet opens with a heading block holding its name. Each non-empty row becomes a table-row
block whose locator names the sheet and the cell range, and whose cells keep their own coordinate.
A sheet's first non-empty row is its header row only when every non-empty cell in it is bold in the
file; data cells then carry the text of their column's header cell. Nothing is guessed from content.

Values are rendered as text without further normalisation: stored text exactly (whitespace-only
counts as empty), integers and integral floats without ".0", other floats in Python's shortest
round-trip form, booleans as TRUE/FALSE, dates in ISO format. Display formats are not applied.

Formulas are never executed: a formula cell shows the result cached in the file, with a warning
that it may be stale, or stays empty with a warning when no result is cached. Content that is only
partly extracted (merged ranges, hidden sheets/rows/columns, comments, charts, drawings, error
values, display formats) is reported in ``warnings``.
"""

import io
import warnings as python_warnings
import zipfile
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from importlib.metadata import version
from typing import Final

from openpyxl import load_workbook
from openpyxl.cell.cell import Cell, MergedCell
from openpyxl.workbook.workbook import Workbook
from openpyxl.worksheet.worksheet import Worksheet

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import BlockKind, ParsedDocument, TableCell
from app.ingestion.parsers.base import (
    CELL_SEPARATOR,
    DocumentParseError,
    PendingBlock,
    assemble,
    sha256_hex,
)
from app.ingestion.parsers.ooxml import check_package, core_properties, load_error, title_from

PARSER_NAME: Final = "xlsx"
PARSER_VERSION: Final = f"1+openpyxl-{version('openpyxl')}"
SOURCE_FORMAT: Final = SourceFormat.XLSX
GENERAL_FORMAT: Final = "General"
LARGEST_EXACT_INTEGER: Final = 2**53  # floats beyond this are not shown as integers


def _load(data: bytes, *, data_only: bool, notices: list[str]) -> Workbook:
    """Open the workbook; ``data_only`` reads cached formula results instead of formulas."""
    with python_warnings.catch_warnings(record=True) as caught:
        python_warnings.simplefilter("always")
        try:
            workbook = load_workbook(
                io.BytesIO(data), data_only=data_only, keep_vba=False, keep_links=False
            )
        except Exception as error:  # the loader raises many undocumented exception types
            raise load_error(SOURCE_FORMAT, error) from error
    notices.extend(f"openpyxl: {item.message}" for item in caught)
    return workbook


def _render(value: object) -> str:
    match value:
        case None:
            return ""
        case bool():
            return "TRUE" if value else "FALSE"
        case datetime():
            return value.date().isoformat() if value.time() == time() else value.isoformat()
        case date() | time():
            return value.isoformat()
        case timedelta():
            return str(value)
        case int():
            return str(value)
        case float():
            if value.is_integer() and abs(value) < LARGEST_EXACT_INTEGER:
                return str(int(value))
            return repr(value)
        case str():
            return value if value.strip() else ""
        case _:
            return str(value)


def _is_bold(cell: Cell | MergedCell) -> bool:
    return bool(cell.font is not None and cell.font.b)


def _rows(sheet: Worksheet, area: Worksheet) -> Iterator[tuple[Cell | MergedCell, ...]]:
    """Rows of ``sheet`` over the used area of ``area``, from row 1.

    The bounds are always explicit: unbounded ``iter_rows`` creates cells from A1, which would
    widen the used area.
    """
    rows = sheet.iter_rows(
        min_row=1, max_row=area.max_row, min_col=area.min_column, max_col=area.max_column
    )
    return iter(rows)


def _has_formulas(workbook: Workbook) -> bool:
    return any(
        cell.data_type == "f"
        for sheet in workbook.worksheets
        if isinstance(sheet, Worksheet)
        for row in _rows(sheet, sheet)
        for cell in row
    )


class _SheetReader:
    """Turns one worksheet into pending blocks, collecting warnings as it goes."""

    def __init__(self, layout: Worksheet, values: Worksheet, table_index: int) -> None:
        self.layout = layout  # formulas, fonts, formats and comments
        self.values = values  # cached formula results (the same sheet when there are no formulas)
        self.name = layout.title
        self.table_index = table_index
        self.warnings: list[str] = []
        self._stale: list[str] = []

    def _where(self, ref: str) -> str:
        return f"{self.name}!{ref}"

    def _cell_text(self, cell: Cell | MergedCell, cached: Cell | MergedCell) -> str:
        if isinstance(cell, MergedCell):
            return ""  # covered by a merged range; the value lives in its top-left cell
        ref = cell.coordinate
        value = cell.value
        if cell.data_type == "f":
            value = cached.value
            if value is None:
                self.warnings.append(
                    f"{self._where(ref)}: formula has no cached result; cell left empty "
                    "(formulas are never executed)"
                )
            else:
                self._stale.append(ref)
        text = _render(value)
        if cell.data_type == "e" or (cell.data_type == "f" and cached.data_type == "e"):
            self.warnings.append(f"{self._where(ref)}: error value {text} kept as text")
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        if is_number and not cell.is_date and cell.number_format != GENERAL_FORMAT:
            self.warnings.append(
                f"{self._where(ref)}: number format {cell.number_format!r} not applied; "
                f"raw value {text} kept"
            )
        if cell.comment is not None:
            self.warnings.append(f"{self._where(ref)}: cell comment not extracted")
        return text

    def _sheet_warnings(self) -> None:
        sheet = self.layout
        if sheet.sheet_state != "visible":
            self.warnings.append(
                f"sheet {self.name!r} is {sheet.sheet_state}; its content is included"
            )
        for merged in sorted(
            sheet.merged_cells.ranges, key=lambda item: (item.min_row, item.min_col)
        ):
            self.warnings.append(
                f"{self._where(merged.coord)}: merged range; its value is kept in "
                f"{merged.coord.split(':')[0]} only"
            )
        rows = sorted(number for number, dim in sheet.row_dimensions.items() if dim.hidden)
        if rows:
            listed = ", ".join(map(str, rows))
            self.warnings.append(f"sheet {self.name!r}: hidden rows {listed} included")
        columns = sorted(
            (letter for letter, dim in sheet.column_dimensions.items() if dim.hidden),
            key=lambda letter: (len(letter), letter),
        )
        if columns:
            listed = ", ".join(columns)
            self.warnings.append(f"sheet {self.name!r}: hidden columns {listed} included")

    def blocks(self) -> list[PendingBlock]:
        self._sheet_warnings()
        path = (self.name,)
        pending = [
            PendingBlock(
                kind=BlockKind.HEADING,
                text=self.name,
                section_path=path,
                heading_level=1,
                sheet=self.name,
            )
        ]
        headers: dict[int, str | None] | None = None  # column -> header text, once decided
        for layout_row, value_row in zip(
            _rows(self.layout, self.layout), _rows(self.values, self.layout), strict=True
        ):
            texts = [
                self._cell_text(cell, cached)
                for cell, cached in zip(layout_row, value_row, strict=True)
            ]
            filled = [index for index, text in enumerate(texts) if text]
            if not filled:
                continue
            # keep formula cells even without a cached result, so their coordinates stay visible
            last = max(
                index
                for index, (cell, text) in enumerate(zip(layout_row, texts, strict=True))
                if text or cell.data_type == "f"
            )
            row_cells = layout_row[: last + 1]
            texts = texts[: last + 1]
            is_header = False
            if headers is None:  # the first non-empty row decides whether the sheet has a header
                is_header = all(_is_bold(row_cells[index]) for index in filled)
                headers = (
                    {
                        _column(cell): (text or None)
                        for cell, text in zip(row_cells, texts, strict=True)
                    }
                    if is_header
                    else {}
                )
            refs = [_coordinate(cell) for cell in row_cells]
            cells = tuple(
                TableCell(
                    header=None if is_header else headers.get(_column(cell)),
                    text=text,
                    ref=ref,
                )
                for cell, text, ref in zip(row_cells, texts, refs, strict=True)
            )
            pending.append(
                PendingBlock(
                    kind=BlockKind.TABLE_ROW,
                    text=CELL_SEPARATOR.join(texts),
                    section_path=path,
                    cells=cells,
                    is_header_row=is_header,
                    table_index=self.table_index,
                    row_index=_row(row_cells[0]) - 1,
                    sheet=self.name,
                    cell_range=refs[0] if len(refs) == 1 else f"{refs[0]}:{refs[-1]}",
                )
            )
        if len(pending) == 1:
            self.warnings.append(f"sheet {self.name!r} has no values; only its name is kept")
        if self._stale:
            self.warnings.append(
                f"sheet {self.name!r}: formula cells {', '.join(self._stale)} show cached results; "
                "formulas are never executed, so these may be stale"
            )
        return pending


def _coordinate(cell: Cell | MergedCell) -> str:
    return str(cell.coordinate)


def _column(cell: Cell | MergedCell) -> int:
    return int(cell.column or 0)


def _row(cell: Cell | MergedCell) -> int:
    return int(cell.row or 0)


def parse_xlsx(data: bytes) -> ParsedDocument:
    """Parse the bytes of one workbook. Raises ``DocumentParseError`` with a reason on failure."""
    check_package(SOURCE_FORMAT, data)
    notices: list[str] = []
    layout = _load(data, data_only=False, notices=notices)
    values = _load(data, data_only=True, notices=notices) if _has_formulas(layout) else layout
    pending: list[PendingBlock] = []
    warnings: list[str] = []
    rows = 0
    for table_index, sheet in enumerate(layout.worksheets):
        if not isinstance(sheet, Worksheet):
            continue
        cached = values[sheet.title]
        assert isinstance(cached, Worksheet)
        reader = _SheetReader(sheet, cached, table_index)
        sheet_blocks = reader.blocks()
        rows += len(sheet_blocks) - 1
        pending.extend(sheet_blocks)
        warnings.extend(reader.warnings)
    if rows == 0:
        raise DocumentParseError(SOURCE_FORMAT, "no cell values in any worksheet")
    warnings.extend(f"chart sheet {chart.title!r} not extracted" for chart in layout.chartsheets)
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        if any(name.startswith("xl/drawings/") for name in package.namelist()):
            warnings.append("workbook contains drawings (charts, images or shapes) not extracted")
    headers, property_warnings = core_properties(data)
    canonical_text, blocks = assemble(pending)
    return ParsedDocument(
        source_format=SOURCE_FORMAT,
        input_sha256=sha256_hex(data),
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=title_from(headers),
        canonical_text=canonical_text,
        blocks=blocks,
        headers=headers,
        warnings=tuple(dict.fromkeys([*warnings, *property_warnings, *notices])),
    )
