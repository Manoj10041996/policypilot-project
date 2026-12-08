"""Build small PDFs byte by byte for parser tests (standard library only).

Text uses the standard Helvetica fonts (WinAnsi encoding), so no font files are embedded. A page is
a list of ``Run`` objects; each run is one text-show operation, optionally wrapped in marked content
(an MCID for tagged text, or ``/Artifact`` for page furniture). ``Elem`` trees become the structure
tree: a kid is another ``Elem`` or ``Ref(page, mcid)`` (pages counted from 0). A reference to a page
other than its element's page is written as a marked-content reference (MCR) dictionary, exactly as
LibreOffice does for paragraphs that cross a page break.
"""

from dataclasses import dataclass, field

PAGE_WIDTH, PAGE_HEIGHT = 612, 792


@dataclass(frozen=True)
class Run:
    text: str
    y: float = 700
    x: float = 72
    mcid: int | None = None
    tag: str = "P"
    bold: bool = False
    artifact: bool = False


@dataclass(frozen=True)
class Ref:
    page: int
    mcid: int


@dataclass
class Elem:
    role: str
    kids: list["Elem | Ref"] = field(default_factory=list)
    page: int | None = None  # the element's /Pg; defaults to the page of its first reference


def _literal(text: str) -> bytes:
    raw = text.encode("cp1252")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def _text_string(text: str) -> bytes:
    return b"<FEFF" + text.encode("utf-16-be").hex().upper().encode() + b">"


def _content(runs: list[Run], image: bool) -> bytes:
    parts: list[bytes] = []
    if image:
        parts.append(b"q %d 0 0 %d 0 0 cm /Im1 Do Q" % (PAGE_WIDTH, PAGE_HEIGHT))
    for run in runs:
        show = b"BT /%s 10 Tf %.2f %.2f Td %s Tj ET" % (
            b"F2" if run.bold else b"F1",
            run.x,
            run.y,
            _literal(run.text),
        )
        if run.artifact:
            show = b"/Artifact BMC " + show + b" EMC"
        elif run.mcid is not None:
            tag = run.tag.replace(" ", "#20").encode()  # PDF names escape spaces as #20
            show = b"/%s <</MCID %d>> BDC " % (tag, run.mcid) + show + b" EMC"
        parts.append(show)
    return b"\n".join(parts)


def _first_page(elem: Elem) -> int:
    for kid in elem.kids:
        if isinstance(kid, Ref):
            return kid.page
        found = _first_page(kid)
        if found >= 0:
            return found
    return -1


def build_pdf(
    pages: list[list[Run]],
    structure: list[Elem] | None = None,
    info: dict[str, str] | None = None,
    role_map: dict[str, str] | None = None,
    image_pages: frozenset[int] = frozenset(),
    encrypt: bool = False,
) -> bytes:
    objects: list[bytes] = []

    def reserve() -> int:
        objects.append(b"")
        return len(objects)

    catalog, pages_obj, font, bold_font, image = (reserve() for _ in range(5))
    page_ids = [reserve() for _ in pages]
    objects[font - 1] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    objects[bold_font - 1] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    )
    objects[image - 1] = (
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
        b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"
    )
    for index, runs in enumerate(pages):
        stream = _content(runs, index in image_pages)
        content = reserve()
        objects[content - 1] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        objects[page_ids[index] - 1] = (
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %d %d] /Contents %d 0 R "
            b"/Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> /XObject << /Im1 %d 0 R >> >> >>"
            % (pages_obj, PAGE_WIDTH, PAGE_HEIGHT, content, font, bold_font, image)
        )
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    objects[pages_obj - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages))

    catalog_extra = b""
    if structure is not None:
        tree_root = reserve()

        def write(elem: Elem, parent: int) -> int:
            number = reserve()
            page = elem.page if elem.page is not None else max(_first_page(elem), 0)
            items: list[bytes] = []
            for kid in elem.kids:
                if isinstance(kid, Ref):
                    if kid.page == page:
                        items.append(b"%d" % kid.mcid)
                    else:
                        items.append(
                            b"<< /Type /MCR /Pg %d 0 R /MCID %d >>" % (page_ids[kid.page], kid.mcid)
                        )
                else:
                    items.append(b"%d 0 R" % write(kid, number))
            objects[number - 1] = b"<< /Type /StructElem /S /%s /P %d 0 R /Pg %d 0 R /K [%s] >>" % (
                elem.role.replace(" ", "#20").encode(),
                parent,
                page_ids[page],
                b" ".join(items),
            )
            return number

        top = [write(elem, tree_root) for elem in structure]
        roles = b"".join(
            b"/%s /%s " % (k.replace(" ", "#20").encode(), v.encode())
            for k, v in (role_map or {}).items()
        )
        objects[tree_root - 1] = b"<< /Type /StructTreeRoot /K [%s] /RoleMap << %s>> >>" % (
            b" ".join(b"%d 0 R" % n for n in top),
            roles,
        )
        catalog_extra = b" /StructTreeRoot %d 0 R /MarkInfo << /Marked true >>" % tree_root
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R%s >>" % (pages_obj, catalog_extra)

    trailer_extra = b""
    if info:
        info_obj = reserve()
        objects[info_obj - 1] = (
            b"<< "
            + b" ".join(b"/%s %s" % (k.encode(), _text_string(v)) for k, v in info.items())
            + b" >>"
        )
        trailer_extra += b" /Info %d 0 R" % info_obj
    if encrypt:
        encryption = reserve()
        objects[encryption - 1] = b"<< /Filter /Standard /V 1 /R 2 /O <%s> /U <%s> /P -4 >>" % (
            b"11" * 32,
            b"22" * 32,
        )
        trailer_extra += b" /Encrypt %d 0 R /ID [<%s> <%s>]" % (encryption, b"33" * 16, b"33" * 16)

    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R%s >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        trailer_extra,
        xref,
    )
    return bytes(out)


def build_scanned_pdf(
    images: list[tuple[bytes, int, int]],
    text_page: int | None = None,
    extra_image_page: int | None = None,
    image_filter: str = "DCTDecode",
) -> bytes:
    """A PDF like the corpus scans: each page is one JPEG drawn over the whole page.

    ``images`` holds (JPEG bytes, width, height); the page size in points equals the image size.
    ``text_page`` adds a line of text to that page and ``extra_image_page`` draws a second image
    on it, to test rejection of pages that are not plain scans.
    """
    objects: list[bytes] = []

    def reserve() -> int:
        objects.append(b"")
        return len(objects)

    catalog, pages_obj, font = (reserve() for _ in range(3))
    objects[font - 1] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    page_ids = []
    for index, (jpeg, width, height) in enumerate(images):
        image = reserve()
        objects[image - 1] = (
            b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
            b"/BitsPerComponent 8 /Filter /%s /Length %d >>\nstream\n%s\nendstream"
            % (width, height, image_filter.encode(), len(jpeg), jpeg)
        )
        draw = b"q %d 0 0 %d 0 0 cm /Im1 Do Q" % (width, height)
        if extra_image_page == index:
            draw += b"\nq 10 0 0 10 0 0 cm /Im1 Do Q"
        if text_page == index:
            draw += b"\nBT /F1 10 Tf 20 20 Td (Hidden text) Tj ET"
        content = reserve()
        objects[content - 1] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(draw), draw)
        page = reserve()
        objects[page - 1] = (
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %d %d] /Contents %d 0 R "
            b"/Resources << /Font << /F1 %d 0 R >> /XObject << /Im1 %d 0 R >> >> >>"
            % (pages_obj, width, height, content, font, image)
        )
        page_ids.append(page)
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    objects[pages_obj - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_obj
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        xref,
    )
    return bytes(out)
