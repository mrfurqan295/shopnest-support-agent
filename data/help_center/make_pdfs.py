"""Build the two PDF help pages, whose facts live in tables.

A PDF is text objects plus a byte-offset table, so the standard library is
enough. Run:  python -m data.help_center.make_pdfs
"""

from __future__ import annotations

import textwrap
from pathlib import Path

OUT_DIR = Path(__file__).parent
PAGE_W, PAGE_H, MARGIN = 612, 792, 60
BODY, LEADING, CELL_PAD = 10, 14, 5
# Average Helvetica character width as a fraction of the font size.
CHAR_WIDTH = 0.52

Table = tuple[list[int], list[list[str]]]  # column widths in points, then rows
Block = tuple[str, str | Table]

SHIPPING_RATES: list[Block] = [
    ("h1", "Shipping rates"),
    ("p", "Rates are per order, in US dollars. The order total is counted after discounts."),
    ("h2", "Rates inside the United States"),
    (
        "table",
        (
            [110, 120, 130, 130],
            [
                ["Method", "Delivery time", "Order under $50", "Order of $50 or more"],
                ["Standard", "3 to 5 business days", "$4.99", "Free"],
                ["Express", "2 business days", "$12.99", "$9.99"],
                ["Overnight", "1 business day", "$24.99", "$19.99"],
            ],
        ),
    ),
    (
        "p",
        "Standard shipping to Alaska and Hawaii takes 5 to 8 business days. The rate is the same.",
    ),
    ("h2", "International rates"),
    (
        "table",
        (
            [130, 130, 115, 115],
            [
                ["Destination", "Delivery time", "First 5 lb", "Each extra lb"],
                ["Canada", "6 to 10 business days", "$14.99", "$2.00"],
                ["United Kingdom", "8 to 12 business days", "$19.99", "$3.00"],
                ["European Union", "8 to 14 business days", "$21.99", "$3.50"],
                ["Australia", "10 to 16 business days", "$27.99", "$4.50"],
            ],
        ),
    ),
    ("p", "Free standard shipping applies only to orders sent inside the United States."),
]

WARRANTY_COVERAGE: list[Block] = [
    ("h1", "Warranty coverage"),
    ("p", "The warranty starts on the day of delivery. It leads to a repair or a replacement."),
    ("h2", "Warranty length by product type"),
    (
        "table",
        (
            [105, 75, 155, 155],
            [
                ["Product type", "Length", "Covered", "Not covered"],
                [
                    "Electronics",
                    "12 months",
                    "Parts, battery faults, charging",
                    "Drops and water damage",
                ],
                [
                    "Refurbished electronics",
                    "6 months",
                    "Parts and charging",
                    "Battery wear, scratches",
                ],
                [
                    "Home appliances",
                    "24 months",
                    "Motor and heating parts",
                    "Limescale, missing parts",
                ],
                ["Other home items", "6 months", "Cracks and loose joints", "Stains and dents"],
                ["Shoes", "6 months", "Sole coming off, broken eyelets", "Worn soles"],
                ["Clothing", "90 days", "Open seams, broken zips", "Shrinking after washing"],
                ["Toys", "90 days", "Broken parts and electronics", "Lost pieces"],
                ["Beauty and books", "None", "Not applicable", "Not applicable"],
            ],
        ),
    ),
    ("p", "A replacement item is covered for the time left on the original warranty."),
]

PAGES: dict[str, tuple[str, list[Block]]] = {
    "shipping-rates.pdf": ("shipping", SHIPPING_RATES),
    "warranty-coverage.pdf": ("warranty", WARRANTY_COVERAGE),
}


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _text(x: float, y: float, text: str, *, size: int = BODY, bold: bool = False) -> str:
    font = "F2" if bold else "F1"
    return f"BT /{font} {size} Tf {x:.1f} {y:.1f} Td ({_escape(text)}) Tj ET"


def _wrap(text: str, width: float) -> list[str]:
    return textwrap.wrap(text, int(width / (BODY * CHAR_WIDTH))) or [""]


def _table(table: Table, top: float) -> tuple[list[str], float]:
    """Draw a ruled table. The lines are what lets a parser find the cells."""
    widths, rows = table
    ops: list[str] = []
    edges = [MARGIN]
    for width in widths:
        edges.append(edges[-1] + width)
    y = top
    ops.append(f"{edges[0]} {y:.1f} m {edges[-1]} {y:.1f} l S")
    for number, row in enumerate(rows):
        cells = [_wrap(text, w - 2 * CELL_PAD) for text, w in zip(row, widths, strict=True)]
        height = max(len(lines) for lines in cells) * LEADING + CELL_PAD
        for x, lines in zip(edges, cells, strict=False):
            for offset, line in enumerate(lines):
                baseline = y - LEADING * (offset + 1) + 2
                ops.append(_text(x + CELL_PAD, baseline, line, bold=number == 0))
        y -= height
        ops.append(f"{edges[0]} {y:.1f} m {edges[-1]} {y:.1f} l S")
    ops += [f"{x} {top:.1f} m {x} {y:.1f} l S" for x in edges]
    return ops, y


def build_pdf(category: str, blocks: list[Block]) -> bytes:
    """One page of headings, paragraphs and tables as PDF bytes."""
    ops = ["0.5 w"]
    y: float = PAGE_H - MARGIN
    title = ""
    for kind, content in blocks:
        if kind == "table":
            assert not isinstance(content, str)
            table_ops, y = _table(content, y)
            ops += table_ops
            y -= LEADING
            continue
        assert isinstance(content, str)
        if kind == "p":
            for line in _wrap(content, PAGE_W - 2 * MARGIN):
                y -= LEADING
                ops.append(_text(MARGIN, y, line))
            y -= LEADING / 2
            continue
        size = 18 if kind == "h1" else 13
        title = title or content
        y -= size + 8
        ops.append(_text(MARGIN, y, content, size=size, bold=True))
        y -= 8
    assert y > MARGIN, "content does not fit on one page"

    stream = "\n".join(ops).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>".encode("ascii"),
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        f"<< /Title ({_escape(title)}) /Subject ({category}) >>".encode("ascii"),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 7 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def main() -> None:
    for name, (category, blocks) in PAGES.items():
        (OUT_DIR / name).write_bytes(build_pdf(category, blocks))


if __name__ == "__main__":
    main()
