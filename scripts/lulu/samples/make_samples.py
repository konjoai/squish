"""Write plain print files for sandbox orders, so no real book has to go online.

The book is an 8.5 x 8.5 in, 32-page paperback with 0.125 in bleed. Lulu's paperback spine is
pages / 444 + 0.06 in, so the cover wrap is 2 * (8.5 + 0.125) + 32 / 444 + 0.06 = 17.382 in wide.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES = 32
POINTS = 72
SIDE = 8.75
COVER_WIDTH = 2 * (8.5 + 0.125) + PAGES / 444 + 0.06


def pdf(page_count: int, width: float, height: float) -> bytes:
    """Return a PDF of pale pages with a purple square, sized in inches."""
    wide, high = round(width * POINTS, 2), round(height * POINTS, 2)
    drawing = f"0.95 0.92 1 rg 0 0 {wide} {high} re f 0.5 0.35 0.8 rg 200 200 200 200 re f"
    kids = " ".join(f"{number} 0 R" for number in range(4, 4 + page_count))
    page = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wide} {high}] /Contents 3 0 R >>"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {page_count} /Resources << >> >>",
        f"<< /Length {len(drawing)} >>\nstream\n{drawing}\nendstream",
        *[page] * page_count,
    ]
    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    entries = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    table = f"xref\n0 {size}\n0000000000 65535 f \n{entries}"
    trailer = f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF\n"
    return (body + table + trailer).encode("ascii")


if __name__ == "__main__":
    (HERE / "sample_interior.pdf").write_bytes(pdf(PAGES, SIDE, SIDE))
    (HERE / "sample_cover.pdf").write_bytes(pdf(1, COVER_WIDTH, SIDE))
