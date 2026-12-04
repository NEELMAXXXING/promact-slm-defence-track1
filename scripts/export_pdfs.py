#!/usr/bin/env python3
"""
export_pdfs.py — Render docs/REPORT.md (<= 4 pages) and docs/MODEL_CARD.md (1 page)
into clean A4 PDFs using markdown-it-py + PyMuPDF Story, embedding outputs/loss_curve.png.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from markdown_it import MarkdownIt

CSS_REPORT = """
body {
    font-family: Helvetica, Arial, sans-serif;
    font-size: 9.1pt;
    line-height: 1.34;
    color: #1e293b;
}
h1 {
    font-size: 14.5pt;
    color: #0f172a;
    border-bottom: 2px solid #d97706;
    padding-bottom: 4px;
    margin-top: 0;
    margin-bottom: 8px;
}
h2 {
    font-size: 11pt;
    color: #0f3d2e;
    margin-top: 10px;
    margin-bottom: 4px;
    border-bottom: 0.75px solid #cbd5e1;
    padding-bottom: 2px;
}
p { margin: 4px 0; }
ul, ol { margin: 4px 0 6px 16px; padding: 0; }
li { margin-bottom: 2.5px; }
code {
    font-family: Courier, monospace;
    font-size: 8.3pt;
    background-color: #f1f5f9;
    padding: 1px 3px;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 8px 0;
    font-size: 7.9pt;
}
th {
    background-color: #0f291e;
    color: #ffffff;
    text-align: left;
    padding: 4px 5px;
    border: 0.5px solid #94a3b8;
}
td {
    padding: 3.5px 5px;
    border: 0.5px solid #cbd5e1;
    vertical-align: top;
}
tr:nth-child(even) td {
    background-color: #f8fafc;
}
hr {
    border: none;
    border-top: 0.5px solid #cbd5e1;
    margin: 7px 0;
}
.figure-box {
    text-align: center;
    margin: 6px 0;
}
.figure-caption {
    font-size: 8pt;
    color: #475569;
    margin-top: 2px;
}
"""

CSS_CARD = """
body {
    font-family: Helvetica, Arial, sans-serif;
    font-size: 9pt;
    line-height: 1.32;
    color: #1e293b;
}
h1 {
    font-size: 13.5pt;
    color: #0f172a;
    border-bottom: 2px solid #d97706;
    padding-bottom: 4px;
    margin-top: 0;
    margin-bottom: 7px;
}
h2 {
    font-size: 10.5pt;
    color: #0f3d2e;
    margin-top: 8px;
    margin-bottom: 3px;
}
p { margin: 3px 0; }
ul { margin: 3px 0 5px 15px; padding: 0; }
li { margin-bottom: 2px; }
code {
    font-family: Courier, monospace;
    font-size: 8.2pt;
    background-color: #f1f5f9;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0;
    font-size: 8pt;
}
th {
    background-color: #0f291e;
    color: #ffffff;
    text-align: left;
    padding: 4px 5px;
    border: 0.5px solid #94a3b8;
}
td {
    padding: 3.5px 5px;
    border: 0.5px solid #cbd5e1;
}
"""


def render_markdown_to_pdf(
    md_path: Path,
    pdf_path: Path,
    css: str,
    inject_loss_plot: bool = False,
) -> int:
    md_text = md_path.read_text(encoding="utf-8")
    md = MarkdownIt("commonmark").enable("table")
    body_html = md.render(md_text)

    if inject_loss_plot and Path("outputs/loss_curve.png").exists():
        img_block = (
            '<div class="figure-box">'
            '<img src="outputs/loss_curve.png" width="380"/>'
            '<div class="figure-caption">Figure 1: QLoRA (NF4 r=16) Training &amp; Validation Loss on Google Colab T4.</div>'
            "</div>"
        )
        # Insert figure right before Section 4 heading
        body_html = body_html.replace(
            "<h2>4. Evaluation", img_block + "\n<h2>4. Evaluation", 1
        )

    full_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body_html}</body></html>"
    story = pymupdf.Story(html=full_html, archive=pymupdf.Archive("."))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 34, -36, -34)

    writer = pymupdf.DocumentWriter(str(pdf_path))
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()

    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    doc.close()
    return n_pages


def main() -> None:
    report_pages = render_markdown_to_pdf(
        Path("docs/REPORT.md"),
        Path("docs/REPORT.pdf"),
        CSS_REPORT,
        inject_loss_plot=True,
    )
    card_pages = render_markdown_to_pdf(
        Path("docs/MODEL_CARD.md"),
        Path("docs/MODEL_CARD.pdf"),
        CSS_CARD,
        inject_loss_plot=False,
    )
    print(f"docs/REPORT.pdf     : {report_pages} pages (limit <= 4)")
    print(f"docs/MODEL_CARD.pdf : {card_pages} page(s) (limit == 1)")
    assert report_pages <= 4, f"REPORT.pdf exceeded 4 pages ({report_pages})"
    assert card_pages == 1, f"MODEL_CARD.pdf exceeded 1 page ({card_pages})"


if __name__ == "__main__":
    main()
