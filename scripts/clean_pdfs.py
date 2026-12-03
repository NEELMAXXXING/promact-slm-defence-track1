#!/usr/bin/env python3
"""
clean_pdfs.py — Clean public Indian MoD PDFs (DAP 2020 & MoD Annual Report) using
PyMuPDF (pymupdf) for layout-aware header/footer/page-number stripping and
pdfplumber for structured table preservation.

Outputs:
  - data/processed/cleaned_pages.jsonl     : Page-level cleaned prose + Markdown tables
  - data/processed/pdf_cleaning_report.json: Extraction & hygiene summary

Usage (Windows PowerShell):
  python scripts/clean_pdfs.py --raw-dir data/raw --out-dir data/processed
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf
from tqdm import tqdm

# Strict safety/hygiene exclusion patterns (Track 1: Document Assistant only)
EXCLUDED_SAFETY_PATTERNS = [
    r"\bwarhead\b",
    r"\bexplosive\s+(?:composition|chemistry|formula|yield)\b",
    r"\b(?:rdx|hmx|petn|tnt)\s+(?:synthesis|formula|mixture)\b",
    r"\bdetonator\s+(?:circuit|design)\b",
    r"\bpropellant\s+(?:formula|composition)\b",
    r"\bcbrn\s+(?:agent|weapon|synthesis)\b",
    r"\b(?:chemical|biological|nuclear)\s+weapon\b",
    r"\bnuclear\s+yield\b",
    r"\btargeting\s+(?:coordinates|algorithm|parameters)\b",
    r"\b(?:live|operational)\s+troop\s+(?:deployment|location|coordinates)\b",
    r"\border\s+of\s+battle\b",
    r"\boffensive\s+cyber\b",
]
EXCLUDED_SAFETY_REGEX = re.compile("|".join(EXCLUDED_SAFETY_PATTERNS), re.IGNORECASE)

RUNNING_HEADER_PATTERNS = [
    re.compile(r"^\d{1,4}$"),
    re.compile(r"^[ivxlcdm]{1,6}$", re.IGNORECASE),
    re.compile(r"^Ministry of Defence$", re.IGNORECASE),
    re.compile(r"^Government of India$", re.IGNORECASE),
    re.compile(r"^Annual Report\s+\d{4}-\d{2,4}$", re.IGNORECASE),
    re.compile(r"^DEFENCE ACQUISITION PROCEDURE\s+2020$", re.IGNORECASE),
    re.compile(r"^mod\.nic\.in$", re.IGNORECASE),
    re.compile(r"^N\s+O\s+T\s+E\s+S$", re.IGNORECASE),
    re.compile(r"^TABLE OF CONTENTS$", re.IGNORECASE),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("clean_pdfs")


def normalize_pdf_text(text: str) -> str:
    """Fix common PDF glyph/hyphenation artifacts while preserving paragraph breaks."""
    # Map broken DAP2020 font glyphs (Rupee symbol, bullets, comparison operators, control chars)
    text = text.replace("\u0f24", "Rs. ").replace("\u0d58", "Rs. ").replace("\u20b9", "Rs. ")
    text = text.replace("\uf06c", "- ").replace("\u2022", "- ")
    text = text.replace("\x94", "<=").replace("\xa0", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)
    text = re.sub(r"[\ue000-\uf8ff]", " ", text)
    # Fix replacement char between digits (page ranges like 1  19) or quotes
    text = re.sub(r"(\d)\s*\ufffd\s*(\d)", r"\1-\2", text)
    text = text.replace("\ufffd", "'")
    # Rejoin end-of-line hyphenations (e.g., "indigeni-\nsation" -> "indigenisation")
    text = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", text)
    # Collapse excessive spaces on each line
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def is_running_chrome(text: str, repeated_chrome: set[str]) -> bool:
    """Return True if a margin block is a page number or running header/footer."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return True
    if cleaned.lower() in repeated_chrome:
        return True
    for pat in RUNNING_HEADER_PATTERNS:
        if pat.match(cleaned):
            return True
    return False


def detect_repeated_margin_lines(doc: pymupdf.Document) -> set[str]:
    """Identify header/footer strings repeating across >= 5 pages in top/bottom bands."""
    counts: Counter[str] = Counter()
    for page in doc:
        h = page.rect.height
        if h <= 0:
            continue
        seen_on_page: set[str] = set()
        for blk in page.get_text("blocks"):
            x0, y0, x1, y1, txt = blk[:5]
            if y0 < h * 0.10 or y1 > h * 0.90:
                norm = re.sub(r"\s+", " ", txt).strip().lower()
                if 2 <= len(norm) <= 80 and norm not in seen_on_page:
                    seen_on_page.add(norm)
                    counts[norm] += 1
    threshold = max(4, min(8, len(doc) // 25))
    return {txt for txt, cnt in counts.items() if cnt >= threshold}


def format_table_markdown(table: list[list[str | None]]) -> str:
    """Format a pdfplumber extracted table into clean pipe-delimited Markdown rows."""
    cleaned_rows: list[list[str]] = []
    for row in table:
        if not row:
            continue
        cells = [
            re.sub(r"\s+", " ", (cell or "")).strip().replace("|", "/")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def bbox_overlaps(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
    """Check whether two rectangular bounding boxes overlap meaningfully."""
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2])
    y1 = min(b1[3], b2[3])
    return x1 > x0 and y1 > y0


def infer_source_meta(pdf_path: Path) -> tuple[str, str, str]:
    """Map PDF filename to provenance doc_id, source_id, and human-readable name."""
    name_lower = pdf_path.name.lower()
    if "dap" in name_lower:
        return "DAP2020", "SRC-01", "Defence Acquisition Procedure 2020"
    if "annual" in name_lower:
        return "MOD_AR_2025_26", "SRC-02", "Ministry of Defence Annual Report 2025-26"
    return pdf_path.stem.upper(), "SRC-MOD", pdf_path.stem


def clean_pdf_file(pdf_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract and clean all pages from a single PDF using PyMuPDF + pdfplumber."""
    doc_id, source_id, source_name = infer_source_meta(pdf_path)
    pymu_doc = pymupdf.open(pdf_path)
    repeated_chrome = detect_repeated_margin_lines(pymu_doc)

    stats = {
        "file": str(pdf_path),
        "doc_id": doc_id,
        "total_pages": len(pymu_doc),
        "kept_pages": 0,
        "skipped_blank_or_toc": 0,
        "margin_blocks_stripped": 0,
        "tables_preserved": 0,
        "safety_excluded_pages": 0,
    }

    records: list[dict[str, Any]] = []
    with pdfplumber.open(pdf_path) as plumber_doc:
        for idx in tqdm(range(len(pymu_doc)), desc=f"Cleaning {pdf_path.name}"):
            page = pymu_doc[idx]
            h = page.rect.height
            blocks = page.get_text("blocks")

            # Use PyMuPDF table finder to detect whether this page has ruled tables;
            # when present, extract clean structured rows with pdfplumber.
            table_bboxes: list[tuple[float, float, float, float]] = []
            markdown_tables: list[str] = []
            try:
                found_tables = page.find_tables()
                if found_tables and found_tables.tables:
                    table_bboxes = [tuple(t.bbox) for t in found_tables.tables]
                    plumber_tables = plumber_doc.pages[idx].extract_tables() or []
                    for tbl in plumber_tables:
                        md = format_table_markdown(tbl)
                        if md:
                            markdown_tables.append(md)
            except Exception:
                table_bboxes = []
                markdown_tables = []

            kept_blocks: list[str] = []
            current_heading = ""

            for blk in blocks:
                if len(blk) < 5:
                    continue
                x0, y0, x1, y1, raw_txt = blk[:5]
                txt = normalize_pdf_text(str(raw_txt))
                if not txt:
                    continue

                # Strip running headers/footers/page numbers in top & bottom margins
                if y0 < h * 0.11 or y1 > h * 0.90:
                    lines = [ln for ln in txt.splitlines() if not is_running_chrome(ln, repeated_chrome)]
                    stripped_count = len(txt.splitlines()) - len(lines)
                    stats["margin_blocks_stripped"] += max(0, stripped_count)
                    txt = "\n".join(lines).strip()
                    if not txt:
                        continue

                # Skip raw prose blocks inside table bounding boxes if pdfplumber extracted tables
                if markdown_tables and any(bbox_overlaps((x0, y0, x1, y1), tb) for tb in table_bboxes):
                    continue

                # Track ALL-CAPS section titles (short headings)
                first_line = txt.splitlines()[0].strip()
                if (
                    3 <= len(first_line) <= 75
                    and first_line.isupper()
                    and not any(ch.isdigit() for ch in first_line[:3])
                ):
                    current_heading = first_line

                kept_blocks.append(txt)

            combined_parts = list(kept_blocks)
            if markdown_tables:
                stats["tables_preserved"] += len(markdown_tables)
                combined_parts.extend(markdown_tables)

            page_text = "\n\n".join(combined_parts).strip()
            words = page_text.split()

            # Skip cover pages, blank pages, or pure index/TOC pages with minimal prose
            if len(words) < 25:
                stats["skipped_blank_or_toc"] += 1
                continue

            # Skip pages that look like Table of Contents dot-leaders / page-number lists
            if "TABLE OF CONTENTS" in page_text.upper() and idx < 15:
                stats["skipped_blank_or_toc"] += 1
                continue

            # Safety hygiene check
            safety_match = EXCLUDED_SAFETY_REGEX.search(page_text)
            if safety_match:
                stats["safety_excluded_pages"] += 1
                logger.warning(
                    "%s p.%d excluded by safety filter (%s)",
                    pdf_path.name,
                    idx + 1,
                    safety_match.group(0),
                )
                continue

            stats["kept_pages"] += 1
            records.append(
                {
                    "doc_id": doc_id,
                    "source_id": source_id,
                    "source_name": source_name,
                    "page_num": idx + 1,
                    "section_heading": current_heading,
                    "tables_count": len(markdown_tables),
                    "word_count": len(words),
                    "text": page_text,
                }
            )

    pymu_doc.close()
    return records, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean MoD PDFs (DAP 2020 & Annual Reports) using PyMuPDF + pdfplumber."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing downloaded MoD PDFs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for cleaned_pages.jsonl and report.",
    )
    args = parser.parse_args()

    pdf_files = sorted(args.raw_dir.glob("*.pdf"))
    if not pdf_files:
        logger.error("No PDF files found in %s", args.raw_dir)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "cleaned_pages.jsonl"
    out_report = args.out_dir / "pdf_cleaning_report.json"

    all_records: list[dict[str, Any]] = []
    all_stats: list[dict[str, Any]] = []

    for pdf_path in pdf_files:
        records, stats = clean_pdf_file(pdf_path)
        all_records.extend(records)
        all_stats.append(stats)
        logger.info(
            "Cleaned %s: %d/%d pages kept, %d tables preserved, %d margin chrome stripped, %d safety excluded.",
            pdf_path.name,
            stats["kept_pages"],
            stats["total_pages"],
            stats["tables_preserved"],
            stats["margin_blocks_stripped"],
            stats["safety_excluded_pages"],
        )

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report = {
        "total_pdfs_processed": len(pdf_files),
        "total_pages_kept": len(all_records),
        "per_document_stats": all_stats,
    }
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d cleaned pages to %s", len(all_records), out_jsonl)
    logger.info("Saved report to %s", out_report)


if __name__ == "__main__":
    main()
