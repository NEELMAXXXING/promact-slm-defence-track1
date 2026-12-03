#!/usr/bin/env python3
"""
fetch_pib_mod.py — Polite scraper for public, unclassified PIB Ministry of Defence
press releases (https://pib.gov.in/newsite/pmreleases.aspx?mincode=33).

Outputs:
  - data/raw/pib_mod/pib_mod_releases.jsonl : Cleaned release records (text, metadata)
  - data/raw/pib_mod/fetch_manifest.json    : Provenance log (URLs, dates, counts, exclusions)

Usage (Windows PowerShell):
  python scripts/fetch_pib_mod.py --max-releases 150 --months 12 --delay 1.5
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

PIB_LISTING_URL = "https://pib.gov.in/newsite/pmreleases.aspx?mincode=33"
PIB_RELEASE_CANONICAL = "https://pib.gov.in/PressReleasePage.aspx?PRID={prid}"
PIB_RELEASE_IFRAME = "https://pib.gov.in/PressReleaseIframePage.aspx?PRID={prid}"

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

# Boilerplate lines commonly appearing at the tail of PIB press releases
PIB_BOILERPLATE_REGEX = re.compile(
    r"^(\*{3,}|[A-Z]{2,5}/[A-Z]{2,5}(?:/[A-Z]{2,5})*|"
    r"Follow us on social media.*|"
    r"PIB Headquarters.*|"
    r"\(Release ID:\s*\d+\)\s*Visitor Counter\s*:\s*\d+.*)$",
    re.IGNORECASE,
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en-GB;q=0.9,en-US;q=0.8,en;q=0.7",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fetch_pib_mod")


def build_session() -> requests.Session:
    """Create a requests Session with polite retries and browser headers."""
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def extract_prids_from_html(html: str) -> list[str]:
    """Extract unique PIB Press Release IDs (PRIDs) from listing HTML."""
    prids: list[str] = []
    seen: set[str] = set()

    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["a", "li", "div"], href=True):
        href = str(tag.get("href", ""))
        for match in re.finditer(r"PRID=(\d+)", href, re.IGNORECASE):
            prid = match.group(1)
            if prid not in seen:
                seen.add(prid)
                prids.append(prid)

    # Fallback regex across raw HTML (handles onclick / script links)
    for match in re.finditer(r"PRID=(\d+)", html, re.IGNORECASE):
        prid = match.group(1)
        if prid not in seen:
            seen.add(prid)
            prids.append(prid)

    return prids


def extract_aspnet_fields(soup: BeautifulSoup) -> dict[str, str]:
    """Extract hidden ASP.NET form state inputs for month/year pagination."""
    fields: dict[str, str] = {}
    for inp in soup.find_all("input", {"type": "hidden"}):
        name = inp.get("name")
        if name:
            fields[name] = inp.get("value", "")
    return fields


def find_date_dropdowns(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    """Locate month and year <select> element names on PIB listing pages."""
    month_name = None
    year_name = None
    for sel in soup.find_all("select"):
        name = sel.get("name") or sel.get("id") or ""
        lower = name.lower()
        if "month" in lower and not month_name:
            month_name = sel.get("name")
        elif "year" in lower and not year_name:
            year_name = sel.get("name")
    return month_name, year_name


def discover_prids(
    session: requests.Session,
    max_releases: int,
    months_back: int,
    delay: float,
) -> list[str]:
    """Discover MoD PRIDs from the PIB listing page and recent month archives."""
    logger.info("Fetching PIB MoD listing page: %s", PIB_LISTING_URL)
    resp = session.get(PIB_LISTING_URL, timeout=25)
    resp.raise_for_status()

    all_prids: list[str] = []
    seen: set[str] = set()

    def _add_prids(prid_list: list[str]) -> int:
        added = 0
        for p in prid_list:
            if p not in seen:
                seen.add(p)
                all_prids.append(p)
                added += 1
        return added

    initial_prids = extract_prids_from_html(resp.text)
    _add_prids(initial_prids)
    logger.info("Initial listing yielded %d PRIDs.", len(all_prids))

    if len(all_prids) >= max_releases or months_back <= 0:
        return all_prids[:max_releases]

    soup = BeautifulSoup(resp.text, "lxml")
    month_field, year_field = find_date_dropdowns(soup)
    if not (month_field and year_field):
        logger.info("No ASP.NET month/year dropdowns detected; using initial PRIDs.")
        return all_prids[:max_releases]

    now = datetime.now()
    cur_year, cur_month = now.year, now.month
    hidden_fields = extract_aspnet_fields(soup)

    for offset in range(1, months_back + 1):
        if len(all_prids) >= max_releases:
            break
        m = cur_month - offset
        y = cur_year
        while m <= 0:
            m += 12
            y -= 1

        payload = dict(hidden_fields)
        payload[month_field] = str(m)
        payload[year_field] = str(y)
        payload["__EVENTTARGET"] = month_field
        payload["__EVENTARGUMENT"] = ""

        time.sleep(delay + random.uniform(0.1, 0.4))
        try:
            post_resp = session.post(PIB_LISTING_URL, data=payload, timeout=25)
            post_resp.raise_for_status()
            page_soup = BeautifulSoup(post_resp.text, "lxml")
            new_hidden = extract_aspnet_fields(page_soup)
            if new_hidden:
                hidden_fields = new_hidden
            month_prids = extract_prids_from_html(post_resp.text)
            added = _add_prids(month_prids)
            logger.info(
                "Archive %04d-%02d: +%d new PRIDs (total %d).",
                y,
                m,
                added,
                len(all_prids),
            )
        except requests.RequestException as exc:
            logger.warning("Archive %04d-%02d request failed: %s", y, m, exc)

    return all_prids[:max_releases]


def clean_release_html(html: str, prid: str) -> dict[str, Any] | None:
    """Parse title, release date, and clean prose text from a PIB HTML page."""
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    # Title extraction (PIB uses h2/h3 or div.ReleaseTitle / #Titleh2)
    title = ""
    for selector in [
        "#Titleh2",
        "h2.ReleaseTitle",
        ".innner-page-main-about-us-content-right-part h2",
        "h2",
        "h3",
    ]:
        el = soup.select_one(selector)
        if el and el.get_text(strip=True):
            title = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if "ministry of defence" not in title.lower() or len(title) > 25:
                break

    # Date extraction
    release_date = ""
    for selector in [
        ".ReleaseDateSubHeaddateTime",
        "#ReleaseDate",
        ".ReleaseDate",
    ]:
        el = soup.select_one(selector)
        if el and el.get_text(strip=True):
            release_date = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            break

    # Body container extraction
    body_container = None
    for selector in [
        "#PdfContent",
        ".innner-page-main-about-us-content-right-part",
        "#content",
        "div.content-area",
        "body",
    ]:
        candidate = soup.select_one(selector)
        if candidate and len(candidate.get_text(strip=True)) > 150:
            body_container = candidate
            break

    if body_container is None:
        return None

    paragraphs: list[str] = []
    for block in body_container.find_all(["p", "li"]):
        text = re.sub(r"\s+", " ", block.get_text(" ", strip=True)).strip()
        if not text:
            continue
        if PIB_BOILERPLATE_REGEX.match(text):
            continue
        if title and text == title:
            continue
        if release_date and text == release_date:
            continue
        paragraphs.append(text)

    # Fallback if release uses <div> / <br> instead of <p>
    if len(" ".join(paragraphs).split()) < 60:
        raw_text = body_container.get_text("\n", strip=True)
        paragraphs = []
        for line in raw_text.splitlines():
            clean_line = re.sub(r"\s+", " ", line).strip()
            if (
                clean_line
                and not PIB_BOILERPLATE_REGEX.match(clean_line)
                and clean_line != title
                and clean_line != release_date
            ):
                paragraphs.append(clean_line)

    full_text = "\n\n".join(paragraphs).strip()
    if not full_text:
        return None

    word_count = len(full_text.split())
    return {
        "prid": str(prid),
        "source_id": "SRC-03",
        "source_name": "PIB Ministry of Defence",
        "url": PIB_RELEASE_CANONICAL.format(prid=prid),
        "title": title or f"PIB MoD Release {prid}",
        "release_date": release_date,
        "text": full_text,
        "word_count": word_count,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def fetch_single_release(
    session: requests.Session, prid: str
) -> dict[str, Any] | None:
    """Fetch a single PIB release (prefers clean Iframe page, falls back to canonical)."""
    for template in (PIB_RELEASE_IFRAME, PIB_RELEASE_CANONICAL):
        url = urljoin("https://pib.gov.in/", template.format(prid=prid))
        try:
            resp = session.get(url, timeout=25)
            if resp.status_code == 200 and len(resp.text) > 500:
                parsed = clean_release_html(resp.text, prid)
                if parsed and parsed["word_count"] >= 30:
                    return parsed
        except requests.RequestException:
            continue
    return None


def load_existing_prids(jsonl_path: Path) -> set[str]:
    """Load already-fetched PRIDs so runs are safely resumable."""
    existing: set[str] = set()
    if not jsonl_path.exists():
        return existing
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "prid" in rec:
                    existing.add(str(rec["prid"]))
            except json.JSONDecodeError:
                continue
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect public unclassified PIB MoD press releases."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/pib_mod"),
        help="Output directory for JSONL and provenance manifest.",
    )
    parser.add_argument(
        "--max-releases",
        type=int,
        default=150,
        help="Maximum number of PRIDs to collect.",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=12,
        help="Number of past months to scan if listing has date dropdowns.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=100,
        help="Minimum word count to retain a press release.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Polite delay in seconds between HTTP requests.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "pib_mod_releases.jsonl"
    manifest_path = args.out_dir / "fetch_manifest.json"

    existing_prids = load_existing_prids(jsonl_path)
    if existing_prids:
        logger.info("Found %d existing PRIDs in %s; will resume.", len(existing_prids), jsonl_path)

    session = build_session()
    prids = discover_prids(
        session=session,
        max_releases=args.max_releases,
        months_back=args.months,
        delay=args.delay,
    )

    if not prids:
        logger.error("No PRIDs discovered from %s. Check network or HTML structure.", PIB_LISTING_URL)
        return

    saved_count = 0
    skipped_existing = 0
    skipped_short = 0
    excluded_safety: list[dict[str, str]] = []
    failed_prids: list[str] = []
    manifest_records: list[dict[str, Any]] = []

    with jsonl_path.open("a", encoding="utf-8") as out_fh:
        for prid in tqdm(prids, desc="Fetching PIB MoD releases"):
            if str(prid) in existing_prids:
                skipped_existing += 1
                continue

            time.sleep(args.delay + random.uniform(0.05, 0.35))
            record = fetch_single_release(session, str(prid))
            if record is None:
                failed_prids.append(str(prid))
                continue

            # Safety hygiene screening
            safety_match = EXCLUDED_SAFETY_REGEX.search(
                f"{record['title']}\n{record['text']}"
            )
            if safety_match:
                excluded_safety.append(
                    {
                        "prid": str(prid),
                        "url": record["url"],
                        "reason": f"Matched excluded pattern: {safety_match.group(0)}",
                    }
                )
                continue

            if record["word_count"] < args.min_words:
                skipped_short += 1
                continue

            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved_count += 1
            manifest_records.append(
                {
                    "prid": record["prid"],
                    "url": record["url"],
                    "title": record["title"],
                    "release_date": record["release_date"],
                    "word_count": record["word_count"],
                    "fetched_at_utc": record["fetched_at_utc"],
                }
            )

    manifest = {
        "source_url": PIB_LISTING_URL,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_prids_discovered": len(prids),
        "new_releases_saved": saved_count,
        "skipped_existing": skipped_existing,
        "skipped_below_min_words": skipped_short,
        "excluded_safety_count": len(excluded_safety),
        "excluded_safety_details": excluded_safety,
        "failed_prids": failed_prids,
        "newly_fetched_records": manifest_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Done! Saved %d new releases (%d skipped existing, %d short, %d safety-excluded, %d failed).",
        saved_count,
        skipped_existing,
        skipped_short,
        len(excluded_safety),
        len(failed_prids),
    )
    logger.info("Output JSONL: %s", jsonl_path)
    logger.info("Provenance manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
