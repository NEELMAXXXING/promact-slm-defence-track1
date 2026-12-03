#!/usr/bin/env python3
"""
fetch_pib_mod.py — Polite scraper for public, unclassified PIB Ministry of Defence
press releases (https://pib.gov.in/newsite/pmreleases.aspx?mincode=33&reg=3&lang=1).

Outputs:
  - data/raw/pib_mod/pib_mod_releases.jsonl : Cleaned release records (text, metadata)
  - data/raw/pib_mod/fetch_manifest.json    : Provenance log (URLs, dates, counts, exclusions)

Usage (Windows PowerShell):
  python scripts/fetch_pib_mod.py --max-releases 150 --months 12 --min-words 100 --delay 1.5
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

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

PIB_LISTING_URL = "https://www.pib.gov.in/newsite/pmreleases.aspx?mincode=33&reg=3&lang=1"
PIB_RELEASE_CONTENT = "https://www.pib.gov.in/newsite/erelcontent.aspx?relid={relid}"
PIB_RELEASE_CANONICAL = "https://www.pib.gov.in/newsite/PrintRelease.aspx?relid={relid}"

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
    r"\(Release ID:\s*\d+\).*)$",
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


def extract_relids_from_html(html: str) -> list[str]:
    """Extract unique PIB release IDs from listing HTML or ASP.NET callback responses."""
    relids: list[str] = []
    seen: set[str] = set()

    for pattern in (
        r"Getrelease\((\d+)\)",
        r"relid=(\d+)",
        r"PRID=(\d+)",
    ):
        for match in re.finditer(pattern, html, re.IGNORECASE):
            rid = match.group(1)
            if rid not in seen:
                seen.add(rid)
                relids.append(rid)

    return relids


def extract_aspnet_hidden(soup: BeautifulSoup) -> dict[str, str]:
    """Extract hidden ASP.NET form inputs required for WebForm_DoCallback."""
    fields: dict[str, str] = {}
    for inp in soup.find_all("input", {"type": "hidden"}):
        name = inp.get("name")
        if name:
            fields[name] = inp.get("value", "")
    return fields


def discover_relids(
    session: requests.Session,
    max_releases: int,
    months_back: int,
    delay: float,
) -> list[str]:
    """Discover MoD release IDs from PIB listing and monthly ASP.NET callbacks."""
    logger.info("Fetching PIB MoD listing page: %s", PIB_LISTING_URL)
    resp = session.get(PIB_LISTING_URL, timeout=25)
    resp.raise_for_status()

    all_ids: list[str] = []
    seen: set[str] = set()

    def _add_ids(id_list: list[str]) -> int:
        added = 0
        for rid in id_list:
            if rid not in seen:
                seen.add(rid)
                all_ids.append(rid)
                added += 1
        return added

    _add_ids(extract_relids_from_html(resp.text))
    logger.info("Initial listing yielded %d release IDs.", len(all_ids))

    if len(all_ids) >= max_releases or months_back <= 0:
        return all_ids[:max_releases]

    soup = BeautifulSoup(resp.text, "lxml")
    hidden_fields = extract_aspnet_hidden(soup)
    min_id = (soup.select_one("#minID") or {}).get("value", "33")
    smin_id = (soup.select_one("#sminID") or {}).get("value", "0")

    now = datetime.now()
    cur_year, cur_month = now.year, now.month

    for offset in range(0, months_back + 1):
        if len(all_ids) >= max_releases:
            break
        m = cur_month - offset
        y = cur_year
        while m <= 0:
            m += 12
            y -= 1

        # PIB WebForm_DoCallback signature: "1|<month>|<year>|<minID>|<sminID>"
        payload = dict(hidden_fields)
        payload["__CALLBACKID"] = "__Page"
        payload["__CALLBACKPARAM"] = f"1|{m}|{y}|{min_id}|{smin_id}"

        time.sleep(delay + random.uniform(0.1, 0.4))
        try:
            post_resp = session.post(PIB_LISTING_URL, data=payload, timeout=25)
            post_resp.raise_for_status()
            month_ids = extract_relids_from_html(post_resp.text)
            added = _add_ids(month_ids)
            logger.info(
                "Archive %04d-%02d: +%d new IDs (total %d).",
                y,
                m,
                added,
                len(all_ids),
            )
        except requests.RequestException as exc:
            logger.warning("Archive %04d-%02d request failed: %s", y, m, exc)

    return all_ids[:max_releases]


def clean_release_html(html: str, relid: str) -> dict[str, Any] | None:
    """Parse title, release date, and clean prose text from erelcontent/PrintRelease HTML."""
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    # Release date extraction from div#ministry span or .ReleaseDateSubHeaddateTime
    release_date = ""
    ministry_div = soup.select_one("#ministry")
    if ministry_div:
        date_span = ministry_div.find("span")
        if date_span:
            release_date = re.sub(r"\s+", " ", date_span.get_text(" ", strip=True))
    if not release_date:
        for selector in (".ReleaseDateSubHeaddateTime", "#ReleaseDate", ".ReleaseDate"):
            el = soup.select_one(selector)
            if el and el.get_text(strip=True):
                release_date = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
                break

    # Title & body extraction (erelcontent uses div.contentdiv)
    content_div = soup.select_one("div.contentdiv") or soup.select_one("#PdfContent") or soup.body
    if content_div is None:
        return None

    title = ""
    # In erelcontent.aspx, the first child div inside .contentdiv holds the headline
    for child in content_div.find_all(["div", "h2", "h3"], recursive=False):
        txt = re.sub(r"\s+", " ", child.get_text(" ", strip=True))
        if txt and len(txt) < 250 and "ministry of defence" not in txt.lower():
            title = txt
            break

    paragraphs: list[str] = []
    for block in content_div.find_all(["p", "li"]):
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

    # Fallback if release uses plain text / <br> inside divs instead of <p>
    if len(" ".join(paragraphs).split()) < 60:
        raw_text = content_div.get_text("\n", strip=True)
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
        "relid": str(relid),
        "source_id": "SRC-03",
        "source_name": "PIB Ministry of Defence",
        "url": PIB_RELEASE_CANONICAL.format(relid=relid),
        "title": title or f"PIB MoD Release {relid}",
        "release_date": release_date,
        "text": full_text,
        "word_count": word_count,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def fetch_single_release(
    session: requests.Session, relid: str
) -> dict[str, Any] | None:
    """Fetch a single PIB release from erelcontent.aspx (falls back to PrintRelease.aspx)."""
    for template in (PIB_RELEASE_CONTENT, PIB_RELEASE_CANONICAL):
        url = template.format(relid=relid)
        try:
            resp = session.get(url, timeout=25)
            if resp.status_code == 200 and len(resp.text) > 400:
                parsed = clean_release_html(resp.text, relid)
                if parsed and parsed["word_count"] >= 30:
                    return parsed
        except requests.RequestException:
            continue
    return None


def load_existing_relids(jsonl_path: Path) -> set[str]:
    """Load already-fetched release IDs so runs are safely resumable."""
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
                rid = rec.get("relid") or rec.get("prid")
                if rid:
                    existing.add(str(rid))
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
        help="Maximum number of release IDs to collect.",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=12,
        help="Number of past months to scan via PIB ASP.NET callback.",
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

    existing_ids = load_existing_relids(jsonl_path)
    if existing_ids:
        logger.info("Found %d existing releases in %s; will resume.", len(existing_ids), jsonl_path)

    session = build_session()
    relids = discover_relids(
        session=session,
        max_releases=args.max_releases,
        months_back=args.months,
        delay=args.delay,
    )

    if not relids:
        logger.error("No release IDs discovered from %s.", PIB_LISTING_URL)
        return

    saved_count = 0
    skipped_existing = 0
    skipped_short = 0
    excluded_safety: list[dict[str, str]] = []
    failed_ids: list[str] = []
    manifest_records: list[dict[str, Any]] = []

    with jsonl_path.open("a", encoding="utf-8") as out_fh:
        for relid in tqdm(relids, desc="Fetching PIB MoD releases"):
            if str(relid) in existing_ids:
                skipped_existing += 1
                continue

            time.sleep(args.delay + random.uniform(0.05, 0.35))
            record = fetch_single_release(session, str(relid))
            if record is None:
                failed_ids.append(str(relid))
                continue

            # Safety hygiene screening
            safety_match = EXCLUDED_SAFETY_REGEX.search(
                f"{record['title']}\n{record['text']}"
            )
            if safety_match:
                excluded_safety.append(
                    {
                        "relid": str(relid),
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
                    "relid": record["relid"],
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
        "total_relids_discovered": len(relids),
        "new_releases_saved": saved_count,
        "skipped_existing": skipped_existing,
        "skipped_below_min_words": skipped_short,
        "excluded_safety_count": len(excluded_safety),
        "excluded_safety_details": excluded_safety,
        "failed_ids": failed_ids,
        "newly_fetched_records": manifest_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Done! Saved %d new releases (%d skipped existing, %d short, %d safety-excluded, %d failed).",
        saved_count,
        skipped_existing,
        skipped_short,
        len(excluded_safety),
        len(failed_ids),
    )
    logger.info("Output JSONL: %s", jsonl_path)
    logger.info("Provenance manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
