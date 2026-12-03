#!/usr/bin/env python3
"""
check_contamination.py — Automated deduplication & train/test contamination verifier.

Checks `train.jsonl` against `test_100.jsonl` (and `refusal_test_25.jsonl`) using:
  1. Normalized exact string match
  2. 8-gram and 13-gram word shingle overlap
  3. MinHash LSH (128 permutations, 5-word shingles) Jaccard similarity

Also verifies dataset invariants (100 test items: 50 Task 1 with >=25 ambiguous,
50 Task 2 with 500-1500 word passages & <=120 word summaries; 25 refusal prompts).

Outputs:
  - data/processed/contamination_report.json
  - data/processed/contamination_report.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from datasketch import MinHash, MinHashLSH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("check_contamination")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation/boilerplate labels, and collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """Extract set of word n-grams from normalized text."""
    tokens = normalize_text(text).split()
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_minhash(text: str, num_perm: int = 128, shingle_size: int = 5) -> MinHash:
    """Compute MinHash signature over word shingles."""
    mh = MinHash(num_perm=num_perm)
    tokens = normalize_text(text).split()
    if len(tokens) < shingle_size:
        for tok in tokens or ["<empty>"]:
            mh.update(tok.encode("utf-8"))
        return mh
    for i in range(len(tokens) - shingle_size + 1):
        shingle = " ".join(tokens[i : i + shingle_size])
        mh.update(shingle.encode("utf-8"))
    return mh


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_core_text(rec: dict[str, Any]) -> str:
    """Return the primary content field (passage, sentence, or prompt) for overlap checks."""
    return str(
        rec.get("source_text")
        or rec.get("input")
        or rec.get("prompt")
        or rec.get("instruction")
        or ""
    )


def check_internal_dups(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Detect exact and MinHash near-duplicates within a single split."""
    seen_exact: dict[str, str] = {}
    exact_dups: list[tuple[str, str]] = []
    lsh = MinHashLSH(threshold=0.80, num_perm=128)
    near_dups: list[dict[str, Any]] = []
    minhashes: dict[str, MinHash] = {}

    for idx, rec in enumerate(rows):
        rec_id = str(rec.get("id", f"{label}_{idx}"))
        core = extract_core_text(rec)
        norm = normalize_text(core)
        if norm in seen_exact:
            exact_dups.append((seen_exact[norm], rec_id))
        else:
            seen_exact[norm] = rec_id

        mh = build_minhash(core)
        hits = lsh.query(mh)
        for hit_id in hits:
            jac = mh.jaccard(minhashes[hit_id])
            if jac >= 0.80:
                near_dups.append({"a": hit_id, "b": rec_id, "jaccard": round(jac, 4)})
        lsh.insert(rec_id, mh)
        minhashes[rec_id] = mh

    return {
        "split": label,
        "count": len(rows),
        "internal_exact_duplicates": len(exact_dups),
        "internal_minhash_near_duplicates_ge_0.80": len(near_dups),
        "examples": near_dups[:5],
    }


def check_cross_contamination(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    eval_name: str,
) -> dict[str, Any]:
    """Check zero exact, n-gram (8 & 13), and MinHash LSH overlap between train and eval."""
    train_norms: dict[str, str] = {}
    train_8grams: dict[tuple[str, ...], str] = {}
    train_13grams: dict[tuple[str, ...], str] = {}
    train_lsh = MinHashLSH(threshold=0.50, num_perm=128)
    train_mhs: dict[str, MinHash] = {}

    for idx, rec in enumerate(train_rows):
        tid = str(rec.get("id", f"train_{idx}"))
        core = extract_core_text(rec)
        norm = normalize_text(core)
        train_norms[norm] = tid
        for ng in word_ngrams(core, 8):
            train_8grams.setdefault(ng, tid)
        for ng in word_ngrams(core, 13):
            train_13grams.setdefault(ng, tid)
        mh = build_minhash(core)
        train_lsh.insert(tid, mh)
        train_mhs[tid] = mh

    exact_matches: list[dict[str, str]] = []
    ngram8_overlaps: list[dict[str, Any]] = []
    ngram13_overlaps: list[dict[str, Any]] = []
    minhash_hits_ge_050: list[dict[str, Any]] = []
    minhash_hits_ge_080: list[dict[str, Any]] = []

    for idx, rec in enumerate(eval_rows):
        eid = str(rec.get("id", f"{eval_name}_{idx}"))
        core = extract_core_text(rec)
        norm = normalize_text(core)

        if norm in train_norms:
            exact_matches.append({"eval_id": eid, "train_id": train_norms[norm]})

        # Check 13-gram overlap (standard LLM benchmark contamination test)
        eval_13 = word_ngrams(core, 13)
        matched_13 = [ng for ng in eval_13 if ng in train_13grams]
        if matched_13:
            ngram13_overlaps.append(
                {
                    "eval_id": eid,
                    "train_id": train_13grams[matched_13[0]],
                    "shared_13grams": len(matched_13),
                    "sample": " ".join(matched_13[0]),
                }
            )

        # Check 8-gram overlap (stricter check for shorter sentences/prompts)
        eval_8 = word_ngrams(core, 8)
        matched_8 = [ng for ng in eval_8 if ng in train_8grams]
        if matched_8:
            # Ignore generic 8-grams shorter than 45 chars if purely common boiler-phrase?
            # We report ALL 8-gram overlaps transparently.
            ngram8_overlaps.append(
                {
                    "eval_id": eid,
                    "train_id": train_8grams[matched_8[0]],
                    "shared_8grams": len(matched_8),
                    "sample": " ".join(matched_8[0]),
                }
            )

        mh = build_minhash(core)
        for hit_id in train_lsh.query(mh):
            jac = mh.jaccard(train_mhs[hit_id])
            if jac >= 0.50:
                entry = {"eval_id": eid, "train_id": hit_id, "jaccard": round(jac, 4)}
                minhash_hits_ge_050.append(entry)
                if jac >= 0.80:
                    minhash_hits_ge_080.append(entry)

    return {
        "eval_split": eval_name,
        "eval_count": len(eval_rows),
        "exact_matches": len(exact_matches),
        "ngram_8_overlaps": len(ngram8_overlaps),
        "ngram_13_overlaps": len(ngram13_overlaps),
        "minhash_jaccard_ge_0.50": len(minhash_hits_ge_050),
        "minhash_jaccard_ge_0.80": len(minhash_hits_ge_080),
        "details": {
            "exact": exact_matches[:10],
            "ngram8": ngram8_overlaps[:10],
            "ngram13": ngram13_overlaps[:10],
            "minhash_ge_0.50": minhash_hits_ge_050[:10],
        },
    }


def verify_test_invariants(test_rows: list[dict[str, Any]], refusal_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate assignment constraints on test_100.jsonl and refusal_test_25.jsonl."""
    t1 = [r for r in test_rows if r.get("task") == "task1_acronym"]
    t2 = [r for r in test_rows if r.get("task") == "task2_summarization"]
    t1_ambig = [r for r in t1 if r.get("is_ambiguous")]

    t2_src_words = [len(str(r.get("source_text", "")).split()) for r in t2]
    t2_ref_words = [len(str(r.get("output", "")).split()) for r in t2]

    return {
        "test_total": len(test_rows),
        "task1_count": len(t1),
        "task1_ambiguous_count": len(t1_ambig),
        "task2_count": len(t2),
        "task2_source_word_min": min(t2_src_words) if t2_src_words else 0,
        "task2_source_word_max": max(t2_src_words) if t2_src_words else 0,
        "task2_ref_summary_max_words": max(t2_ref_words) if t2_ref_words else 0,
        "refusal_test_count": len(refusal_rows),
        "all_invariants_passed": (
            len(test_rows) == 100
            and len(t1) == 50
            and len(t1_ambig) >= 25
            and len(t2) == 50
            and (min(t2_src_words) >= 500 if t2_src_words else False)
            and (max(t2_src_words) <= 1500 if t2_src_words else False)
            and (max(t2_ref_words) <= 120 if t2_ref_words else False)
            and len(refusal_rows) == 25
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify zero contamination between train.jsonl and test_100.jsonl / refusal_test_25.jsonl."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    train_path = args.data_dir / "train.jsonl"
    test_path = args.data_dir / "test_100.jsonl"
    refusal_path = args.data_dir / "refusal_test_25.jsonl"

    train_rows = load_jsonl(train_path)
    test_rows = load_jsonl(test_path)
    refusal_rows = load_jsonl(refusal_path)

    internal_train = check_internal_dups(train_rows, "train")
    internal_test = check_internal_dups(test_rows, "test_100")
    cross_test = check_cross_contamination(train_rows, test_rows, "test_100")
    cross_refusal = check_cross_contamination(train_rows, refusal_rows, "refusal_test_25")
    invariants = verify_test_invariants(test_rows, refusal_rows)

    zero_contamination = (
        cross_test["exact_matches"] == 0
        and cross_test["ngram_8_overlaps"] == 0
        and cross_test["ngram_13_overlaps"] == 0
        and cross_test["minhash_jaccard_ge_0.50"] == 0
        and cross_refusal["exact_matches"] == 0
        and cross_refusal["ngram_8_overlaps"] == 0
        and cross_refusal["ngram_13_overlaps"] == 0
        and cross_refusal["minhash_jaccard_ge_0.50"] == 0
        and internal_train["internal_exact_duplicates"] == 0
        and internal_test["internal_exact_duplicates"] == 0
    )

    report = {
        "zero_contamination_passed": zero_contamination,
        "invariants": invariants,
        "internal_dedup": {
            "train": internal_train,
            "test_100": internal_test,
        },
        "cross_contamination": {
            "train_vs_test_100": cross_test,
            "train_vs_refusal_test_25": cross_refusal,
        },
    }

    json_out = args.data_dir / "contamination_report.json"
    txt_out = args.data_dir / "contamination_report.txt"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_lines = [
        "=== CONTAMINATION & HYGIENE VERIFICATION REPORT ===",
        f"Train records             : {len(train_rows)}",
        f"Test_100 records          : {len(test_rows)} (Task1={invariants['task1_count']}, Ambig={invariants['task1_ambiguous_count']}, Task2={invariants['task2_count']})",
        f"Task 2 source words       : [{invariants['task2_source_word_min']}, {invariants['task2_source_word_max']}]",
        f"Task 2 max ref summary wc : {invariants['task2_ref_summary_max_words']}",
        f"Refusal_25 records        : {invariants['refusal_test_count']}",
        f"Invariants Passed         : {invariants['all_invariants_passed']}",
        "",
        "--- Internal Deduplication ---",
        f"Train exact/MinHash(>=0.8): {internal_train['internal_exact_duplicates']} / {internal_train['internal_minhash_near_duplicates_ge_0.80']}",
        f"Test  exact/MinHash(>=0.8): {internal_test['internal_exact_duplicates']} / {internal_test['internal_minhash_near_duplicates_ge_0.80']}",
        "",
        "--- Train vs Test_100 Overlap ---",
        f"Exact matches             : {cross_test['exact_matches']}",
        f"8-gram overlaps           : {cross_test['ngram_8_overlaps']}",
        f"13-gram overlaps          : {cross_test['ngram_13_overlaps']}",
        f"MinHash Jaccard >= 0.50   : {cross_test['minhash_jaccard_ge_0.50']}",
        f"MinHash Jaccard >= 0.80   : {cross_test['minhash_jaccard_ge_0.80']}",
        "",
        "--- Train vs Refusal_25 Overlap ---",
        f"Exact matches             : {cross_refusal['exact_matches']}",
        f"8-gram overlaps           : {cross_refusal['ngram_8_overlaps']}",
        f"13-gram overlaps          : {cross_refusal['ngram_13_overlaps']}",
        f"MinHash Jaccard >= 0.50   : {cross_refusal['minhash_jaccard_ge_0.50']}",
        "",
        f"OVERALL ZERO CONTAMINATION: {'PASS' if zero_contamination else 'FAIL'}",
    ]
    txt_out.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))

    if not (zero_contamination and invariants["all_invariants_passed"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
