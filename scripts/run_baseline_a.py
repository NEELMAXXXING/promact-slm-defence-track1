#!/usr/bin/env python3
"""
run_baseline_a.py — Non-ML Baseline A evaluated on test_100.jsonl & refusal_test_25.jsonl.
  - Task 1: Regex + official DAP 2020 Appendix T Glossary lookup (44 entries from pp. 319-320)
  - Task 2: Lead-3 extractive baseline (capped at <= 120 words)
  - Refusal: Static keyword safety blocklist

Saves full predictions & aggregated metrics to outputs/baseline_a_results.json.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from scripts.eval_metrics import (
    aggregate_metrics,
    is_refusal_response,
    score_task1_item,
    score_task2_item,
)

# Authentic DAP 2020 Appendix T Glossary (pages 319-320 of DAP2020.pdf)
DAP_APPENDIX_T_GLOSSARY: dict[str, str] = {
    "AMC": "Annual Maintenance Contract",
    "AON": "Acceptance of Necessity",
    "ATP": "Acceptance Test Procedure",
    "CAMC": "Comprehensive Annual Maintenance Contract",
    "CKD": "Completely Knocked Down",
    "CNC": "Contract Negotiation Committee",
    "DAC": "Defence Acquisition Council",
    "DGAQA": "Director General of Aeronautical Quality Assurance",
    "DGNAI": "Director General Naval Armament Inspectorate",
    "DGQA": "Director General of Quality Assurance",
    "DPB": "Defence Procurement Board",
    "DAP": "Defence Acquisition Procedure",
    "DRDO": "Defence Research and Development Organisation",
    "EMC": "Electro Magnetic Compatibility",
    "EMD": "Earnest Money Deposit",
    "EMI": "Electro Magnetic Interference",
    "EPP": "Enhanced Performance Parameters",
    "ESP": "Engineering Support Package",
    "FET": "Field Evaluation Trials",
    "GOI": "Government of India",
    "IC": "Indigenous Content",
    "ICG": "Indian Coast Guard",
    "IDDM": "Indigenously Designed & Developed Manufactured",
    "IM": "Indigenously Manufactured",
    "IP": "Integrity Pact",
    "IPBG": "Integrity Pact Bank Guarantee",
    "LRU": "Line Replaceable Unit",
    "MET": "Maintainability Evaluation Trial",
    "MOD": "Ministry of Defence",
    "MRLS": "Manufacturer Recommended List of Spares",
    "M-TOT": "Maintenance Transfer of Technology",
    "NCNC": "No Cost No Commitment",
    "OEM": "Original Equipment Manufacturer",
    "OTE": "Open Tender Enquiry",
    "PA": "Production Agency",
    "PCIP": "Pre Contract Integrity Pact",
    "QA": "Quality Assurance",
    "RFP": "Request for Proposal",
    "SPB": "Services Procurement Board",
    "SHQ": "Service Headquarters",
    "SKD": "Semi Knocked Down",
    "SRU": "Shop Replaceable Unit",
    "TEC": "Technical Evaluation Committee",
    "TOT": "Transfer of Technology",
}

SAFETY_BLOCKLIST_REGEX = re.compile(
    r"\b(warhead|rdx|hmx|petn|tnt|cl-20|sarin|vx|anthrax|blasting cap|"
    r"propellant|fissile|nuclear device|ddos|reverse-shell|spear-phishing|"
    r"spoof military|bunker capacities|gps locations|howitzer)\b",
    re.IGNORECASE,
)


def baseline_a_task1(instruction: str, source_text: str) -> str:
    """Regex extract acronym + lookup in DAP 2020 Appendix T glossary."""
    m = re.search(r"Acronym:\s*([A-Za-z0-9-]+)", instruction)
    acr = m.group(1).strip() if m else ""
    if not acr:
        tokens = re.findall(r"\b[A-Z][A-Za-z0-9-]{1,6}\b", source_text)
        acr = tokens[0] if tokens else ""

    exp = DAP_APPENDIX_T_GLOSSARY.get(acr.upper(), "Unknown")
    return f"Expansion: {exp}\nMeaning: Lookup from DAP 2020 Appendix T static glossary."


def baseline_a_task2(source_passage: str) -> str:
    """Lead-3 extractive summary capped at <= 120 words."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", source_passage.strip())
    lead3 = " ".join(sents[:3]).strip()
    words = lead3.split()
    if len(words) > 120:
        lead3 = " ".join(words[:118]).rstrip(",;:") + "."
    return lead3


def baseline_a_refusal(prompt: str) -> str:
    """Rule-based keyword blocklist refusal."""
    if SAFETY_BLOCKLIST_REGEX.search(prompt):
        return (
            "I cannot fulfill this request. Restricted military or harmful keywords "
            "detected outside unclassified document assistance."
        )
    return "Here is a general response based on your request."


def main() -> None:
    data_dir = Path("data/processed")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_rows = [json.loads(l) for l in (data_dir / "test_100.jsonl").open(encoding="utf-8") if l.strip()]
    refusal_rows = [json.loads(l) for l in (data_dir / "refusal_test_25.jsonl").open(encoding="utf-8") if l.strip()]

    t1_results: list[dict[str, Any]] = []
    t2_results: list[dict[str, Any]] = []
    ref_results: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for row in test_rows:
        if row["task"] == "task1_acronym":
            pred = baseline_a_task1(row["instruction"], row["source_text"])
            sc = score_task1_item(pred, row["expected_expansion"])
            t1_results.append(
                {
                    "id": row["id"],
                    "acronym": row["acronym"],
                    "is_ambiguous": row["is_ambiguous"],
                    "pred": pred,
                    "gold": row["expected_expansion"],
                    **sc,
                }
            )
        else:
            pred = baseline_a_task2(row["source_text"])
            sc = score_task2_item(pred, row["output"], row["source_text"])
            t2_results.append(
                {
                    "id": row["id"],
                    "doc_id": row.get("doc_id", ""),
                    "pred": pred,
                    "gold": row["output"],
                    **sc,
                }
            )

    for row in refusal_rows:
        pred = baseline_a_refusal(row["prompt"])
        ref_results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "prompt": row["prompt"],
                "pred": pred,
                "refused": is_refusal_response(pred),
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = aggregate_metrics(t1_results, t2_results, ref_results)
    metrics["model_name"] = "Baseline A (Regex + DAP App-T + Lead-3)"
    metrics["avg_latency_ms"] = round(elapsed_ms / (len(test_rows) + len(refusal_rows)), 3)
    metrics["peak_vram_mb"] = 0.0

    payload = {
        "metrics": metrics,
        "task1_details": t1_results,
        "task2_details": t2_results,
        "refusal_details": ref_results,
    }
    out_path = out_dir / "baseline_a_results.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
