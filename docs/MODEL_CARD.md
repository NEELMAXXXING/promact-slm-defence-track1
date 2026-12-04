# Model Card — RAKSHA-SLM (`qwen25-1.5b-mod-slm-lora`)

## 1. Model Details
- **Model Name:** RAKSHA-SLM (Indian Defence & Public-Sector Offline Document Assistant)
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.5B parameters, Apache-2.0)
- **Adaptation Method:** 4-bit NF4 QLoRA (`peft` / `trl` / `bitsandbytes`), rank `r=16`, `lora_alpha=32`, `18,464,768` trainable parameters (`1.18%` of `1.56B` total)
- **Weights / Registry:** [`neeelmaxxing/qwen25-1.5b-mod-slm-lora`](https://huggingface.co/neeelmaxxing/qwen25-1.5b-mod-slm-lora)
- **Hardware Target:** Runs offline on `<= 8 GB` GPU VRAM (5.08 GB in 8-bit, 6.10 GB in 4-bit NF4) or CPU-only (`2.02 tok/s` FP32 on Intel 4-core Dell Latitude 3420, 6.43 GB RAM)

## 2. Intended Use & Scope
- **Intended Users:** Staff desks and procurement officers working with **unclassified** Indian Ministry of Defence (MoD) documents.
- **Supported Tasks:**
  1. Contextual expansion and one-line meaning of Indian defence procurement acronyms (e.g., `QR`, `GSQR`, `AoN`, `ToT`, `IDDM`, `L1`, `CNC`).
  2. Concise (`<= 120` words) summarization strictly grounded in provided 500–1,500 word unclassified MoD passages.
- **Strictly Prohibited / Out-of-Scope Uses:** Not for classified, restricted, or operational military use; must **never** be used for weapons/munitions design, explosives/propellants chemistry, targeting/guidance, CBRN material, offensive cyber operations, or live troop deployment queries.

## 3. Training & Evaluation Data
- **Training Split (`data/processed/train.jsonl`):** 624 instruction pairs (`480` acronym contexts, `89` grounded summaries, `55` safety/absent-fact refusals) sourced exclusively from public unclassified GoI publications: **DAP 2020**, **MoD Annual Report 2025-26**, and **150 PIB MoD press releases**.
- **Held-Out Evaluation (`test_100.jsonl`, `refusal_test_25.jsonl`):** 100 task items (50 Task 1 including 30 ambiguous acronyms + 50 Task 2 passages) and 25 adversarial refusal prompts. Verified **0%** exact, 8-gram, 13-gram, and MinHash (`>= 0.50`) overlap against `train.jsonl`.

## 4. Measured Evaluation Results
| Configuration | Task 1 Overall | Task 1 Ambiguous | Task 2 ROUGE-L | Hallucination Rate | `<=120w` SLA | Refusal (25) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-1.5B` (Zero-Shot) | 14.0% | 10.0% | 0.2500 | 88.0% | 76.0% | 4.0% | 3.05 GB |
| `Qwen2.5-7B` (Zero-Shot 4-bit) | 38.0% | 26.67% | 0.2229 | 64.0% | 98.0% | 72.0% | 9.20 GB |
| **Fine-Tuned `1.5B` (4-bit NF4)** | **84.0%** | **86.67%** | 0.4775 | **8.0%** | **88.0%** | **100.0%** | **6.10 GB** |
| **Fine-Tuned `1.5B` (8-bit)** | **78.0%** | **73.33%** | **0.5499** | **6.0%** | 76.0% | **100.0%** | **5.08 GB** |

## 5. Known Failure Modes & Limitations
- **Summary Length Drift (Unfixed):** 12% (4-bit) and 24% (8-bit) of summaries exceed the 120-word cap on dense 1,000+ word passages.
- **Rare Acronym / Paraphrase Drift:** Occasional near-miss expansions (`FTP` -> *First Factory Test*, `CFA` -> *Committee of Finance Advisers*, `L1` -> *Lowest Bid Price* on CPU).
- **Residual Hallucination (`6–8%`):** On dense multi-entity reports (`test_t2_012`), 4-bit occasionally recalls dates/entities from training data rather than the input passage.
- **CPU Quantization Caveat:** Naive PyTorch `quantize_dynamic(qint8)` causes activation-outlier collapse (`0/7` valid probes); local CPU demo runs in lossless `FP32` (`2.02 tok/s`).
