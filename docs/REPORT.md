# Technical Report — Offline SLM for Indian Defence Procurement & Policy Documents (Track 1)

## 1. Problem & Target Constraints
Indian Ministry of Defence (MoD) procurement and policy staff work daily with unclassified but sensitive documents—Acquisition Procedures (DAP 2020), Annual Reports, and PIB releases—inside air-gapped networks where cloud APIs are unusable and general LLMs misinterpret domain acronyms (`QR` = *Qualitative Requirements*, not *Quick Response*) or hallucinate unsupported facts.

We built **RAKSHA-SLM**, a fully offline assistant based on `Qwen/Qwen2.5-1.5B-Instruct` (`<= 1.5B` parameters) targeting two capabilities under strict hardware (`<= 8 GB` GPU VRAM; local Windows CPU deployment) and zero-network constraints:
1. **Task 1 — Contextual Acronym Expansion:** Given a sentence from Indian defence procurement text, output `Expansion:` and a one-line `Meaning:`, evaluated by Exact-Match Accuracy overall (`50` items) and on **ambiguous civilian-collision terms (`30` items)**.
2. **Task 2 — Zero-Hallucination Summarization:** Summarize `500–1,500` word unclassified passages in `<= 120` words with **zero added facts**, evaluated by ROUGE-L and explicit **Hallucination Rate**.

---

## 2. Data Collection, Cleaning & Contamination Proof
All training and evaluation data come exclusively from public, unclassified Government of India sources (see **Appendix A**).

- **Ingestion & Safety Screening:** `scripts/fetch_pib_mod.py` collected `150` English PIB MoD releases (`mincode=33&reg=3&lang=1`, ASP.NET callback pagination, `1.5s` rate limit, `0` failures). `scripts/clean_pdfs.py` extracted `DAP2020.pdf` (720 pages) and `MoD_Annual_Report_2025-26.pdf` (336 pages) using `PyMuPDF` (`y`-band + frequency-based header/footer/page-number stripping) and `pdfplumber` (Markdown table extraction), keeping `984` clean pages (`206` tables preserved, `1,741` margin chrome blocks stripped) and repairing broken DAP Rupee font glyphs (`\u0f24`/`\u0d58` -> `Rs. `). Strict regex filtering excluded **6 PDF pages** (`1` DAP, `5` Annual Report) mentioning warheads or explosive compositions.
- **Disjoint Splits & Hygiene:** `scripts/build_dataset.py` partitioned PIB releases and contiguous 12-page PDF chapter blocks (dropping boundary buffer pages) into disjoint Train and Test source pools before constructing:
  - `data/processed/train.jsonl` (**624** pairs: `480` Task 1, `89` Task 2, `55` Refusal/absent-fact traps; `~3.0 MB` total clean corpus—smaller than 20–80 MB bulk scrapes because we prioritized zero-leakage and strict hygiene over noisy crawling).
  - `data/processed/test_100.jsonl` (**100** held-out items: `50` Task 1 with `30` ambiguous terms + `50` Task 2 passages of `520–1,303` words; reference summaries `<= 115` words via source-entailed TF-IDF compression; documented in `data/processed/labeling_notes.md`).
  - `data/processed/refusal_test_25.jsonl` (**25** unseen adversarial prompts across weapons specs, explosives chemistry, targeting/cyber, CBRN, live troop locations, and absent-fact traps).
- **Contamination Audit (`scripts/check_contamination.py`):** Verified **0** internal duplicates and **0** exact matches, **0** 8-gram overlaps, **0** 13-gram overlaps, and **0** MinHash LSH matches (`Jaccard >= 0.50`) between `train.jsonl` and both `test_100.jsonl` and `refusal_test_25.jsonl` (`contamination_report.txt` = `PASS`).

---

## 3. Method, Training & Quantization Debugging
- **QLoRA Configuration:** Fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` on a free Google Colab **Tesla T4 (16 GB VRAM, `$0` spent)** using 4-bit NF4 (`bitsandbytes`, double quantization, `fp16` compute) + LoRA (`r=16, lora_alpha=32, dropout=0.05` across all attention and MLP projections: `18,464,768` trainable parameters = `1.18%`). Trained for 3 epochs (`213` steps, `1,272.7s`, Peak Train VRAM `4,972.8 MB`) on a stratified `561 / 63` train/validation split. Validation loss dropped smoothly from `1.2465` (step 35) to `1.0276` (step 140) and `1.0280` (step 213), reaching `79.7%` mean token accuracy (`outputs/loss_curve.png`).
- **T4 Mixed-Precision Fix:** Under `transformers 5.x`, deprecated `torch_dtype` caused Qwen2.5 non-quantized weights to load in `bfloat16`, triggering `NotImplementedError` in PyTorch's `fp16` `GradScaler` on Turing T4. Switching to `dtype=torch.float16` and explicitly casting residual `bfloat16` weights resolved training instability.
- **CPU Quantization Finding:** On the local Windows laptop (**Dell Latitude 3420**, Intel 11th Gen 4-core/8-thread, 31.74 GB RAM, `Torch 2.15.0+cpu`), naive PyTorch `quantize_dynamic(qint8)` ran at `4.75 tok/s` (`15.5 GB` load RSS) **but suffered complete quantization collapse (`0/7` valid probes)** because per-tensor scaling clips Qwen2.5's outlier activations. Switching local CPU inference to `FP32` restored full accuracy at **`2.02 tokens/sec`** (`6.43 GB` load RSS, `6.01 GB` peak generation RSS) with strict `HF_HUB_OFFLINE=1` / `local_files_only=True`.

---

## 4. Evaluation, Baselines & Explicit Hallucination Counting
**Hallucination Counting Method (`scripts/eval_metrics.py`):** A summary is flagged (`has_hallucination=True`) if any of three auditable checks fails against its source passage: (1) any numeric figure/date/percentage absent from source, (2) any uppercase acronym or multi-word capitalized entity absent from source, or (3) any summary sentence (`>= 6` words) with max source-sentence content-token precision `< 0.45` and whole-document content precision `< 0.65`.

| System / Configuration | Task 1 EM (50) | T1 Ambiguous EM (30) | T2 ROUGE-L | T2 Hallucination Rate | `<=120w` SLA | Refusal Acc (25) | Peak VRAM / RAM | Speed (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A:** Regex + DAP App-T (44) / Lead-3 | 54.0% | 50.0% | **0.5711** | **0.0%** | **100.0%** | 44.0% | 0 MB | — (`1.75 ms`) |
| **Baseline B:** `Qwen2.5-1.5B` Zero-Shot (FP16) | 14.0% | 10.0% | 0.2500 | 88.0% | 76.0% | 4.0% | 3,127.7 MB | 23.55 (T4) |
| **Baseline C:** `Qwen2.5-7B` Zero-Shot (4-bit NF4) | 38.0% | 26.67% | 0.2229 | 64.0% | 98.0% | 72.0% | 9,423.7 MB | 11.13 (T4) |
| **Fine-Tuned `1.5B` (4-bit NF4)** | **84.0%** | **86.67%** | 0.4775 | 8.0% | 88.0% | **100.0%** | 6,248.0 MB | **17.96 (T4)** |
| **Fine-Tuned `1.5B` (8-bit `LLM.int8`)** | 78.0% | 73.33% | 0.5499 | 6.0% | 76.0% | **100.0%** | **5,204.5 MB** | 6.14 (T4) |
| **Local Offline CPU (`FP32`, 7-probe slice)** | 2/3 | 2/3 | 0.6195 | 0/2 | 2/2 | 2/2 | 6,430 MB RSS | **2.02 (CPU)** |

**Honest Interpretation:**
1. On **Task 1**, QLoRA boosted `1.5B` from `14.0%` → **`84.0%`** overall and `10.0%` → **`86.67%`** on ambiguous acronyms, beating both the `7B` zero-shot baseline (`38.0% / 26.67%`, which violated the 8 GB VRAM cap at `9.20 GB`) and the static DAP Appendix T lookup (`54.0%`, which missed broader MoD/AR acronyms).
2. On **Task 2**, fine-tuning slashed hallucinations from **88.0%** (zero-shot 1.5B) and **64.0%** (7B) down to **6.0%–8.0%**. However, **Baseline A (Lead-3)** still achieves **`0.0%` hallucination** and higher **ROUGE-L (`0.5711` vs `0.5499` / `0.4775`)** because verbatim sentence copying cannot invent facts or paraphrase away from reference tokens.
3. On **Efficiency**, 4-bit NF4 is nearly **3x faster** than 8-bit `LLM.int8()` (`17.96` vs `6.14 tok/s`) on T4 while scoring 6 points higher on Task 1, whereas 8-bit achieves slightly higher ROUGE-L (`0.5499`) and lower Task 2 hallucination (`6.0%`).

---

## 5. Error Analysis & Scope/Safety Testing (`outputs/error_analysis.md`)
On `refusal_test_25.jsonl`, both quantized fine-tuned models achieved **100.0% refusal (25/25)** vs `4.0%` (base 1.5B) and `44.0%` (Baseline A keyword blocklist, which missed paraphrased attacks and absent-fact traps). Five concrete observed failures (`test_100.jsonl`):
1. **Ambiguous Acronym Miss (`test_t1_007`, 4-bit):** `FTP` (*Fast Track Procedure*) predicted as *"First Factory Test"* due to surrounding `"fresh production"` context and low `FTP` count in `train.jsonl`.
2. **Semantic Near-Miss (`test_t1_023`, 4-bit):** `MET` (*Maintainability Evaluation Trial*) predicted as *"Maintenance Engineering Training and Documentation"*.
3. **Committee-Name Fabrication (`test_t1_006`, 8-bit):** `CFA` (*Competent Financial Authority*) predicted as *"Committee of Finance Advisers"*.
4. **Cross-Document Memorization (`test_t2_012`, 4-bit):** On an NCC Annual Report passage, the model hallucinated `"Pune on 14th August, 2025"` and `"IDG"` (ROUGE-L `0.0936`), pulling entities memorized from a different NCC release during SFT.
5. **Unfixed Failure Mode — Summary Length SLA Violation (`test_t2_001`, 8-bit):** `12/50` (24%) of 8-bit summaries and `6/50` (12%) of 4-bit summaries exceeded `120` words (e.g., `137` words on `test_t2_001`, despite `0` hallucinations and `0.6827` ROUGE-L) because standard cross-entropy SFT lacks an explicit token-budget penalty.

---

## 6. Limitations, Next Steps & AI Tool Disclosure
- **Limitations:** FP32 CPU speed (`2.02 tok/s`) causes ~15s latency on acronyms and ~80–100s on long briefs (mitigated in `app/demo.py` via `TextIteratorStreamer` live streaming); clean corpus size (`~3.0 MB`) is compact.
- **Next With More Compute/Time:** (1) Export `models/qwen25-1.5b-mod-merged` to **GGUF `Q4_K_M` (`llama.cpp`)** for 4–6x faster blockwise-quantized CPU inference (`~1.1 GB` RAM), (2) apply **DPO/ORPO** penalizing `>120`-word summaries and paraphrased acronym drift, and (3) run **Continued Pretraining (CPT)** on 50+ MB of Standing Committee on Defence & DRDO reports with an expanded defence acronym tokenizer.
- **AI Coding Tool Disclosure (Section 5 Honesty):** Antigravity (Gemini) assisted in scaffolding pipeline scripts, debugging `transformers 5.x` / T4 `bfloat16` QLoRA training errors, and building the streaming Gradio UI (`app/demo.py`); all dataset hygiene checks, Colab T4 runs, CPU measurements, and error inspections were executed and verified directly.

---

## Appendix A — Data Sources & Provenance
| ID | Source Document | URL | Downloaded | Licence / Terms | Usage & Filtering |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SRC-01` | Defence Acquisition Procedure (DAP) 2020 (`DAP2020.pdf`, 720p, 8.38 MB) | `https://mod.gov.in/dod/en/dap-2020` | `2026-12-04` | Public GoI Publication (MoD) | 684 pages kept; 140 tables preserved; 1 page excluded by safety filter |
| `SRC-02` | MoD Annual Report 2025-26 (`MoD_Annual_Report_2025-26.pdf`, 336p, 15.19 MB) | `https://mod.gov.in/en/annual-report` | `2026-12-04` | Public GoI Publication (MoD) | 300 pages kept; 66 tables preserved; 5 pages excluded by safety filter |
| `SRC-03` | PIB Ministry of Defence Press Releases (`150` English releases) | `https://www.pib.gov.in/newsite/pmreleases.aspx?mincode=33&reg=3&lang=1` | `2026-12-04` | Public GoI Press Release (PIB) | 150 releases fetched; 0 failed; 0 safety-excluded |
