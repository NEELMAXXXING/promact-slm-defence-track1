# RAKSHA-SLM — Offline Indian Defence & Public-Sector Document Assistant

> **Promact Infotech SLM Assignment (Track 1: Defence & Public Sector)**  
> An offline, air-gapped Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct` + 4-bit QLoRA) for Indian defence procurement terminology disambiguation and zero-hallucination policy summarization.

- **GitHub Repository:** [`NEELMAXXXING/promact-slm-defence-track1`](https://github.com/NEELMAXXXING/promact-slm-defence-track1)
- **Hugging Face Model (LoRA Adapter + Tokenizer):** [`neeelmaxxing/qwen25-1.5b-mod-slm-lora`](https://huggingface.co/neeelmaxxing/qwen25-1.5b-mod-slm-lora)
- **Google Colab Notebook:** [Train & Benchmark Colab T4](https://colab.research.google.com/drive/14QT-wNqGuuewxlBJ5nI5MgiOnRkieICk?usp=sharing)
- **Technical Report (`<= 4` pages):** [docs/REPORT.md](docs/REPORT.md)
- **Model Card (`1` page):** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Data Provenance & Contamination Proof:** [DATA_SOURCES.md](DATA_SOURCES.md) | [data/processed/contamination_report.txt](data/processed/contamination_report.txt) | [data/processed/labeling_notes.md](data/processed/labeling_notes.md)

---

## Key Measured Results (`test_100.jsonl` & `refusal_test_25.jsonl`)

| Model | Task 1 Overall | Task 1 Ambiguous (30) | Task 2 ROUGE-L | Hallucination Rate | `<=120w` SLA | Refusal (25) | Peak Memory | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A** (`Regex + DAP App-T / Lead-3`) | 54.0% | 50.0% | **0.5711** | **0.0%** | **100.0%** | 44.0% | 0 MB | 1.75 ms |
| **Baseline B** (`Qwen2.5-1.5B` Zero-Shot FP16) | 14.0% | 10.0% | 0.2500 | 88.0% | 76.0% | 4.0% | 3.05 GB VRAM | 23.55 tok/s (T4) |
| **Baseline C** (`Qwen2.5-7B` Zero-Shot 4-bit) | 38.0% | 26.67% | 0.2229 | 64.0% | 98.0% | 72.0% | 9.20 GB VRAM | 11.13 tok/s (T4) |
| **Fine-Tuned `1.5B` (4-bit NF4)** | **84.0%** | **86.67%** | 0.4775 | **8.0%** | **88.0%** | **100.0%** | **6.10 GB VRAM** | **17.96 tok/s (T4)** |
| **Fine-Tuned `1.5B` (8-bit `LLM.int8`)** | 78.0% | 73.33% | 0.5499 | **6.0%** | 76.0% | **100.0%** | **5.08 GB VRAM** | 6.14 tok/s (T4) |
| **Local Offline CPU** (`Dell Latitude 3420`, FP32, 7-probe slice) | 2/3 | 2/3 | 0.6195 | 0/2 | 2/2 | 2/2 | 6.43 GB RAM | **2.02 tok/s (CPU)** |

---

## Repository Structure

```text
├── app/
│   └── demo.py                         # Offline streaming Gradio desk UI, CLI & CPU benchmark
├── data/
│   ├── raw/                            # Placed public MoD PDFs & PIB HTML JSONL (gitignored)
│   └── processed/                      # train.jsonl (624), test_100.jsonl (100), refusal_test_25.jsonl (25)
├── docs/
│   ├── MODEL_CARD.md                   # 1-page Model Card
│   └── REPORT.md                       # <= 4-page Technical Report + Data Appendix
├── notebooks/
│   └── train_and_benchmark_colab.ipynb # Self-contained Colab/Kaggle T4 baseline + QLoRA + quant eval
├── outputs/                            # Benchmark summaries, loss_curve.png, cpu_benchmark.json, error_analysis.md
├── scripts/
│   ├── fetch_pib_mod.py                # Polite PIB MoD scraper (ASP.NET callback + safety filter)
│   ├── clean_pdfs.py                   # PyMuPDF + pdfplumber layout/table cleaner
│   ├── build_dataset.py                # Disjoint split builder + TF-IDF source-grounded summaries
│   ├── check_contamination.py          # Exact + 8/13-gram + MinHash LSH (0% overlap verifier)
│   ├── eval_metrics.py                 # Shared Task 1, ROUGE-L, Hallucination & Refusal scorer
│   ├── run_baseline_a.py               # Non-ML Baseline A evaluation
│   └── error_analysis.py               # Extracts 5 concrete failures & unfixed failure mode
├── DATA_SOURCES.md
└── requirements.txt
```

---

## Reproducing End-to-End (Windows PowerShell)

### 1. Environment Setup
```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### 2. Data Collection, Cleaning & Contamination Verification
```powershell
# Collect public PIB MoD releases (respecting rate limits)
python scripts/fetch_pib_mod.py --max-releases 150 --months 12 --min-words 100 --delay 1.5

# Place DAP2020.pdf and MoD_Annual_Report_2025-26.pdf in data/raw/, then clean & build splits:
python scripts/clean_pdfs.py --raw-dir data/raw --out-dir data/processed
python scripts/build_dataset.py
python scripts/check_contamination.py
```

### 3. Reproducing Baselines & Training
- **Baseline A (local):** `python -m scripts.run_baseline_a`
- **Baselines B & C + QLoRA + 8-bit/4-bit Eval:** Open `notebooks/train_and_benchmark_colab.ipynb` in Google Colab / Kaggle (`T4 GPU`), upload `data/processed/*.jsonl`, and run all cells.
- **Error Analysis:** `python scripts/error_analysis.py`

### 4. Running the Offline Assistant (`app/demo.py`)
```powershell
# One-time setup while online: caches Qwen2.5-1.5B-Instruct & merges LoRA adapter locally
python app/demo.py --prepare-offline

# Fully offline from this point onward (HF_HUB_OFFLINE=1, local_files_only=True):
python app/demo.py --benchmark   # Measures real CPU tokens/sec -> outputs/cpu_benchmark.json
python app/demo.py --ui          # Launches streaming RAKSHA-SLM UI at http://127.0.0.1:7860
python app/demo.py --cli         # Interactive terminal mode
```

---

## AI Coding Tool Disclosure
In accordance with Section 5 (Honesty) of the assignment guidelines: **Antigravity (Gemini)** was used as an engineering pair-programmer to scaffold Python pipeline scripts (`fetch_pib_mod.py`, `clean_pdfs.py`, `build_dataset.py`, `check_contamination.py`, `eval_metrics.py`, `error_analysis.py`), debug `transformers 5.x` / Turing T4 `bfloat16` mixed-precision incompatibilities in `notebooks/train_and_benchmark_colab.ipynb`, and design the streaming Gradio UI (`app/demo.py`). All source PDFs, PIB scrapes, contamination audits, Google Colab T4 runs, local Dell Latitude 3420 CPU benchmarks, and failure analyses were executed and verified directly by the author.
