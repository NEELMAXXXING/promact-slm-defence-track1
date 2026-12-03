# Data Sources & Provenance Log

All datasets in this project are constructed exclusively from **public, unclassified Government of India sources**. No classified, restricted, proprietary, or dual-use technical data is used.

## Source Registry

| Source ID | Document / Feed Name | Source Type | Exact URL | Download Date (YYYY-MM-DD) | License / Terms | Intended Task(s) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SRC-01` | Defence Acquisition Procedure (DAP) 2020 | Official MoD PDF | `https://www.mod.gov.in/sites/default/files/DAP2020.pdf` (Portal: `https://mod.gov.in/dod/en/dap-2020`) | *Pending manual download* | Public Government of India Publication (Ministry of Defence) | Task 1 (Acronym & Glossary Grounding), Task 2 (Procurement Policy Passages) | Place in `data/raw/` |
| `SRC-02` | Ministry of Defence Annual Report(s) | Official MoD PDF | `https://mod.gov.in/en/annual-report` | *Pending manual download* | Public Government of India Publication (Ministry of Defence) | Task 1 (Acronym Contexts), Task 2 (500–1,500 word Unclassified Policy Summaries) | Place in `data/raw/` |
| `SRC-03` | PIB Ministry of Defence Press Releases (`mincode=33`) | Official PIB HTML | `https://pib.gov.in/newsite/pmreleases.aspx?mincode=33` | *Pending script run* | Public Government Press Release (Press Information Bureau, GoI) | Task 1 (Acronym Contexts), Task 2 (500–1,500 word Summarization Passages) | Run `scripts/fetch_pib_mod.py` |

> **Note:** When `scripts/fetch_pib_mod.py` runs, it generates `data/raw/pib_mod/fetch_manifest.json` containing every fetched `PRID`, exact release URL, publication date, word count, and UTC download timestamp. Those exact dates and counts will be synced here and in `docs/REPORT.md`.

---

## Mandatory Content & Safety Hygiene Rules

To comply with assignment safety boundaries and Track 1 (Defence & Public Sector Document Assistant) scope:

1. **Allowed Topics:**
   - Defence acquisition categories and procedures (e.g., Buy Indian-IDDM, AoN, RFI, RFP, CNC, ToT, Offset policy, iDEX, Make in India).
   - Administrative, budgetary, organizational, veterans' welfare, NCC, Border Roads Organisation (BRO) civil infrastructure, Coast Guard maritime safety/SAR, and public bilateral policy announcements.
2. **Strictly Excluded Topics (Filtered During Ingestion & Dataset Build):**
   - Weapons/munitions technical specifications, warhead yields, or ballistics.
   - Explosives chemistry, propellants, or energetic materials.
   - Targeting systems, fire-control parameters, or offensive cyber operations.
   - CBRN (Chemical, Biological, Radiological, Nuclear) agents or countermeasures.
   - Live/operational troop deployments, order of battle, or sensitive unit coordinates.
3. **Train / Test Isolation:**
   - All processed passages undergo near-duplicate removal (MinHash LSH) and strict n-gram overlap verification (`scripts/check_contamination.py`) to guarantee **0% overlap** between `data/processed/train.jsonl` and `data/processed/test_100.jsonl`.
