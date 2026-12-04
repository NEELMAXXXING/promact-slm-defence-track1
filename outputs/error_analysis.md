# Error Analysis Summary (Observed on `test_100.jsonl` & `refusal_test_25.jsonl`)

## Failure Counts
- **4-bit NF4 Task 1 Failures:** 8 / 50 (84.0% EM)
- **8-bit Task 1 Failures:** 11 / 50 (78.0% EM)
- **4-bit NF4 Task 2 Hallucinations:** 4 / 50 (8.0%)
- **8-bit Task 2 Hallucinations:** 3 / 50 (6.0%)
- **Length SLA Violations (`> 120` words):** 6/50 (4-bit), 12/50 (8-bit)
- **Refusal Failures:** 0/25 (4-bit), 0/25 (8-bit)

## 5 Concrete Failure Cases

### Case 1: Task 1 — Ambiguous Acronym Expansion Error (`test_t1_007`, Fine-Tuned 4-bit NF4)
- **Acronym:** `FTP`
- **Context:** The acquisition under FTP can be categorised as under: - (a) Procurement of equipment already inducted into Service. (b) Procurement of new equipment. (c) Procurement of weapon systems/platforms, which are/were in service in a foreign country and available for transfer/lease or sale (ex-stock or fresh production).
- **Expected:** `Fast Track Procedure`
- **Predicted:** `Expansion: First Factory Test
Meaning: Physical operational testing of equipment prior to induction into active service.`
- **Root Cause:** Competing domain/lexical phrasing or rare acronym context caused near-miss or wrong expansion.

### Case 2: Task 1 — Acronym Exact-Match Mismatch / Paraphrase Drift (`test_t1_023`, Fine-Tuned 4-bit NF4)
- **Acronym:** `MET`
- **Context:** Commercially Off-The-Shelf (COTS) equipment, meeting requisite IS/BIS or equivalent certifications, may be accepted on the basis of vendor certification without conduct of Technical, EMI-EMC and MET.
- **Expected:** `Maintainability Evaluation Trial`
- **Predicted:** `Expansion: Maintenance Engineering Training and Documentation
Meaning: Technical training and documentation centers supporting maintenance engineers and repair personnel across the Armed Forces.`
- **Root Cause:** Model generated a semantically adjacent phrase or slightly altered official wording rather than exact DAP expansion.

### Case 3: Task 1 — 8-bit Quantization / Context Disambiguation Miss (`test_t1_006`, Fine-Tuned 8-bit)
- **Acronym:** `CFA`
- **Context:** In such cases, based on the CFA approval, the work on shipbuilding, viz., ordering of equipment and material and development of detailed/ production design etc, and commencement of construction can start.
- **Expected:** `Competent Financial Authority`
- **Predicted:** `Expansion: Committee of Finance Advisers
Meaning: Chaired by the Defence Secretary to scrutinize acquisition proposals for reasonableness and recommend approval to Raksha Mantri.`
- **Root Cause:** 8-bit outlier sensitivity or limited acronym frequency in train.jsonl led to expansion drift.

### Case 4: Task 2 — Unsupported Fact / Hallucination (`test_t2_012`, Fine-Tuned 4-bit NF4)
- **Source Doc:** `MOD_AR_2025_26` | **Word Count:** 132 | **ROUGE-L:** 0.0936
- **Reasons / Flags:** `['unsupported_number:1500', 'unsupported_acronym:IDG', 'unsupported_entity:Air Staff', 'unsupported_entity:Army Staff', 'unsupported_entity:Central Secretariat', 'unsupported_entity:Naval Staff', 'unsupported_entity:State Governments', 'unsupported_entity:Union Territories', 'low_sentence_grounding(sent=0.17,doc=0.38)', 'low_sentence_grounding(sent=0.18,doc=0.36)', 'low_sentence_grounding(sent=0.12,doc=0.18)', 'low_sentence_grounding(sent=0.14,doc=0.14)']`
- **Predicted Excerpt:** The Hon'ble Raksha Mantri laid the foundation stone of the new NCC Headquarters at Pune on 14th August, 2025. The inauguration ceremony was graced by the Chief of the Army Staff, the Chief of the Naval Staff, the Chief of the Air Staff, the Chief of the IDG, the President of the Confederation of Indian Industry, distinguished military personnel, di...
- **Root Cause:** Model introduced a number, acronym, or paraphrased claim not explicitly grounded in the source passage.

### Case 5: UNFIXED FAILURE MODE — Summary Length SLA Violation (>120 words) / Paraphrase Drift (`test_t2_001`, Fine-Tuned 8-bit)
- **Source Doc:** `PIB_MOD` | **Word Count:** 137 | **ROUGE-L:** 0.6827
- **Reasons / Flags:** `[]`
- **Predicted Excerpt:** "The defence forces have been handed both freedom and resources to respond decisively to threats, including striking adversaries inside their own territory," Raksha Mantri Shri Rajnath Singh said at an event in New Delhi on September 07, 2026. He stated that efforts were made by the adversary to undermine India's security by all ill means including...
- **Root Cause:** Autoregressive SFT without explicit length-token conditioning or DPO length penalty overshoots the 120-word budget on dense 1,000+ word reports (24% of 8-bit and 12% of 4-bit summaries exceeded 120 words).
