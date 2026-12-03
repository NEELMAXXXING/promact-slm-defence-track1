# Labeling & Evaluation Protocol (`test_100.jsonl`)

## Split Composition
- **Total Evaluation Items:** 100 (strictly held out at document/release/chapter-block level from `train.jsonl`)
- **Task 1 (Acronym Expansion):** 50 items (**30 ambiguous** acronyms with competing civilian meanings + 20 standard Indian defence procurement acronyms)
- **Task 2 (Zero-Hallucination Summarization):** 50 passages (500–1,500 words each; target summaries strictly <= 120 words)

## Task 1 Labeling Rules
1. Ground-truth expansions and one-line procurement meanings are taken directly from **DAP 2020 Appendix T (Glossary)**, DAP 2020 operational chapters, and official **MoD Annual Report 2025-26 / PIB MoD** definitions.
2. Context sentences are extracted verbatim from cleaned source documents, excluding sentences that trivially print the expansion in parentheses adjacent to the acronym.
3. **Ambiguous Set (30 items):** Includes acronyms whose common civilian/IT/financial expansion is wrong in Indian defence context (e.g., `QR` = Qualitative Requirements, not Quick Response; `ToT` = Transfer of Technology, not Train of Thought; `L1` = Lowest Bidder, not Level 1; `CNC` = Contract Negotiation Committee, not Computer Numerical Control; `IC` = Indigenous Content, not Integrated Circuit; `FET` = Field Evaluation Trials, not Field Effect Transistor; `CFA` = Competent Financial Authority, not Chartered Financial Analyst).
4. **Metric:** Exact-Match Accuracy on the normalized `Expansion:` line, reported **both overall (50 items) and on the ambiguous subset (30 items)**.

## Task 2 Labeling & Hallucination Counting Rules
1. Every passage has 500–1,500 words and comes from held-out PIB MoD releases or contiguous MoD Annual Report / DAP 2020 prose blocks.
2. Reference summaries (`<= 120` words) are constructed strictly via salience-ranked sentence compression from the source passage with zero external knowledge added.
3. **Explicit Hallucination Counting Method:**
   A generated summary is flagged as containing a hallucination (`unsupported_fact = True`) if **any** of the following automated + auditable verification checks fails against its source passage:
   - **Unsupported Number/Date/Currency Check:** Any numeric figure, percentage, year, or monetary amount (e.g. `Rs 661 crore`, `2026`, `50%`) in the summary that does not appear in the source passage (normalized).
   - **Unsupported Proper-Entity / Acronym Check:** Any capitalized multi-word entity or defence acronym (2+ chars) appearing in the summary that is absent from the source passage (excluding generic stop-words / summary headers).
   - **Sentence-Level Grounding Check:** Any summary sentence whose non-stopword content-token overlap (ROUGE-1 precision against best-matching source sentence) falls below `0.45` (indicating ungrounded claims or external extrapolation).
   - **Length SLA Check:** Word count `> 120` words is tracked separately as a constraint violation.
   - **Hallucination Rate** = `(# of summaries with >= 1 unsupported fact) / 50 * 100%`.
