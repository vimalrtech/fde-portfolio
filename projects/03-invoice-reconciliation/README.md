# belegcheck: tax-invoice helper — extract, reconcile, and flag, with full traceability

> **The customer (a tax/audit team):** "We get a stack of invoices and a bank statement. Pull the data, tell us which invoices were paid, and flag anything that doesn't add up — and we need to *trust* every number."

`belegcheck` does the whole loop and, crucially, makes every extracted value **traceable back to the exact text it came from** — the cornerstone of AI you can sign off on in audit and tax work.

## What it does
1. **Extracts** invoice fields from messy document text — and records, for each field, the **source span** it was read from plus a **confidence**.
2. **Reconciles** each invoice against bank transactions, with a **reason for every match** and an `ambiguous` verdict instead of a silent wrong guess.
3. **Checks** GoBD-style rules: VAT arithmetic, duplicate invoice numbers, invoice date in period, required fields, and invoice-total vs payment discrepancies.
4. **Reports** it all as a reviewer-facing audit report.

## Results (synthetic data with a known answer key, `belegcheck eval`)

| | Score |
|---|---|
| Extraction field accuracy | ~1.0 on labelled fields |
| Reconciliation match F1 | **0.98** |
| Reconciliation decision accuracy | 0.97 |
| Planted problems caught | **20 / 20** (VAT errors, amount mismatches, duplicates, unpaid) |

**Honest caveat — read this:** extraction scores near-perfect here *because the data is synthetic and I control the layouts*. On real scanned PDFs it will be lower; that's expected and it's the next step. The value this project demonstrates isn't "100% extraction" — it's the **end-to-end system with provenance, honest matching, compliance checks, and an eval that grades all three against truth**. The extractor is a clean interface you can swap for an LLM (or the Project 02 fine-tuned model) without touching the rest.

## Why provenance matters (the DataSnipper angle)
DataSnipper's own cornerstone is that AI outputs stay *traceable back to the source document so reviewers can validate each conclusion*. `belegcheck` builds that in: the audit report shows every value next to the quoted source text it came from and its confidence, so a tax professional can verify, not just trust.

```
| Field          | Value      | Read from source | Conf |
| invoice_number | RE-9376    | "RE-9376"        | 1.0  |
| invoice_date   | 2026-01-21 | "2026-01-21"     | 1.0  |
| vendor_name    | Olive & Co | "Olive & Co"     | 0.5  |
```

## Run it
```bash
pip install -e ".[dev]"
belegcheck demo                 # sample audit report + metrics
belegcheck eval                 # grade extraction / reconciliation / checks vs truth
belegcheck report --out reports/audit.md
pytest -q                       # 6 tests, no GPU
```

## The UI (demo for a tax/audit client)
A Streamlit app that shows extraction with **highlighted source spans**, the reconciliation
verdict per invoice, and the flags — the visual that sells "traceable AI."
```bash
pip install -e ".[ui]"
streamlit run app.py
```
**Deploy a free live link:** push this repo to GitHub, go to share.streamlit.io, pick the repo,
set the main file to `projects/03-invoice-reconciliation/app.py`, and deploy. `requirements.txt`
installs Streamlit; `app.py` adds `./src` to the path, so no packaging needed.

## Design decisions
1. **Provenance is a first-class output, not an afterthought** — every field carries its source span and confidence.
2. **A deterministic extractor is a feature for audit** — explainable and traceable; and it's an interface, so an LLM slots in behind it unchanged.
3. **Reconciliation returns `ambiguous`** rather than guess — a wrong auto-match costs more than a flagged one.
4. **Checks are separate, composable functions** — a client's own rules drop in without touching extraction or matching.
5. **Everything graded against ground truth**, including whether the compliance checks catch planted problems.

## Next steps
- Swap the rule-based extractor for the Project 02 fine-tuned model (same interface) and re-measure on a real receipts set.
- Add a confidence threshold that routes low-confidence fields to human review.
- Export the audit trail to the format a DATEV/Excel workflow expects.
