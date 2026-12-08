# Can a 1.5B model do your invoice extraction? Fine-tuning a small model to beat its base

*A short write-up of the result — the numbers, the one regression, and how I got there.*

## TL;DR
- Fine-tuned Qwen2.5-1.5B with LoRA on **500 synthetic invoices** to extract strict JSON.
- Full-record exact match went from **51% to 99%** on a held-out 150-invoice set (+48 pp).
- The base model already produced valid JSON and nailed the easy fields — it leaked specifically on **currency (0.74)** and **subtotal (0.83)**. Fine-tuning closed exactly those.
- Honest trade: valid-JSON slipped from 1.00 to 0.99 (one malformed output in 150).

## The problem
Document extraction is a classic "small model, narrow task" candidate: the schema is fixed, the volume is high, and sending every document to a frontier API is expensive. The real question is *"is a cheap self-hosted model good enough?"* — and the only honest answer is a measured one, so I measured it.

## Setup
- **Data:** synthetic invoices with an exact answer key, varied layout / date format / currency, so extraction needs real normalisation (`January 13, 2026` → `2026-01-13`, `£` → `GBP`). Ground truth ships with every example, which is what makes grading possible.
- **Model:** Qwen2.5-1.5B-Instruct, LoRA (r=16), 2 epochs, ~8 min on a free T4.
- **Eval:** valid-JSON rate, per-field accuracy, line-item F1, full-record exact match, on a 150-example held-out set. Base measured first with the identical prompt.

## Results

| Metric | base | fine-tuned |
|---|---|---|
| Record exact match | 0.51 | **0.99** |
| Field accuracy | 0.93 | 1.00 |
| currency | 0.74 | 1.00 |
| subtotal | 0.83 | 1.00 |
| invoice_date | 0.97 | 1.00 |
| Valid JSON | 1.00 | 0.99 |

## What the fine-tune fixed
- **The record-level jump is almost entirely currency and subtotal.** The base model inferred the wrong currency ~1 in 4 times and slipped on subtotal; after 500 examples both go to 1.00. One wrong field fails a whole record, so fixing those two carried record-exact from 0.51 to 0.99.
- **Valid JSON was never the problem** for this base model — it sat at 1.00. A saturated metric fine-tuning can't improve, only (slightly) dent.

## What it didn't fix — and the honest regression
- **Valid JSON went 1.00 → 0.99.** The fine-tuned model produced one malformed output in 150. That's the real trade: a large accuracy gain bought with a rare formatting slip. In production I'd guard it with a JSON-schema validator and a single retry, so the regression never reaches the user.
- The result saturates because the data is **synthetic with limited layout variety** — the model partly learns the generator's patterns. The number to trust is on real documents, not this.

## What I'd do next
1. Re-run on a public receipts set (CORD / SROIE) to confirm it isn't a synthetic-data artefact.
2. Add the frontier baseline (`--with-api`) to put a quality-vs-cost number on "good enough".
3. Schema-validate outputs with one retry to recover the lost 0.7% of valid JSON.

*The code, the eval harness, and the failure cases are in this repository. `selfcheck` proves the scoring is correct before any GPU runs — eval first, model second.*
