# docx2json: fine-tuning a small model to beat its base at structured extraction

> **The claim this project tests:** a 1.5B open model, fine-tuned on ~500 examples, can turn messy invoice text into strict JSON far better than its own base version, and approach a frontier model at a tiny fraction of the cost.

That's the same thesis post-training vendors sell — *small model, specific task, fraction of the cost* — but here it's measured end-to-end against ground truth, not asserted.

## The task
Turn invoice text like this:

```
Blue Harbor Ltd
Ref #: R-5506
Issued: January 13, 2026
6 x Printer paper A4 @ £3.78  =  £22.68
Net: £185.70
Tax: £0.00
Amount payable: £185.70
```

into exactly this:

```json
{"invoice_number": "R-5506", "invoice_date": "2026-01-13", "vendor_name": "Blue Harbor Ltd",
 "currency": "GBP", "subtotal": 185.70, "tax_amount": 0.0, "total_amount": 185.70,
 "line_items": [{"description": "Printer paper A4", "quantity": 6, "unit_price": 3.78, "amount": 22.68}]}
```

The hard parts aren't copying — they're **normalising** (`January 13, 2026` → `2026-01-13`, `£` → `GBP`) and **always** returning valid, complete JSON. Base instruct models get this *almost* right; fine-tuning closes the gap.

## Why it's gradeable
The data is synthetic, so every example ships with its exact answer key (`src/docx2json/generate.py`). The eval scores four things against truth: valid-JSON rate, per-field accuracy, line-item F1, and full-record exact match (`metrics.py`).

## Results

Qwen2.5-1.5B-Instruct, LoRA SFT on 500 synthetic invoices, 2 epochs, ~8 min on a free T4. Scored on the held-out 150-invoice test set:

| Metric | base (Qwen2.5-1.5B) | fine-tuned (LoRA) |
|---|---|---|
| **Record exact match** | **0.51** | **0.99** |
| Field accuracy | 0.93 | 1.00 |
| — currency | 0.74 | 1.00 |
| — subtotal | 0.83 | 1.00 |
| Valid JSON | 1.00 | 0.99 |

**Record-exact went 51% → 99%.** The base model already returned valid JSON and got the obvious fields, but leaked on currency (0.74) and subtotal (0.83); fine-tuning on 500 examples closed exactly those gaps. Note the one honest regression: valid-JSON slipped from 1.00 to 0.99 — the fine-tune produced a single malformed output in 150, a small trade for the accuracy jump. (Frontier/API comparison not run here; add it with `--with-api` and an API key.)

The write-up (`docs/WRITEUP.md`) walks the full path, including that regression — that honesty is the point of the piece.

## Run it (Colab, ~1 hour)
Full step-by-step in `notebooks/COLAB.md`. In short:

```bash
pip install -e ".[train,api,dev]"
docx2json gen-data                 # synthetic train/val/test
docx2json selfcheck                # no GPU: proves scoring works (gold=1.0, empty=0.0)
docx2json eval --model base        # the "before" number
docx2json train                    # LoRA SFT, ~30-45 min on a T4
docx2json eval --model finetuned --adapter artifacts/adapter --with-api
```

`selfcheck`, `gen-data`, the metrics and the report run with **no GPU and no ML stack** — only training and inference need Colab. That split is deliberate: the plumbing is unit-tested (`pytest -q`, 8 tests) so the only thing Colab adds is the model itself.

## Design decisions
1. **Eval before training.** The scorer and answer key exist first, so every change gets a number. Same discipline as project 01.
2. **One strict schema + a groundedness-style JSON check.** The failure mode of small models here is format drift; the metric targets exactly that.
3. **LoRA, not full fine-tune.** We're teaching a format and a normalisation habit, not new knowledge — <1% of params, fits a T4.
4. **A frontier baseline with a cost number.** The decision a customer actually makes is "good enough, far cheaper?" — so the report puts quality and cost side by side.
5. **Synthetic data with ground truth.** Lets the method be validated before touching real (messy, private) customer documents — which is how you'd stage a real deployment.

## Next steps
- Swap synthetic for a public receipts/invoices set (e.g. CORD/SROIE) and re-run the same harness
- Add a second task (contract clause extraction) to show the recipe generalises
- Error analysis: which fields fine-tuning fixes most, and where it still fails
