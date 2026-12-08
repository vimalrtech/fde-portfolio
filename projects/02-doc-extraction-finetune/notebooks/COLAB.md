# Running docx2json on a free Colab GPU

You need a GPU runtime. This trains a 1.5B model with LoRA in ~30-45 min on a T4.

## 0. Get a GPU runtime
Colab: **Runtime -> Change runtime type -> T4 GPU**. (Kaggle: enable a GPU accelerator.)

## 1. Get the code
Either clone your repo:
```bash
!git clone https://github.com/<you>/fde-portfolio.git
%cd fde-portfolio/projects/02-doc-extraction-finetune
```
or upload this project folder and `%cd` into it.

## 2. Install
```bash
!pip install -e ".[train,api,dev]"
```

## 3. Prove the plumbing (no GPU needed)
```bash
!docx2json gen-data
!docx2json selfcheck     # gold-as-prediction -> 1.0 everywhere, empty -> 0.0
!python -m pytest -q
```

## 4. The "before" number
```bash
!docx2json eval --model base --out reports_base
```
Note the base model's record-exact-match and valid-JSON rate.

## 5. Train
```bash
!docx2json train --epochs 2
```
The LoRA adapter lands in `artifacts/adapter`.

## 6. The "after" number (+ frontier baseline)
Add your key first if you want the frontier comparison:
```python
import os; os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."
```
```bash
!docx2json eval --model finetuned --adapter artifacts/adapter --with-api --out reports
```

## 7. Collect results
- `reports/REPORT.md` and `reports/figures/headline.png` are generated.
- Paste the three numbers (base / fine-tuned / frontier) into the README table and into `docs/WRITEUP.md`.
- Download `artifacts/adapter` if you want to keep the trained adapter (it's small).

## Troubleshooting
- **OOM on T4:** drop `--batch-size` to 2 (edit `TrainConfig`) or shorten `max_seq_len`.
- **bf16 not supported:** the code falls back to fp16 automatically.
- **Chat template errors:** make sure `transformers` is recent (`>=4.45`); the base model is an `-Instruct` checkpoint on purpose.
- **Rate limits on the API baseline:** pass `--limit 50` to score on a subset.
