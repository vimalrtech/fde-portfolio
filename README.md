<div align="center">

# AI Engineering — Portfolio

**Vimal Ramakrishnan** · AI product & data professional, ~10 years
data science · AI product · enterprise consulting · based in Munich, open to roles across Europe

</div>

---

Five self-contained projects. Client code from my consulting work is under NDA, so these are **clean-room builds on synthetic data** — they show the methods, engineering, and evaluation discipline I bring to real work, end to end.

Every project is built the same way a real deployment runs:

> **take a messy problem → build the system → prove it works against ground truth → make it deployable.**

Each one ships a **strong non-LLM baseline next to the model**, so the model only gets credit where it measurably wins — and where the data is synthetic, the README says so and names the real-data next step.

## Projects

| # | Project | What it does | Result (vs ground truth) |
|---|---------|--------------|--------------------------|
| **01** | [Marketing-measurement agent](projects/01-marketing-measurement-agent) | MMM + geo-lift + budget optimizer, wrapped in a measurement agent that reports uncertainty | Agent recovers ~⅔ of the ideal budget gain; the naive approach **loses** money (regret 2.56 → **0.33**) |
| **02** | [Small-model fine-tune](projects/02-doc-extraction-finetune) | LoRA/SFT of a 1.5B model to extract strict JSON from messy invoices, vs its base and a frontier API | Full-record accuracy **51% → 99%** on held-out data |
| **03** | [Invoice reconciliation + UI](projects/03-invoice-reconciliation) | Extract invoices **with source provenance**, match to bank payments, flag GoBD issues; Streamlit demo | Reconciliation **F1 0.98**; **20/20** planted problems caught |
| **04** | [AI receptionist](projects/04-ai-receptionist) | Inbound voice/email front desk — books, routes, takes messages, hands off cleanly (ElevenLabs + Twilio) | Task success **1.00**, containment **1.00** on the scenario suite |
| **05** | [B2B voice SDR](projects/05-b2b-voice-sdr) | Compliant outbound caller — books a meeting or captures a contact, discloses it's AI, honors opt-outs | **AI-disclosure 1.00**, **opt-out honored 1.00**; objective success 0.40 |

## What this demonstrates
Measurement under uncertainty · LLM post-training (LoRA/SFT) · document AI with provenance · entity matching & reconciliation · voice agents (ElevenLabs + Twilio) · eval harnesses (ground-truth, LLM-as-judge, compliance) · productionisable Python. In short: taking an ambiguous problem to a working, measured, deployable system.

## Running any project
```bash
cd projects/02-doc-extraction-finetune
pip install -e ".[dev]" && pytest -q      # every project's tests run with no GPU/keys
```
Projects 03–05 have live modes (a Streamlit demo; ElevenLabs/Twilio voice) that run with your own keys. Each folder has its own README; project 02 includes a results write-up in `docs/WRITEUP.md`.

## Contact
- **Email:** Vimal.shrk@gmail.com
- **GitHub:** [github.com/vimalrtech](https://github.com/vimalrtech)
