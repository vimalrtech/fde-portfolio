"""Prompt construction - identical for base, fine-tuned, and API models.

Keeping one prompt everywhere means the eval compares models, not prompt
tricks. The model is told to return only JSON matching the schema.
"""
from __future__ import annotations

import json

from .schema import SCHEMA_PROMPT, Invoice

SYSTEM = (
    "You are an invoice extraction engine. Read the invoice text and return a "
    "single JSON object matching the schema exactly. Output only JSON, no prose. "
    "Dates must be ISO format YYYY-MM-DD. Currency must be a 3-letter ISO code."
)


def user_prompt(invoice_text: str) -> str:
    return f"Schema:\n{SCHEMA_PROMPT}\n\nInvoice text:\n\"\"\"\n{invoice_text}\n\"\"\"\n\nJSON:"


def chat_messages(invoice_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(invoice_text)}]


def target_json(inv: Invoice) -> str:
    """The gold completion, compact and deterministic (sorted keys)."""
    return json.dumps(inv.model_dump(), sort_keys=True, ensure_ascii=False)
