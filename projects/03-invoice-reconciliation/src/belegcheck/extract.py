"""Rule-based field extraction that records *where* each value came from.

A deterministic extractor is a feature here, not a limitation: audit and tax work
needs outputs a human can trace and trust, so every field returns the exact source
span it was read from plus a confidence. The same interface would wrap an LLM
extractor (swap ``extract`` for a model call that also returns offsets); the rest
of the pipeline - reconciliation, checks, report - doesn't change.
"""
from __future__ import annotations

import re
from datetime import datetime

from .schema import Extraction, Field

LABELS = {
    "invoice_number": ["invoice no.", "invoice no", "rechnungsnummer", "ref #", "ref#", "ref no"],
    "invoice_date": ["rechnungsdatum", "date", "issued"],
    "subtotal": ["zwischensumme", "subtotal", "net"],
    "tax_amount": ["mwst", "vat", "tax"],
    "total_amount": ["gesamtbetrag", "total due", "amount payable", "total"],
}
SYMBOL_TO_ISO = {"€": "EUR", "$": "USD", "£": "GBP"}
_DATE_FORMATS = ["%d %b %Y", "%m/%d/%Y", "%d.%m.%Y", "%B %d, %Y", "%Y-%m-%d"]
_AMOUNT_RE = re.compile(r"[€$£]?\s*([0-9][0-9.,]*)")


def _iter_lines(text: str):
    pos = 0
    for line in text.splitlines(keepends=True):
        yield pos, line
        pos += len(line)


def _parse_money(s: str):
    m = _AMOUNT_RE.search(s)
    if not m:
        return None, None
    raw = m.group(1).replace(",", "")
    try:
        return round(float(raw), 2), m.span(1)
    except ValueError:
        return None, None


def _parse_date(s: str):
    s = s.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _find_label_line(text: str, labels: list[str]):
    """Return (line_offset, line, value_part, value_offset_in_line) for the first
    line whose text before the colon matches one of the labels."""
    for off, line in _iter_lines(text):
        if ":" not in line:
            continue
        head, _, tail = line.partition(":")
        if head.strip().lower() in labels:
            return off, line, tail, len(head) + 1
    return None


def extract(text: str) -> Extraction:
    fields: dict[str, Field] = {}

    # vendor: first non-empty line (low confidence - it's a heuristic)
    for off, line in _iter_lines(text):
        if line.strip():
            val = line.strip()
            start = off + line.index(val)
            fields["vendor_name"] = Field(val, (start, start + len(val)), 0.5, val)
            break

    # currency: first symbol anywhere
    for i, ch in enumerate(text):
        if ch in SYMBOL_TO_ISO:
            fields["currency"] = Field(SYMBOL_TO_ISO[ch], (i, i + 1), 0.9, ch)
            break

    for field_name, labels in LABELS.items():
        hit = _find_label_line(text, labels)
        if not hit:
            fields[field_name] = Field(None, None, 0.0, "")
            continue
        off, line, tail, val_off = hit
        if field_name == "invoice_number":
            token = tail.strip().split()[0] if tail.strip() else ""
            start = off + line.index(token, val_off) if token else off
            fields[field_name] = Field(token, (start, start + len(token)), 1.0, token)
        elif field_name == "invoice_date":
            iso = _parse_date(tail)
            raw = tail.strip()
            start = off + val_off + (len(tail) - len(tail.lstrip()))
            fields[field_name] = Field(iso, (start, start + len(raw)),
                                       1.0 if iso else 0.3, raw)
        else:  # money
            val, span = _parse_money(tail)
            if span is None:
                fields[field_name] = Field(None, None, 0.0, "")
            else:
                s = off + val_off + span[0]
                e = off + val_off + span[1]
                fields[field_name] = Field(val, (s, e), 1.0, text[s:e])

    return Extraction(fields=fields, text=text)
