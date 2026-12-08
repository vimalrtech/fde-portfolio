"""Core types for the tax-invoice helper.

The design point that matters for audit/tax work: extraction is never just a
value. Every extracted field carries **where it came from** (a character span in
the source text) and **how sure** we are. That provenance is what lets a reviewer
trust an automated extraction - the same principle audit tools are built on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SCALAR_FIELDS = ("invoice_number", "invoice_date", "vendor_name", "currency",
                 "subtotal", "tax_amount", "total_amount")
MONEY_FIELDS = ("subtotal", "tax_amount", "total_amount")


@dataclass
class Invoice:
    invoice_number: str
    invoice_date: str          # ISO YYYY-MM-DD
    vendor_name: str
    currency: str              # ISO code
    subtotal: float
    tax_amount: float
    total_amount: float

    def as_dict(self) -> dict:
        return {f: getattr(self, f) for f in SCALAR_FIELDS}


@dataclass
class BankTransaction:
    txn_id: str
    date: str                  # ISO
    amount: float              # positive magnitude of the payment
    description: str


@dataclass
class Field:
    """One extracted value with its evidence."""
    value: object
    span: tuple[int, int] | None    # (start, end) char offsets in source text
    confidence: float               # 0..1
    source_text: str = ""           # the exact substring span points to


@dataclass
class Extraction:
    """Result of reading one invoice document."""
    fields: dict[str, Field]
    text: str

    def value(self, name: str):
        f = self.fields.get(name)
        return f.value if f else None

    def as_invoice(self) -> Invoice:
        return Invoice(**{f: self.value(f) for f in SCALAR_FIELDS})


@dataclass
class Match:
    invoice_number: str
    txn_id: str | None
    status: str                # "matched" | "unmatched" | "ambiguous"
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class Flag:
    invoice_number: str
    code: str                  # e.g. "vat_mismatch", "duplicate_number"
    severity: str              # "error" | "warning"
    message: str
