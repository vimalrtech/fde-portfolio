"""GoBD-flavoured compliance checks a tax clerk runs on every batch.

Each returns Flags, never mutates. Kept separate from extraction and matching so
they're independently testable and easy to extend with a client's own rules.
"""
from __future__ import annotations

from datetime import date

from .schema import SCALAR_FIELDS, BankTransaction, Flag, Invoice, Match


def required_fields(doc_id: str, inv: Invoice) -> list[Flag]:
    missing = [f for f in SCALAR_FIELDS if getattr(inv, f) in (None, "")]
    return [Flag(inv.invoice_number or doc_id, "missing_field", "error",
                 f"could not extract: {', '.join(missing)}")] if missing else []


def vat_arithmetic(inv: Invoice) -> list[Flag]:
    if inv.subtotal is None or inv.tax_amount is None or inv.total_amount is None:
        return []
    if abs((inv.subtotal + inv.tax_amount) - inv.total_amount) > 0.01:
        return [Flag(inv.invoice_number, "vat_mismatch", "error",
                     f"subtotal {inv.subtotal:.2f} + tax {inv.tax_amount:.2f} "
                     f"!= total {inv.total_amount:.2f}")]
    return []


def within_period(inv: Invoice, period: tuple[str, str]) -> list[Flag]:
    if not inv.invoice_date:
        return []
    try:
        d = date.fromisoformat(inv.invoice_date)
    except ValueError:
        return []
    if not (date.fromisoformat(period[0]) <= d <= date.fromisoformat(period[1])):
        return [Flag(inv.invoice_number, "out_of_period", "warning",
                     f"invoice date {inv.invoice_date} outside {period[0]}..{period[1]}")]
    return []


def duplicate_numbers(invoices: list[Invoice]) -> list[Flag]:
    seen: dict[str, int] = {}
    for inv in invoices:
        if inv.invoice_number:
            seen[inv.invoice_number] = seen.get(inv.invoice_number, 0) + 1
    return [Flag(num, "duplicate_number", "error", f"invoice number appears {c} times")
            for num, c in seen.items() if c > 1]


def amount_vs_payment(inv: Invoice, match: Match,
                      txns: dict[str, BankTransaction]) -> list[Flag]:
    if match.status not in ("matched", "ambiguous") or match.txn_id not in txns:
        return []
    paid = txns[match.txn_id].amount
    if inv.total_amount is not None and abs(paid - inv.total_amount) > 0.01:
        return [Flag(inv.invoice_number, "amount_mismatch", "warning",
                     f"invoice total {inv.total_amount:.2f} but payment was {paid:.2f} "
                     f"(Δ{paid - inv.total_amount:+.2f})")]
    return []


def run_all(docs: list[tuple[str, Invoice]], matches: dict[str, Match],
            txns: list[BankTransaction], period: tuple[str, str]) -> list[Flag]:
    by_id = {t.txn_id: t for t in txns}
    flags: list[Flag] = []
    for doc_id, inv in docs:
        flags += required_fields(doc_id, inv)
        flags += vat_arithmetic(inv)
        flags += within_period(inv, period)
        flags += amount_vs_payment(inv, matches[doc_id], by_id)
    flags += duplicate_numbers([inv for _, inv in docs])
    return flags
