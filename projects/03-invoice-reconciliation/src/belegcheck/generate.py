"""Synthetic invoices + a matching bank statement, with a known answer key.

We control the truth, so we can grade extraction, reconciliation and the
compliance checks exactly. The generator deliberately plants the messy cases a
real tax clerk hits: invoices with no payment, payments with no invoice,
amounts that don't match, a duplicated invoice number, and a VAT total that
doesn't add up.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

from .schema import BankTransaction, Invoice

VENDORS = ["Nordlicht GmbH", "Blue Harbor Ltd", "Studio Verde", "Acme Industrial",
           "Papierwaren Keller", "TechNova BV", "Olive & Co", "Mandel Logistics",
           "Cafe Rossi", "Hinterland Design", "Quant Analytics", "Weber Rohbau"]
CUR = [("EUR", "€"), ("USD", "$"), ("GBP", "£")]
DATE_STYLES = [lambda d: d.strftime("%d %b %Y"), lambda d: d.strftime("%m/%d/%Y"),
               lambda d: d.strftime("%d.%m.%Y"), lambda d: d.strftime("%B %d, %Y"),
               lambda d: d.strftime("%Y-%m-%d")]
LABELS = [
    {"no": "Invoice No.", "date": "Date", "sub": "Subtotal", "tax": "VAT", "tot": "Total Due"},
    {"no": "Rechnungsnummer", "date": "Rechnungsdatum", "sub": "Zwischensumme",
     "tax": "MwSt", "tot": "Gesamtbetrag"},
    {"no": "Ref #", "date": "Issued", "sub": "Net", "tax": "Tax", "tot": "Amount payable"},
]


@dataclass
class Batch:
    invoices: list[Invoice]
    texts: dict[str, str]                 # doc_id -> document text
    transactions: list[BankTransaction]
    gold_matches: dict[str, str | None]   # invoice_number -> txn_id or None
    planted_flags: list[tuple[str, str]]  # (invoice_number, code)
    gold_by_doc: dict[str, Invoice] = field(default_factory=dict)  # doc_id -> gold invoice
    period: tuple[str, str] = field(default=("2026-01-01", "2026-12-31"))


def _m(x: float) -> float:
    return round(x, 2)


def _render(inv: Invoice, rng: random.Random) -> str:
    cur_sym = dict(CUR)[inv.currency]
    labels = rng.choice(LABELS)
    d = date.fromisoformat(inv.invoice_date)
    lines = [inv.vendor_name, "",
             f"{labels['no']}: {inv.invoice_number}",
             f"{labels['date']}: {rng.choice(DATE_STYLES)(d)}", "",
             f"{labels['sub']}: {cur_sym}{inv.subtotal:.2f}",
             f"{labels['tax']}: {cur_sym}{inv.tax_amount:.2f}",
             f"{labels['tot']}: {cur_sym}{inv.total_amount:.2f}"]
    if rng.random() < 0.4:
        lines.append(rng.choice(["Thank you for your business!", "Zahlbar ohne Abzug.",
                                 "Payment within 14 days."]))
    return "\n".join(lines)


def generate(n: int = 40, seed: int = 0) -> Batch:
    rng = random.Random(seed)
    invoices, texts, txns = [], {}, []
    gold: dict[str, str | None] = {}
    planted: list[tuple[str, str]] = []
    used_numbers: list[str] = []
    gold_by_doc: dict[str, Invoice] = {}

    for i in range(n):
        cur = rng.choice(CUR)[0]
        vendor = rng.choice(VENDORS)
        d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
        number = f"{rng.choice(['INV', 'RE', 'R'])}-{rng.randint(1000, 9999)}"

        subtotal = _m(rng.uniform(80, 4000))
        tax_rate = rng.choice([0.0, 0.07, 0.19, 0.20, 0.21])
        tax = _m(subtotal * tax_rate)
        total = _m(subtotal + tax)

        scenario = rng.random()
        # plant a VAT arithmetic error on ~1 in 12 invoices
        if i > 0 and i % 12 == 0:
            total = _m(total + rng.choice([5, 10, -7.50]))   # total no longer = sub+tax
            planted.append((number, "vat_mismatch"))

        inv = Invoice(number, d.isoformat(), vendor, cur, subtotal, tax, total)
        invoices.append(inv)
        texts[number] = _render(inv, rng)
        gold_by_doc[number] = inv
        used_numbers.append(number)

        # decide the bank side
        if scenario < 0.78:                      # paid, appears on statement
            pay_date = d + timedelta(days=rng.randint(0, 6))
            amount = total
            code = None
            force_ref = False
            if 0.70 <= scenario < 0.78:          # amount discrepancy
                amount = _m(total + rng.choice([-12.00, 9.50, -1.10]))
                code = "amount_mismatch"
                planted.append((number, "amount_mismatch"))
                force_ref = True                 # so it still matches, then flags the gap
            ref = f" Rechnung {number}" if (force_ref or rng.random() < 0.5) else ""
            desc = f"SEPA {vendor}{ref}"
            tid = f"TX{1000 + len(txns)}"
            txns.append(BankTransaction(tid, pay_date.isoformat(), amount, desc))
            gold[number] = tid
        else:                                    # unpaid: no transaction
            gold[number] = None
            planted.append((number, "unpaid"))

    # plant a duplicate invoice number
    if invoices:
        dup = Invoice(used_numbers[0], invoices[-1].invoice_date, "Olive & Co",
                      invoices[-1].currency, 100.0, 19.0, 119.0)
        invoices.append(dup)
        dup_key = dup.invoice_number + "#dup"
        texts[dup_key] = _render(dup, rng)
        gold_by_doc[dup_key] = dup
        planted.append((dup.invoice_number, "duplicate_number"))

    # plant a couple of orphan transactions (payments matching no invoice)
    for _ in range(2):
        tid = f"TX{1000 + len(txns)}"
        txns.append(BankTransaction(tid, "2026-06-15", _m(rng.uniform(50, 900)),
                                    f"SEPA {rng.choice(VENDORS)}"))

    rng.shuffle(txns)
    return Batch(invoices, texts, txns, gold, planted, gold_by_doc=gold_by_doc)
