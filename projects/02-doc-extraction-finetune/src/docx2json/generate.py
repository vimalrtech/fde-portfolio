"""Synthetic invoices with an exact answer key.

Same philosophy as project 01: if we generate the data from known values, we can
grade extraction exactly. Each sample is a (messy text, ground-truth Invoice)
pair. The text varies in layout, label wording, date format and currency symbol,
so getting it right needs real extraction and normalisation - not a regex.

The ground-truth date is always ISO (YYYY-MM-DD) even though the *text* shows it
as "14 Mar 2026" or "03/14/2026"; teaching that normalisation is a big part of
where fine-tuning beats the base model.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

from .schema import Invoice, LineItem

VENDORS = [
    "Nordlicht GmbH", "Blue Harbor Ltd", "Studio Verde", "Acme Industrial",
    "Papierwaren Keller", "TechNova BV", "Olive & Co", "Mandel Logistics",
    "Cafe Rossi", "Hinterland Design", "Quant Analytics", "Weber Rohbau",
]
ITEMS = [
    ("Consulting hours", 40.0, 180.0), ("Design mockups", 80.0, 320.0),
    ("Cloud hosting", 12.0, 29.0), ("Printer paper A4", 2.50, 15.0),
    ("Freight", 90.0, 250.0), ("Licence seat", 15.0, 45.0),
    ("Coffee beans 1kg", 18.0, 36.0), ("Steel bracket", 4.0, 22.0),
    ("Translation page", 25.0, 60.0), ("Support retainer", 300.0, 900.0),
]
CUR = [("EUR", "€"), ("USD", "$"), ("GBP", "£")]

DATE_STYLES = [
    lambda d: d.strftime("%d %b %Y"),      # 14 Mar 2026
    lambda d: d.strftime("%m/%d/%Y"),      # 03/14/2026
    lambda d: d.strftime("%d.%m.%Y"),      # 14.03.2026
    lambda d: d.strftime("%B %d, %Y"),     # March 14, 2026
    lambda d: d.strftime("%Y-%m-%d"),      # already ISO
]

TMPL_LABELS = [
    {"no": "Invoice No.", "date": "Date", "sub": "Subtotal", "tax": "VAT",
     "tot": "Total Due"},
    {"no": "Rechnungsnummer", "date": "Rechnungsdatum", "sub": "Zwischensumme",
     "tax": "MwSt", "tot": "Gesamtbetrag"},
    {"no": "Ref #", "date": "Issued", "sub": "Net", "tax": "Tax", "tot": "Amount payable"},
]


def _money(x: float) -> float:
    return round(x, 2)


def make_invoice(rng: random.Random) -> tuple[str, Invoice]:
    cur_code, cur_sym = rng.choice(CUR)
    vendor = rng.choice(VENDORS)
    d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    inv_no = f"{rng.choice(['INV', 'RE', 'R'])}-{rng.randint(1000, 9999)}"

    n_items = rng.randint(1, 4)
    chosen = rng.sample(ITEMS, n_items)
    items, subtotal = [], 0.0
    for desc, unit, hi in chosen:
        qty = rng.randint(1, 6)
        unit_price = _money(rng.uniform(unit, hi))
        amount = _money(qty * unit_price)
        subtotal += amount
        items.append(LineItem(description=desc, quantity=qty,
                              unit_price=unit_price, amount=amount))
    subtotal = _money(subtotal)
    tax_rate = rng.choice([0.0, 0.07, 0.19, 0.20, 0.21])
    tax = _money(subtotal * tax_rate)
    total = _money(subtotal + tax)

    inv = Invoice(invoice_number=inv_no, invoice_date=d.isoformat(),
                  vendor_name=vendor, currency=cur_code, subtotal=subtotal,
                  tax_amount=tax, total_amount=total, line_items=items)

    labels = rng.choice(TMPL_LABELS)
    date_str = rng.choice(DATE_STYLES)(d)
    lines = [vendor, "", f"{labels['no']}: {inv_no}", f"{labels['date']}: {date_str}", ""]
    for it in items:
        lines.append(f"{it.quantity} x {it.description} @ {cur_sym}{it.unit_price:.2f}"
                     f"  =  {cur_sym}{it.amount:.2f}")
    lines.append("")
    lines.append(f"{labels['sub']}: {cur_sym}{subtotal:.2f}")
    if tax_rate:
        lines.append(f"{labels['tax']} ({tax_rate*100:.0f}%): {cur_sym}{tax:.2f}")
    else:
        lines.append(f"{labels['tax']}: {cur_sym}0.00")
    lines.append(f"{labels['tot']}: {cur_sym}{total:.2f}")

    # light noise: sometimes indent or add a footer
    if rng.random() < 0.4:
        lines.append(rng.choice(["Thank you for your business!",
                                 "Payment within 14 days.", "Zahlbar ohne Abzug."]))
    return "\n".join(lines), inv


def dataset(n: int, seed: int = 0) -> list[tuple[str, Invoice]]:
    rng = random.Random(seed)
    return [make_invoice(rng) for _ in range(n)]
