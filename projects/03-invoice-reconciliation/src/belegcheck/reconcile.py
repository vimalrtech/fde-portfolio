"""Match each invoice to a bank transaction, with a reason for every decision.

Scoring combines signals the way a human clerk would: a direct invoice-number
reference in the payment is near-decisive; otherwise amount + date proximity +
vendor overlap together make the case. Every match carries its reasons, and a
close call is returned as ``ambiguous`` rather than a silent guess - a wrong
auto-match is worse than one flagged for review.
"""
from __future__ import annotations

import re

from .schema import BankTransaction, Invoice, Match

MATCH_THRESHOLD = 0.45
AMBIGUOUS_MARGIN = 0.10


def _tokens(s: str) -> set[str]:
    return {t for t in re.split(r"\W+", s.lower()) if len(t) > 3}


def _score(inv: Invoice, txn: BankTransaction) -> tuple[float, list[str]]:
    score, reasons = 0.0, []
    if inv.invoice_number and inv.invoice_number.lower() in txn.description.lower():
        score += 0.6
        reasons.append(f"invoice number in payment reference")
    if inv.total_amount is not None:
        diff = abs(txn.amount - inv.total_amount)
        if diff < 0.01:
            score += 0.3
            reasons.append("amount matches to the cent")
        elif inv.total_amount and diff / inv.total_amount <= 0.02:
            score += 0.1
            reasons.append("amount within 2%")
    try:
        from datetime import date
        days = abs((date.fromisoformat(txn.date) - date.fromisoformat(inv.invoice_date)).days)
        if days <= 10:
            score += 0.1 * (1 - days / 10)
            reasons.append(f"paid {days}d after invoice date")
    except (ValueError, TypeError):
        pass
    if inv.vendor_name and _tokens(inv.vendor_name) & _tokens(txn.description):
        score += 0.1
        reasons.append("vendor name in description")
    return round(score, 3), reasons


def reconcile_one(inv: Invoice, txns: list[BankTransaction]) -> Match:
    scored = sorted(((_score(inv, t), t) for t in txns), key=lambda x: x[0][0], reverse=True)
    if not scored or scored[0][0][0] < MATCH_THRESHOLD:
        return Match(inv.invoice_number, None, "unmatched", scored[0][0][0] if scored else 0.0,
                     ["no transaction cleared the match threshold"])
    (best_score, best_reasons), best_txn = scored[0]
    second = scored[1][0][0] if len(scored) > 1 else 0.0
    if best_score - second < AMBIGUOUS_MARGIN:
        return Match(inv.invoice_number, best_txn.txn_id, "ambiguous", best_score,
                     best_reasons + [f"close to another transaction (Δ{best_score - second:.2f})"])
    return Match(inv.invoice_number, best_txn.txn_id, "matched", best_score, best_reasons)
