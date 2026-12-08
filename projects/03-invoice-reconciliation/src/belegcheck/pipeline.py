"""Tie the stages together: extract -> reconcile -> check.

Keyed by ``doc_id`` throughout (not invoice number), so a duplicated invoice
number is two documents the pipeline handles independently and the duplicate
check still catches.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import checks
from .extract import extract
from .generate import Batch
from .reconcile import reconcile_one
from .schema import Extraction, Flag, Invoice, Match


@dataclass
class Result:
    extractions: dict[str, Extraction]
    invoices: dict[str, Invoice]
    matches: dict[str, Match]
    flags: list[Flag]


def run(batch: Batch) -> Result:
    extractions = {doc_id: extract(text) for doc_id, text in batch.texts.items()}
    invoices = {doc_id: ex.as_invoice() for doc_id, ex in extractions.items()}
    matches = {doc_id: reconcile_one(inv, batch.transactions)
               for doc_id, inv in invoices.items()}
    flags = checks.run_all(list(invoices.items()), matches, batch.transactions, batch.period)
    return Result(extractions, invoices, matches, flags)
