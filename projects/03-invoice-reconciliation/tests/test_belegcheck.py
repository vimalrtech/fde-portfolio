"""Offline tests for extraction (incl. provenance), reconciliation and checks."""
import random

from belegcheck.extract import extract
from belegcheck.generate import generate
from belegcheck.metrics import evaluate
from belegcheck.pipeline import run
from belegcheck.schema import SCALAR_FIELDS


def test_extraction_spans_point_at_the_real_source_text():
    batch = generate(n=10, seed=1)
    for doc_id, text in batch.texts.items():
        ex = extract(text)
        for name, fld in ex.fields.items():
            if fld.span is not None:
                start, end = fld.span
                # the recorded source_text must actually be that slice of the document
                assert text[start:end] == fld.source_text


def test_extraction_is_accurate_on_clean_fields():
    batch = generate(n=60, seed=2)
    res = run(batch)
    acc = evaluate(batch, res)["extraction"]
    assert acc["field_accuracy"] > 0.9
    # the explicitly-labelled fields should be near-perfect
    assert acc["per_field"]["total_amount"] > 0.95
    assert acc["per_field"]["invoice_date"] > 0.95


def test_date_is_normalised_to_iso():
    batch = generate(n=20, seed=3)
    for doc_id, gold in batch.gold_by_doc.items():
        got = extract(batch.texts[doc_id]).value("invoice_date")
        assert got == gold.invoice_date  # ISO regardless of how the text wrote it


def test_reconciliation_matches_and_leaves_unpaid_unmatched():
    batch = generate(n=60, seed=4)
    res = run(batch)
    sc = evaluate(batch, res)["reconciliation"]
    assert sc["match_f1"] > 0.85
    assert sc["decision_accuracy"] > 0.85


def test_checks_catch_planted_problems():
    batch = generate(n=60, seed=5)
    res = run(batch)
    det = evaluate(batch, res)["checks"]
    # we planted vat_mismatch, amount_mismatch, duplicate_number, unpaid
    assert det["recall"] > 0.8
    codes = {f.code for f in res.flags}
    assert "duplicate_number" in codes
    assert "vat_mismatch" in codes


def test_unpaid_invoice_is_flagged_unmatched():
    batch = generate(n=40, seed=6)
    res = run(batch)
    for number, gold_txn in batch.gold_matches.items():
        if gold_txn is None:
            assert res.matches[number].status == "unmatched"
