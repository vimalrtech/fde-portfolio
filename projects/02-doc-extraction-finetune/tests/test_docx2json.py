"""Offline tests: data generation, metrics, and report plumbing. No GPU/torch."""
import json
from pathlib import Path

import pytest

from docx2json.data import build, load_jsonl
from docx2json.evaluate import score_predictions, write_report
from docx2json.generate import dataset, make_invoice
from docx2json.metrics import extract_json, score_row
from docx2json.prompts import target_json
from docx2json.schema import Invoice
import random


def test_generated_invoice_is_internally_consistent():
    for text, inv in dataset(50, seed=1):
        assert abs(sum(li.amount for li in inv.line_items) - inv.subtotal) < 0.02
        assert abs(inv.subtotal + inv.tax_amount - inv.total_amount) < 0.02
        assert len(inv.invoice_date) == 10 and inv.invoice_date[4] == "-"
        assert inv.vendor_name in text  # vendor is actually present to extract


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here is the result: {"a": 2} hope that helps') == {"a": 2}
    assert extract_json("not json at all") is None
    assert extract_json("") is None


def test_gold_completion_scores_perfectly():
    _, inv = make_invoice(random.Random(3))
    s = score_row(inv, target_json(inv))
    assert s.json_valid and s.record_exact
    assert s.field_accuracy == 1.0 and s.line_item_f1 == 1.0


def test_broken_output_scores_zero():
    _, inv = make_invoice(random.Random(4))
    s = score_row(inv, "sorry, I could not read the invoice")
    assert not s.json_valid and not s.record_exact
    assert s.field_accuracy == 0.0


def test_wrong_date_format_fails_that_field_only():
    _, inv = make_invoice(random.Random(5))
    d = inv.model_dump()
    d["invoice_date"] = "14/03/2026"  # right day, wrong (non-ISO) format
    s = score_row(inv, json.dumps(d))
    assert s.per_field["invoice_date"] is False
    assert s.per_field["total_amount"] is True
    assert not s.record_exact


def test_money_compared_to_the_cent():
    _, inv = make_invoice(random.Random(6))
    d = inv.model_dump()
    d["total_amount"] = float(inv.total_amount) + 0.004  # rounds to same cent
    assert score_row(inv, json.dumps(d)).per_field["total_amount"] is True


def test_aggregate_over_mixed_predictions():
    rows = dataset(10, seed=7)
    targets = [inv for _, inv in rows]
    preds = [target_json(inv) if i % 2 == 0 else "garbage"
             for i, (_, inv) in enumerate(rows)]
    agg = score_predictions(targets, preds)
    assert agg["n"] == 10
    assert agg["record_exact_match"] == 0.5
    assert 0.0 < agg["field_accuracy"] < 1.0


def test_build_and_report_roundtrip(tmp_path):
    build(tmp_path, n_train=10, n_val=5, n_test=8)
    rows = load_jsonl(tmp_path / "test.jsonl")
    assert len(rows) == 8 and "messages" in rows[0]
    targets = [Invoice(**r["target"]) for r in rows]
    results = {"base": score_predictions(targets, ["" for _ in rows]),
               "finetuned": score_predictions(targets, [r["completion"] for r in rows])}
    out = write_report(results, tmp_path / "reports")
    assert out.exists()
    assert (tmp_path / "reports" / "figures" / "headline.png").exists()
    assert results["finetuned"]["record_exact_match"] == 1.0
