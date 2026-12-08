"""Grade the pipeline against the generator's answer key.

Three questions:
* extraction - did we read the fields correctly? (per-field accuracy)
* reconciliation - did we match invoices to payments correctly? (precision/recall)
* checks - did we catch the problems that were planted? (detection recall)
"""
from __future__ import annotations

from .generate import Batch
from .pipeline import Result
from .schema import MONEY_FIELDS, SCALAR_FIELDS


def _eq(f, gold, pred) -> bool:
    if pred is None:
        return False
    if f in MONEY_FIELDS:
        try:
            return round(float(gold), 2) == round(float(pred), 2)
        except (TypeError, ValueError):
            return False
    return str(gold).strip().lower() == str(pred).strip().lower()


def extraction_accuracy(batch: Batch, res: Result) -> dict:
    per_field = {f: 0 for f in SCALAR_FIELDS}
    n = 0
    for doc_id, gold in batch.gold_by_doc.items():
        inv = res.invoices[doc_id]
        n += 1
        for f in SCALAR_FIELDS:
            if _eq(f, getattr(gold, f), getattr(inv, f)):
                per_field[f] += 1
    overall = sum(per_field.values()) / (n * len(SCALAR_FIELDS)) if n else 0.0
    return {"n": n, "field_accuracy": round(overall, 4),
            "per_field": {f: round(per_field[f] / n, 4) for f in SCALAR_FIELDS}}


def reconciliation_scores(batch: Batch, res: Result) -> dict:
    tp = fp = fn = correct = total = 0
    for number, gold_txn in batch.gold_matches.items():
        m = res.matches.get(number)
        if m is None:
            continue
        total += 1
        predicted_match = m.status in ("matched", "ambiguous")
        gold_has = gold_txn is not None
        if predicted_match and gold_has and m.txn_id == gold_txn:
            correct += 1
        elif not predicted_match and not gold_has:
            correct += 1
        if predicted_match and gold_has and m.txn_id == gold_txn:
            tp += 1
        elif predicted_match and (not gold_has or m.txn_id != gold_txn):
            fp += 1
        elif not predicted_match and gold_has:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": total, "decision_accuracy": round(correct / total, 4) if total else 0.0,
            "match_precision": round(precision, 4), "match_recall": round(recall, 4),
            "match_f1": round(f1, 4)}


def check_detection(batch: Batch, res: Result) -> dict:
    raised = {(f.invoice_number, f.code) for f in res.flags}
    # an unpaid invoice is "detected" when we predicted it unmatched
    unmatched = {m.invoice_number for m in res.matches.values() if m.status == "unmatched"}
    caught = 0
    detail: dict[str, str] = {}
    for number, code in batch.planted_flags:
        hit = (number, code) in raised or (code == "unpaid" and number in unmatched)
        caught += hit
        detail[f"{number}:{code}"] = "caught" if hit else "MISSED"
    return {"planted": len(batch.planted_flags), "caught": caught,
            "recall": round(caught / len(batch.planted_flags), 4) if batch.planted_flags else 1.0,
            "detail": detail}


def evaluate(batch: Batch, res: Result) -> dict:
    return {"extraction": extraction_accuracy(batch, res),
            "reconciliation": reconciliation_scores(batch, res),
            "checks": check_detection(batch, res)}
