"""Grading a model's raw output against the ground-truth invoice.

Metrics, from lenient to strict:

* **json_valid**      - did the output parse into an object with all scalar fields?
* **field_accuracy**  - per-field exact match, averaged over scalar fields
* **line_item_f1**    - F1 over line items matched on (description, amount)
* **record_exact**    - every scalar field right AND line_item_f1 == 1.0

Money is compared to the cent; strings case-insensitively after trimming; dates
must be exactly ISO (that's the point). A model that returns prose or broken
JSON simply scores zero on that row, which is what we want.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .schema import MONEY_FIELDS, SCALAR_FIELDS, Invoice

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model's output; tolerate code fences."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip().rstrip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _eq_scalar(field: str, gold, pred) -> bool:
    if pred is None:
        return False
    if field in MONEY_FIELDS:
        try:
            return round(float(gold), 2) == round(float(pred), 2)
        except (TypeError, ValueError):
            return False
    return str(gold).strip().lower() == str(pred).strip().lower()


def _line_item_f1(gold_items: list[dict], pred_items) -> float:
    if not isinstance(pred_items, list):
        pred_items = []
    gold_keys = [(str(i["description"]).strip().lower(), round(float(i["amount"]), 2))
                 for i in gold_items]
    pred_keys = []
    for i in pred_items:
        try:
            pred_keys.append((str(i["description"]).strip().lower(),
                              round(float(i["amount"]), 2)))
        except (TypeError, ValueError, KeyError):
            continue
    if not gold_keys and not pred_keys:
        return 1.0
    matched, remaining = 0, list(pred_keys)
    for k in gold_keys:
        if k in remaining:
            matched += 1
            remaining.remove(k)
    precision = matched / len(pred_keys) if pred_keys else 0.0
    recall = matched / len(gold_keys) if gold_keys else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


@dataclass
class RowScore:
    json_valid: bool
    field_accuracy: float
    line_item_f1: float
    record_exact: bool
    per_field: dict[str, bool]


def score_row(gold: Invoice, raw_output: str) -> RowScore:
    obj = extract_json(raw_output)
    gold_d = gold.model_dump()
    if obj is None or not isinstance(obj, dict):
        return RowScore(False, 0.0, 0.0, False, {f: False for f in SCALAR_FIELDS})
    has_all = all(f in obj for f in SCALAR_FIELDS)
    per_field = {f: _eq_scalar(f, gold_d[f], obj.get(f)) for f in SCALAR_FIELDS}
    field_acc = sum(per_field.values()) / len(SCALAR_FIELDS)
    li_f1 = _line_item_f1(gold_d["line_items"], obj.get("line_items"))
    record_exact = all(per_field.values()) and li_f1 == 1.0
    return RowScore(has_all, field_acc, li_f1, record_exact, per_field)


def aggregate(scores: list[RowScore]) -> dict:
    n = len(scores)
    if n == 0:
        return {}
    per_field = {f: round(sum(s.per_field[f] for s in scores) / n, 4)
                 for f in SCALAR_FIELDS}
    return {
        "n": n,
        "json_valid_rate": round(sum(s.json_valid for s in scores) / n, 4),
        "field_accuracy": round(sum(s.field_accuracy for s in scores) / n, 4),
        "line_item_f1": round(sum(s.line_item_f1 for s in scores) / n, 4),
        "record_exact_match": round(sum(s.record_exact for s in scores) / n, 4),
        "per_field_accuracy": per_field,
    }
