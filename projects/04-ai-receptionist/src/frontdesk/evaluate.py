"""Grade the receptionist over the scenario suite.

Metrics:
* intent_accuracy   - did it understand what the caller wanted?
* task_success      - did the call end in the right outcome (booked / routed /
                      message taken / correctly handed off)?
* containment       - share of calls it handled without a human, among those it
                      should have handled itself (the number that drives ROI).
"""
from __future__ import annotations

from .schema import Outcome
from .simulate import Scenario, run, suite


def grade(scenario: Scenario, outcome: Outcome) -> dict:
    g = scenario.gold
    intent_ok = outcome.intent == g["intent"]
    success = intent_ok
    if "booked" in g:
        success = success and (bool(outcome.booked) == g["booked"])
    if "routed_to" in g:
        success = success and (outcome.routed_to == g["routed_to"])
    if "message_for_contains" in g:
        success = success and bool(outcome.message_for
                                   and g["message_for_contains"] in outcome.message_for.lower())
    if "handed_off" in g:
        success = success and (outcome.handed_off == g["handed_off"])
    return {"scenario": scenario.name, "intent_ok": intent_ok, "success": success,
            "should_contain": not g.get("handed_off", False), "handed_off": outcome.handed_off}


def evaluate() -> dict:
    rows = [grade(s, run(s)[0]) for s in suite()]
    n = len(rows)
    containable = [r for r in rows if r["should_contain"]]
    contained = [r for r in containable if not r["handed_off"]]
    return {
        "n": n,
        "intent_accuracy": round(sum(r["intent_ok"] for r in rows) / n, 3),
        "task_success": round(sum(r["success"] for r in rows) / n, 3),
        "containment": round(len(contained) / len(containable), 3) if containable else 1.0,
        "rows": rows,
    }
