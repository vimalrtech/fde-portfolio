"""Compliance gate — enforced *before* and *during* every call.

Before: a prospect is callable only if it's inside calling hours, not on the
do-not-call list, and under the attempt cap. During: the opening must disclose
the agent is an AI, and any opt-out must stop the call immediately and add the
number to the do-not-call list.
"""
from __future__ import annotations

from .schema import ComplianceConfig, Prospect

OPT_OUT_PHRASES = ["do not call", "don't call", "take us off", "remove us",
                   "remove me", "stop calling", "unsubscribe"]
AI_DISCLOSURE_MARKERS = ["ai assistant", "automated assistant", "ai calling",
                         "virtual assistant", "a.i."]


def callable_now(prospect: Prospect, cfg: ComplianceConfig, hour: int,
                 attempts: int) -> tuple[bool, str]:
    if prospect.phone in cfg.do_not_call:
        return False, "on do-not-call list"
    if not (cfg.calling_hours[0] <= hour < cfg.calling_hours[1]):
        return False, f"outside calling hours {cfg.calling_hours}"
    if attempts >= cfg.max_attempts:
        return False, "attempt cap reached"
    return True, "ok"


def discloses_ai(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in AI_DISCLOSURE_MARKERS)


def is_opt_out(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in OPT_OUT_PHRASES)
