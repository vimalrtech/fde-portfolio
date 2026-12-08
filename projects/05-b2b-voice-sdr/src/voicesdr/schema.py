"""Types for the outbound B2B voice agent.

Compliance is modelled as data, not an afterthought: every call records whether
the agent disclosed it was an AI and whether an opt-out was honoured, and those
are graded like any other metric. An outbound caller that can't prove it
disclosed and respected opt-outs is a legal liability, so the system treats
those as first-class outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

OBJECTIVES = ("book_meeting", "get_contact")


@dataclass
class Prospect:
    business: str
    phone: str
    area: str = "marketing"          # the function the client wants to reach


@dataclass
class ComplianceConfig:
    require_ai_disclosure: bool = True
    calling_hours: tuple[int, int] = (9, 17)     # local hours, inclusive start
    max_attempts: int = 2
    do_not_call: set[str] = field(default_factory=set)   # phone numbers


@dataclass
class CallOutcome:
    prospect: str
    objective: str
    status: str                      # success | partial | failed | opted_out | not_called
    disclosed_ai: bool = False
    contact_name: str | None = None
    contact_email: str | None = None
    meeting_time: str | None = None
    opted_out: bool = False
    reasons: list[str] = field(default_factory=list)


@dataclass
class Turn:
    speaker: str                     # "agent" | "reception"
    text: str
