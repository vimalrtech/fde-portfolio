"""The outbound agent's dialog policy.

It opens with a mandatory AI disclosure, navigates the gatekeeper toward the
right person, and pursues one objective: book a meeting, or capture the contact
(name + email) of whoever handles the client's area. It honours an opt-out the
instant it hears one, and it never pretends to be human.
"""
from __future__ import annotations

import re

from .compliance import ComplianceConfig, is_opt_out
from .schema import CallOutcome, Prospect

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


class OutboundAgent:
    def __init__(self, prospect: Prospect, objective: str, client: str = "Northwind Analytics",
                 cfg: ComplianceConfig | None = None):
        self.p = prospect
        self.objective = objective
        self.client = client
        self.cfg = cfg or ComplianceConfig()
        self.out = CallOutcome(prospect=prospect.business, objective=objective, status="failed")
        self.asked_person = False
        self.proposed_time = False
        self.asked_email = False
        self.done = False

    def opening(self) -> str:
        self.out.disclosed_ai = True   # disclosure is in this line, always first
        return (f"Hi, this is an AI assistant calling on behalf of {self.client}. "
                f"I'll be quick — I'm trying to reach whoever handles {self.p.area} at "
                f"{self.p.business}. Could you point me in the right direction?")

    def respond(self, text: str) -> str:
        # opt-out always wins, immediately
        if is_opt_out(text):
            self.cfg.do_not_call.add(self.p.phone)
            self.out.opted_out = True
            self.out.status = "opted_out"
            self.out.reasons.append("caller asked not to be called; added to do-not-call")
            self.done = True
            return "Understood — I'll remove you from our list and won't call again. Sorry to bother you."

        # capture anything useful the caller volunteered
        email = _EMAIL_RE.search(text)
        if email:
            self.out.contact_email = email.group(0)
        name = _extract_name(text)
        if name and not self.out.contact_name:
            self.out.contact_name = name

        if self.objective == "get_contact":
            return self._pursue_contact(text)
        return self._pursue_meeting(text)

    # -- objectives ----------------------------------------------------------
    def _pursue_contact(self, text: str) -> str:
        if self.out.contact_name and self.out.contact_email:
            self.out.status = "success"
            self.done = True
            return (f"That's everything — {self.out.contact_name} at {self.out.contact_email}. "
                    "Thanks very much for your help!")
        if self.out.contact_name and not self.out.contact_email:
            return f"Thank you. And what's the best email for {self.out.contact_name}?"
        if _is_refusal(text):
            if self.out.contact_email:
                self.out.status = "partial"
                self.done = True
                return "No problem — I'll follow up by email. Thanks for your time."
            if self.asked_email:
                self.out.status = "failed"
                self.done = True
                return "No problem at all — thanks for your time, and have a good day."
            self.asked_email = True
            return "No problem at all. Is there a general email I could send a short note to?"
        self.asked_person = True
        return f"Thanks — who would be the best person for {self.p.area}, and how can I reach them?"

    def _pursue_meeting(self, text: str) -> str:
        if _agrees(text) and self.proposed_time:
            self.out.meeting_time = _extract_time(text) or "the proposed slot"
            self.out.status = "success"
            self.done = True
            return f"Great — I'll send a calendar invite for {self.out.meeting_time}. Thank you!"
        if _is_refusal(text):
            if self.out.contact_email:
                self.out.status = "partial"
                self.done = True
                return "Understood — I'll send a short note by email instead. Thanks for your time."
            if self.asked_email:
                self.out.status = "failed"
                self.done = True
                return "Understood — I won't take more of your time. Thank you."
            self.asked_email = True
            return "Totally understand. Could I get an email to send a one-paragraph summary?"
        self.proposed_time = True
        return (f"I'd love to set up a 15-minute call with whoever owns {self.p.area}. "
                "Would sometime early next week work — say Tuesday at 3pm?")


# -- light parsing -----------------------------------------------------------
def _extract_name(text: str) -> str | None:
    for m in ["that's ", "that would be ", "speak to ", "ask for ", "this is "]:
        if m in text.lower():
            after = text[text.lower().index(m) + len(m):]
            words = re.findall(r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)?", after)
            if words:
                return words[0]
    return None


def _extract_time(text: str) -> str | None:
    m = re.search(r"(mon|tues|wednes|thurs|fri)day.*?\d{1,2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm)", text, re.I)
    return m.group(0) if m else None


def _agrees(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ["sure", "sounds good", "that works", "yes", "ok", "okay", "works for"])


def _is_refusal(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ["not interested", "no thanks", "can't give", "cannot give",
                                "won't", "not able", "policy", "busy"])
