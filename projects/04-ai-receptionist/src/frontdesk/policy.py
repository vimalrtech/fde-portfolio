"""Deterministic dialog policy for the receptionist.

Rule + slot-filling, on purpose: it's explainable, testable without a GPU, and
it never hallucinates a booking. The ``respond`` signature (state + caller text
-> agent text) is exactly what an LLM policy would implement, so swapping in an
LLM (function-calling to fill the same slots) is a drop-in — graded on the same
eval. For a real deployment the LLM handles phrasing and the rules stay as the
guardrail on what counts as a completed booking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .schema import INTENTS, Appointment, State

INTENT_KEYWORDS = {
    "reschedule": ["reschedule", "move my", "change my appointment", "cancel"],
    "book_appointment": ["appointment", "book", "schedule", "reserve", "come in"],
    "leave_message": ["message", "pass on", "let them know", "tell him", "tell her"],
    "reach_person": ["speak to", "talk to", "connect me", "put me through", "reach"],
    "faq": ["hours", "open", "close", "address", "where are you", "parking", "price", "cost", "how much"],
}


@dataclass
class BusinessConfig:
    name: str = "Meridian Dental"
    faq: dict[str, str] = field(default_factory=lambda: {
        "hours": "We're open Monday to Friday, 8am to 6pm.",
        "address": "We're at 12 Harbour Street, second floor.",
        "parking": "There's paid parking in the building garage.",
        "price": "A check-up is 80 euros; I can book you in if you'd like.",
    })
    departments: dict[str, list[str]] = field(default_factory=lambda: {
        "billing": ["bill", "invoice", "payment", "refund"],
        "sales": ["quote", "new patient", "pricing", "sign up"],
        "support": ["problem", "complaint", "help", "issue"],
    })


def detect_intent(text: str) -> str:
    t = text.lower()
    for intent, kws in INTENT_KEYWORDS.items():
        if any(k in t for k in kws):
            return intent
    return "other"


def _faq_answer(cfg: BusinessConfig, text: str) -> str | None:
    t = text.lower()
    keys = {"hours": ["hour", "open", "close"], "address": ["address", "where"],
            "parking": ["parking", "park"], "price": ["price", "cost", "how much", "fee"]}
    for key, kws in keys.items():
        if any(k in t for k in kws):
            return cfg.faq.get(key)
    return None


class Receptionist:
    def __init__(self, cfg: BusinessConfig | None = None):
        self.cfg = cfg or BusinessConfig()
        self.state = State()

    def greet(self) -> str:
        return f"Thanks for calling {self.cfg.name}, this is the virtual receptionist. How can I help?"

    def respond(self, text: str) -> str:
        s = self.state
        if s.intent is None:
            s.intent = detect_intent(text)

        if s.intent in ("book_appointment", "reschedule"):
            return self._book(text)
        if s.intent == "leave_message":
            return self._message(text)
        if s.intent == "faq":
            return self._faq(text)
        if s.intent == "reach_person":
            return self._route(text)

        # unknown -> hand to a human rather than guess
        s.handed_off = True
        s.done = True
        return "Let me put you through to a colleague who can help with that."

    # -- flows ---------------------------------------------------------------
    def _book(self, text: str) -> str:
        a: Appointment = self.state.appt
        # the slot we were waiting on gets filled by this utterance
        if a.name is None and self.state.intent and text and not _is_trigger(text):
            a.name = text.strip()
            return "Thanks. What's the reason for your visit?"
        if a.name is None:
            return "Sure, I can book that. Could I take your name?"
        if a.reason is None:
            a.reason = text.strip()
            return "Got it. What day and time works best for you?"
        if a.preferred_time is None:
            a.preferred_time = text.strip()
            self.state.done = True
            return (f"Perfect — I've booked {a.name} for {a.reason} on {a.preferred_time}. "
                    "You'll get a confirmation shortly. Anything else?")
        self.state.done = True
        return "You're all set. Have a good day!"

    def _message(self, text: str) -> str:
        s = self.state
        if s.message_for is None:
            # try to capture target from first utterance, else ask
            s.message_for = _extract_person(text) or None
            if s.message_for is None:
                return "Of course. Who is the message for?"
            return f"Sure, a message for {s.message_for}. What would you like me to pass on?"
        if s.message_body is None:
            s.message_body = text.strip()
            s.done = True
            return f"I've noted that for {s.message_for} and will pass it on. Anything else?"
        s.done = True
        return "Thanks, I've got it."

    def _faq(self, text: str) -> str:
        # caller closing out takes priority over trying to answer another question
        toks = set(text.lower().replace(",", " ").replace(".", " ").split())
        if {"no", "nothing", "bye", "thanks", "thank"} & toks or "that's all" in text.lower():
            self.state.done = True
            return "Happy to help. Have a good day!"
        ans = _faq_answer(self.cfg, text)
        if ans is None:
            self.state.handed_off = True
            self.state.done = True
            return "Let me connect you to someone who can answer that precisely."
        return f"{ans} Is there anything else?"

    def _route(self, text: str) -> str:
        t = text.lower()
        for dept, kws in self.cfg.departments.items():
            if dept in t or any(k in t for k in kws):
                self.state.routed_to = dept
                self.state.done = True
                return f"Connecting you to our {dept} team now."
        # couldn't tell which team -> ask once, else hand off
        if self.state.routed_to is None and not self.state.handed_off:
            self.state.handed_off = True
            self.state.done = True
            return "I'll put you through to a colleague who can direct your call."
        return "Connecting you now."


def _is_trigger(text: str) -> bool:
    return detect_intent(text) in INTENTS and detect_intent(text) != "other" \
        and any(k in text.lower() for k in INTENT_KEYWORDS["book_appointment"]
                + INTENT_KEYWORDS["reschedule"])


def _extract_person(text: str) -> str | None:
    t = text.lower()
    for marker in ["message for ", "for dr ", "for doctor ", "for "]:
        if marker in t:
            after = text[t.index(marker) + len(marker):].strip().split(" about ")[0]
            return after.strip(" .") or None
    return None
