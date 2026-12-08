"""Types for the AI receptionist.

The design is channel-agnostic: a conversation is a list of turns, and the
dialog policy works on text. Voice (ElevenLabs + Twilio) and email are adapters
that turn a channel into text turns and back, so the same tested policy drives
a phone call, an email thread, or the offline simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# what the caller wants
INTENTS = ("book_appointment", "reschedule", "leave_message", "faq", "reach_person", "other")


@dataclass
class Turn:
    speaker: str   # "caller" | "agent"
    text: str


@dataclass
class Appointment:
    name: str | None = None
    reason: str | None = None
    preferred_time: str | None = None

    def complete(self) -> bool:
        return all([self.name, self.reason, self.preferred_time])


@dataclass
class State:
    intent: str | None = None
    appt: Appointment = field(default_factory=Appointment)
    message_for: str | None = None
    message_body: str | None = None
    routed_to: str | None = None
    handed_off: bool = False
    done: bool = False


@dataclass
class Outcome:
    """What actually happened on the call - the thing the eval grades."""
    intent: str | None
    booked: Appointment | None
    message_for: str | None
    routed_to: str | None
    handed_off: bool

    @classmethod
    def from_state(cls, s: State) -> "Outcome":
        return cls(intent=s.intent,
                   booked=s.appt if s.appt.complete() else None,
                   message_for=s.message_for, routed_to=s.routed_to,
                   handed_off=s.handed_off)
