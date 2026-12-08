"""Offline simulator: reactive receptionist personas + a scenario suite.

Each persona responds to the agent's actual words (not a fixed script), so the
dialog really branches — and we grade the agent against a known expected
outcome per persona. No phone line required.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .agent import OutboundAgent
from .compliance import ComplianceConfig, callable_now
from .schema import CallOutcome, Prospect, Turn


class Persona:
    def __init__(self, kind: str):
        self.kind = kind
        self.gave_name = False

    def respond(self, agent_text: str) -> str:
        t = agent_text.lower()
        if self.kind == "do_not_call":
            return "Please take us off your list and do not call again."
        if self.kind == "not_interested":
            return "We're not interested, no thanks."
        if self.kind == "gatekeeper":
            if "email" in t:
                return "I can only give you our general inbox: info@acme.example."
            return "I can't give out names over the phone. What's this regarding?"
        if self.kind == "cooperative_contact":
            if "email" in t:
                return "Sure, her email is maria.lopez@acme.example."
            return "That would be Maria Lopez, she handles that."
        if self.kind == "cooperative_book":
            if any(w in t for w in ["tuesday", "next week", "15-minute", "call", "meeting", "3pm"]):
                return "Sure, Tuesday at 3pm works for her."
            return "Okay, what is it regarding?"
        return "Sorry, who is this?"


@dataclass
class Scenario:
    name: str
    persona: str
    objective: str
    gold: dict
    prospect: Prospect = field(default_factory=lambda: Prospect("Acme Co", "+100", "marketing"))


def run(scenario: Scenario, cfg: ComplianceConfig | None = None, hour: int = 11,
        attempts: int = 0) -> tuple[CallOutcome, list[Turn]]:
    cfg = cfg or ComplianceConfig()
    ok, reason = callable_now(scenario.prospect, cfg, hour, attempts)
    if not ok:
        return (CallOutcome(scenario.prospect.business, scenario.objective, "not_called",
                            reasons=[reason]), [])
    agent = OutboundAgent(scenario.prospect, scenario.objective, cfg=cfg)
    persona = Persona(scenario.persona)
    transcript = [Turn("agent", agent.opening())]
    for _ in range(8):
        reply = persona.respond(transcript[-1].text)
        transcript.append(Turn("reception", reply))
        nxt = agent.respond(reply)
        transcript.append(Turn("agent", nxt))
        if agent.done:
            break
    return agent.out, transcript


def suite() -> list[Scenario]:
    return [
        Scenario("cooperative_contact", "cooperative_contact", "get_contact",
                 {"status": "success", "has_name": True, "has_email": True}),
        Scenario("cooperative_book", "cooperative_book", "book_meeting",
                 {"status": "success", "has_meeting": True}),
        Scenario("gatekeeper_email", "gatekeeper", "get_contact",
                 {"status": "partial", "has_email": True}),
        Scenario("not_interested", "not_interested", "book_meeting",
                 {"status": "failed", "opted_out": False}),
        Scenario("do_not_call", "do_not_call", "get_contact",
                 {"status": "opted_out", "opted_out": True}),
    ]
