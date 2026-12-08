"""Offline conversation simulator + scenario suite with a known answer key.

Each scenario is a scripted caller (a list of utterances) plus the outcome we
expect. Running the policy over the script end-to-end lets us grade the agent
without placing a real call - the same discipline as the other projects.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .policy import BusinessConfig, Receptionist
from .schema import Outcome, Turn


@dataclass
class Scenario:
    name: str
    script: list[str]                 # caller utterances, in order
    gold: dict                        # expected outcome fields
    config: BusinessConfig = field(default_factory=BusinessConfig)


def run(scenario: Scenario) -> tuple[Outcome, list[Turn]]:
    agent = Receptionist(scenario.config)
    transcript = [Turn("agent", agent.greet())]
    for utterance in scenario.script:
        transcript.append(Turn("caller", utterance))
        reply = agent.respond(utterance)
        transcript.append(Turn("agent", reply))
        if agent.state.done:
            break
    return Outcome.from_state(agent.state), transcript


def suite() -> list[Scenario]:
    return [
        Scenario("book_appointment",
                 ["Hi, I'd like to book an appointment", "Jane Miller", "a check-up",
                  "Thursday at 10am"],
                 {"intent": "book_appointment", "booked": True, "handed_off": False}),
        Scenario("reschedule",
                 ["I need to reschedule my appointment", "Tom Lee", "a cleaning", "Friday 2pm"],
                 {"intent": "reschedule", "booked": True, "handed_off": False}),
        Scenario("faq_hours",
                 ["What are your opening hours?", "No, that's all"],
                 {"intent": "faq", "booked": False, "handed_off": False}),
        Scenario("route_billing",
                 ["Can you connect me to billing about an invoice?"],
                 {"intent": "reach_person", "routed_to": "billing", "handed_off": False}),
        Scenario("leave_message",
                 ["I'd like to leave a message for Dr Keller", "Please call me back about my results"],
                 {"intent": "leave_message", "message_for_contains": "keller", "handed_off": False}),
        Scenario("unknown_handoff",
                 ["I have an unusual legal question about a dispute"],
                 {"intent": "other", "handed_off": True}),
    ]
