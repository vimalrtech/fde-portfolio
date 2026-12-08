# frontdesk: an AI receptionist for a small business

> Answer every call and email, book appointments, route to the right team, take messages — and hand off to a human the moment it's out of depth.

A clean-room build (synthetic data, no client specifics) of the kind of front-office automation small businesses are buying right now. The design choice that makes it trustworthy: **one tested text dialog policy**, with voice and email as thin adapters on top — so the phone agent, the email agent, and the offline test all run the *same* logic.

## What it does
- **Understands intent** (book, reschedule, FAQ, reach a person, leave a message) and fills the slots a booking needs — name, reason, time — before it confirms anything.
- **Routes** callers to the right department, and **takes a message** when no one's available.
- **Hands off to a human** instead of guessing when the request is out of scope. Never invents a booking.
- Runs over **voice** (ElevenLabs speech-to-text + text-to-speech, Twilio telephony) or **email**, or in an **offline simulator** for testing.

## Results (offline scenario suite, `frontdesk eval`)
Graded on six scripted calls with known expected outcomes:

| Metric | Score |
|---|---|
| Intent accuracy | 1.00 |
| Task success (right outcome) | 1.00 |
| Containment (handled without a human, when it should) | 1.00 |

Containment is the number a business cares about — the share of calls handled end-to-end without a human — balanced against *correct* hand-offs when the agent is out of depth.

## Run it
```bash
pip install -e ".[dev]"
frontdesk demo --scenario book_appointment   # prints the call transcript + outcome
frontdesk eval
pytest -q                                     # 5 tests, no keys needed
```

**Live phone mode** (bring your own keys): `pip install -e ".[voice]"`, set `ELEVENLABS_API_KEY`, point a Twilio number's voice webhook at the FastAPI app in `voice.py`. The call drives the same `Receptionist` policy.

## Design decisions
1. **Channel-agnostic core.** The policy works on text turns; voice/email are adapters. One thing to test, three ways to deploy.
2. **Rules + slots, not a free-running LLM.** Explainable, testable, and it *cannot* confirm a booking with missing details. An LLM drops into the same `respond()` interface for nicer phrasing, with the rules kept as the guardrail.
3. **Hand off, don't hallucinate.** Out-of-scope calls go to a human — the safe failure mode for a customer-facing agent.
4. **Graded offline.** Every scenario has a known expected outcome, so changes get a number before anything touches a real phone line.

## Next steps
- LLM policy behind the same interface, compared on this eval.
- Calendar + CRM integration for real availability and message delivery.
- Barge-in / interruption handling for the voice channel.
