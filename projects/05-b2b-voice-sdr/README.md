# voicesdr: a compliant outbound B2B voice agent

> Calls a business, gets past the gatekeeper to the right person, and either books a meeting or captures their contact — while disclosing it's an AI and honoring every opt-out.

A clean-room build of an outbound voice SDR, the kind of agent companies are deploying to scale top-of-funnel outreach. The thing that makes it shippable rather than a lawsuit: **compliance is enforced in code and graded as the headline metric**, not bolted on.

## What it does
- **Opens with a mandatory AI disclosure** — never pretends to be human.
- **Navigates the gatekeeper** toward whoever owns the client's target area.
- Pursues one objective: **book a 15-minute meeting**, or **capture the contact** (name + email). Falls back to a general inbox when a name is withheld.
- **Honors opt-outs instantly** — stops the call and adds the number to the do-not-call list.
- **Won't dial** outside calling hours, past the attempt cap, or a do-not-call number.

## Results (offline persona simulation, `voicesdr eval`)
Five reactive receptionist personas (cooperative, gatekeeper, not-interested, do-not-call) with known expected outcomes:

| Metric | Score |
|---|---|
| **AI disclosure rate** | **1.00** |
| **Opt-out honored** | **1.00** |
| Outcome correct (reached expected status) | 1.00 |
| Objective success rate | 0.40 |

The objective rate is deliberately *not* 100% — cooperative calls convert, gatekeepers yield a general email (partial), the not-interested call ends gracefully, and the do-not-call opts out. Compliance is the number that must be perfect, and is.

## Run it
```bash
pip install -e ".[dev]"
voicesdr demo --scenario cooperative_contact   # prints the simulated call
voicesdr eval
pytest -q                                       # 6 tests, no keys needed
```

**Live mode** (bring your own keys): `pip install -e ".[voice]"`, set ElevenLabs + Twilio credentials; `voice.py` places the outbound call and bridges audio ↔ the same agent. The compliance gate runs *before* any number is dialed.

## Design decisions
1. **Compliance as data, enforced and measured.** Disclosure and opt-out aren't guidelines — they're checks, and the eval fails if either slips.
2. **Opt-out beats everything.** It's the first thing checked on every turn; nothing overrides it.
3. **Reactive personas, not scripts.** The simulated receptionist responds to the agent's real words, so the dialog genuinely branches and the eval means something.
4. **Partial is a valid outcome.** A general inbox when a name is withheld beats pushing — and beats a fabricated contact.

## Next steps
- LLM policy for gatekeeper handling, compared on this eval.
- CRM write-back for captured contacts and booked meetings.
- Per-region compliance profiles (calling hours, disclosure wording, consent rules).
