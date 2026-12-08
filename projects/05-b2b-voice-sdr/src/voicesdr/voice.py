"""Outbound voice adapter (live mode, bring your own keys).

Places the call via Twilio, streams caller audio through ElevenLabs STT into the
agent, and speaks the agent's replies via ElevenLabs TTS. The dialog policy and
the compliance gate are unchanged — this only bridges audio to text.
"""
from __future__ import annotations

import os

from .agent import OutboundAgent
from .compliance import ComplianceConfig, callable_now
from .schema import Prospect


def place_call(prospect: Prospect, objective: str, from_number: str, hour: int,
               attempts: int, cfg: ComplianceConfig | None = None):
    """Start an outbound call — only if the compliance gate allows it."""
    cfg = cfg or ComplianceConfig()
    ok, reason = callable_now(prospect, cfg, hour, attempts)
    if not ok:
        return {"status": "not_called", "reason": reason}

    from twilio.rest import Client
    client = Client(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])
    # the TwiML endpoint drives turns through OutboundAgent, same as the sim
    call = client.calls.create(to=prospect.phone, from_=from_number,
                               url=os.environ["VOICE_WEBHOOK_URL"])
    return {"status": "dialing", "sid": call.sid}


def synthesize(text: str, voice_id: str = "Rachel") -> bytes:
    from elevenlabs.client import ElevenLabs
    client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
    return b"".join(client.text_to_speech.convert(voice_id=voice_id, text=text))
