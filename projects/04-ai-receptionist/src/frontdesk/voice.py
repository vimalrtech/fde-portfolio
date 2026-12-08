"""Voice + email adapters. These turn a live channel into the text turns the
policy already handles. Kept thin and import-light so the tested core needs no
keys; live mode needs ElevenLabs (speech) + Twilio (telephony), bring your own.

Flow for a phone call:
    Twilio webhook (caller audio) -> ElevenLabs STT -> Receptionist.respond(text)
    -> ElevenLabs TTS -> audio back to Twilio.
"""
from __future__ import annotations

import os

from .policy import Receptionist


def transcribe(audio_bytes: bytes, model: str = "scribe_v1") -> str:
    """ElevenLabs speech-to-text. Needs ELEVENLABS_API_KEY."""
    from elevenlabs.client import ElevenLabs
    client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
    return client.speech_to_text.convert(model_id=model, file=audio_bytes).text


def synthesize(text: str, voice_id: str = "Rachel") -> bytes:
    """ElevenLabs text-to-speech -> audio bytes."""
    from elevenlabs.client import ElevenLabs
    client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
    return b"".join(client.text_to_speech.convert(voice_id=voice_id, text=text))


def build_twilio_app(cfg=None):
    """A minimal FastAPI app exposing the Twilio voice webhook. Each call gets its
    own Receptionist; turns are driven by Twilio <Gather> speech results."""
    from fastapi import FastAPI, Request
    from fastapi.responses import Response

    app = FastAPI()
    sessions: dict[str, Receptionist] = {}

    def twiml(say: str, gather: bool = True) -> str:
        inner = (f'<Gather input="speech" action="/voice" method="POST" speechTimeout="auto">'
                 f'<Say>{say}</Say></Gather>') if gather else f'<Say>{say}</Say><Hangup/>'
        return f'<?xml version="1.0" encoding="UTF-8"?><Response>{inner}</Response>'

    @app.post("/voice")
    async def voice(request: Request):
        form = await request.form()
        sid = form.get("CallSid", "default")
        agent = sessions.get(sid)
        if agent is None:
            agent = sessions[sid] = Receptionist(cfg)
            return Response(twiml(agent.greet()), media_type="application/xml")
        reply = agent.respond(form.get("SpeechResult", ""))
        done = agent.state.done
        if done:
            sessions.pop(sid, None)
        return Response(twiml(reply, gather=not done), media_type="application/xml")

    return app
