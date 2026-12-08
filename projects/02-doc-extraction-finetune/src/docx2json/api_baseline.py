"""Optional frontier-model baseline, so the write-up can say 'the fine-tuned 1.5B
reaches X% of a frontier model at Y% of the cost'. Needs an API key; skipped
cleanly if the SDK or key is missing.
"""
from __future__ import annotations

import os

from .prompts import SYSTEM, user_prompt

# Approx USD per 1M tokens, for the cost comparison in the report. Update freely.
PRICING = {
    "claude-sonnet-5-5": {"in": 3.0, "out": 15.0},
    "gpt-5.1": {"in": 2.5, "out": 10.0},
}


class AnthropicExtractor:
    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 400):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.in_tok = 0
        self.out_tok = 0

    def predict(self, texts: list[str], **_) -> list[str]:
        out = []
        for t in texts:
            resp = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                messages=[{"role": "user", "content": user_prompt(t)}])
            self.in_tok += resp.usage.input_tokens
            self.out_tok += resp.usage.output_tokens
            out.append("".join(b.text for b in resp.content if b.type == "text"))
        return out

    def cost_usd(self) -> float:
        p = PRICING.get(self.model, {"in": 0.0, "out": 0.0})
        return round(self.in_tok / 1e6 * p["in"] + self.out_tok / 1e6 * p["out"], 4)


def available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
