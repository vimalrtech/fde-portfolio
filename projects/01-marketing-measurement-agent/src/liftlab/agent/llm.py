"""Claude as the analyst: same tools, same answer contract, same evals.

Needs ``pip install anthropic`` and ``ANTHROPIC_API_KEY``. The model must end
by calling ``submit_answer`` with an ``AgentAnswer``, so the output is
gradeable the same way as the rules agent. Run ``liftlab eval --agents claude``
to see whether the LLM actually beats the deterministic baseline.
"""
from __future__ import annotations

import os

from ..simulate import Dataset
from .agents import QUESTION
from .schema import AgentAnswer
from .tools import TOOL_SPECS, Session, dumps

SYSTEM = """You are a forward-deployed marketing-measurement analyst working for a CMO.
Rules:
- Use the tools; never invent a number. Every number you write must come from a tool result.
- Decide on marginal ROI (the next euro), not average ROI.
- If two channels are highly correlated or an interval is wide, say the data cannot tell, lower
  confidence, and recommend a geo experiment for that channel.
- If an experiment exists, analyse it and calibrate the model with it.
- Keep the total budget constant. Use a smaller max_change when confidence is low.
- Finish by calling submit_answer exactly once."""


class ClaudeAgent:
    name = "claude"

    def __init__(self, model: str | None = None, max_turns: int = 12, n_boot: int = 200):
        import anthropic  # optional dependency
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("LIFTLAB_MODEL", "claude-sonnet-5-5")
        self.max_turns = max_turns
        self.n_boot = n_boot

    def run(self, ds: Dataset, question: str = QUESTION) -> tuple[AgentAnswer, Session]:
        sess = Session(ds, n_boot=self.n_boot)
        tools = TOOL_SPECS + [{
            "name": "submit_answer",
            "description": "Submit the final structured answer.",
            "input_schema": AgentAnswer.model_json_schema(),
        }]
        messages = [{"role": "user", "content": question}]
        reg = sess.registry()
        for _ in range(self.max_turns):
            resp = self.client.messages.create(model=self.model, max_tokens=4000, system=SYSTEM,
                                               tools=tools, messages=messages)
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                if block.name == "submit_answer":
                    ans = AgentAnswer.model_validate(block.input)
                    ans.tool_trace = [n for n, _, _ in sess.log]
                    return ans, sess
                try:
                    out = reg[block.name](**(block.input or {}))
                except Exception as exc:  # surface tool errors to the model
                    out = {"error": str(exc)}
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": dumps(out)})
            if not results:
                messages.append({"role": "user", "content": "Call submit_answer now."})
            else:
                messages.append({"role": "user", "content": results})
        raise RuntimeError("agent did not submit an answer")
