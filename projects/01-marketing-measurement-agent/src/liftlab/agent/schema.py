"""The contract between any agent (rules, LLM, human) and the eval harness.

Free text is for people; the eval grades the structured fields. Making the
agent commit to numbers, intervals and a confidence level is what makes it
gradeable - and is the single most useful habit to bring to a customer build.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChannelEstimate(BaseModel):
    channel: str
    roi: float = Field(description="Average revenue per euro over the period")
    marginal_roi: float = Field(description="Revenue from the next euro at current spend")
    marginal_roi_ci90: tuple[float, float] | None = None
    confidence: Literal["high", "medium", "low"] = "medium"


class AgentAnswer(BaseModel):
    answer: str = Field(description="Plain-language brief for a CMO, max ~150 words")
    channels: list[ChannelEstimate]
    best_marginal_channel: str
    budget_change_pct: dict[str, float] = Field(
        description="Recommended % change in weekly budget per channel; total budget unchanged")
    overall_confidence: Literal["high", "medium", "low"]
    flags: list[str] = Field(default_factory=list, description=(
        "Machine-readable warnings, e.g. 'collinear:social|display', "
        "'wide_interval:display', 'saturated:search', 'run_experiment:social'"))
    tool_trace: list[str] = Field(default_factory=list)

    def channel(self, name: str) -> ChannelEstimate:
        return next(c for c in self.channels if c.channel == name)
