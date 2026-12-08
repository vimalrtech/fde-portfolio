"""The eval suite: worlds where we know the answer, chosen to break things.

* clean       - well-behaved data; any decent method should do fine
* noisy       - 2.5x the noise; tests whether intervals widen honestly
* collinear   - social and display always flighted together; the right answer
                is "the data can't separate these", not a confident number
* experiment  - a geo-lift test exists; tests whether the agent uses it
"""
from __future__ import annotations

from ..simulate import Dataset, simulate


def suite(size: str = "full") -> list[tuple[str, Dataset]]:
    n = {"smoke": 1, "full": 3}[size]
    out: list[tuple[str, Dataset]] = []
    for i in range(n):
        out.append(("clean", simulate(seed=100 + i, name=f"clean-{i}")))
        out.append(("noisy", simulate(seed=200 + i, noise=0.10, name=f"noisy-{i}")))
        out.append(("collinear", simulate(seed=300 + i, collinear=("social", "display"),
                                          name=f"collinear-{i}")))
        ch = ("video", "search", "social")[i % 3]
        out.append(("experiment", simulate(seed=400 + i, experiment_channel=ch,
                                           name=f"experiment-{ch}-{i}")))
    return out
