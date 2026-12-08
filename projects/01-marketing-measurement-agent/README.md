# liftlab: a marketing-measurement agent graded against the truth

> **The customer question:** "Which channels are actually driving revenue, how sure are you, and how should we move next quarter's budget?"
>
> **The problem with answering it:** real marketing data never shows you the true ROI, so nobody can check whether a model, or an AI agent, got it right.

liftlab solves that the way you would on a customer deployment. It **builds a world where the answer is known**, runs agents on the same tools a real analyst would use, and **grades every answer** on accuracy, calibration, budget outcome, honesty about uncertainty, and whether each number can be traced to a tool.

![headline](reports/figures/headline.png)

## Results (12 scenarios, `liftlab eval`)

| | Naive regression | MMM agent | MMM agent + geo-test calibration |
|---|---|---|---|
| Picks the right "next euro" channel ↑ | **0%** | 83% | 83% |
| Channel ranking (Spearman) ↑ | −0.63 | 0.78 | 0.78 |
| Marginal-ROI error ↓ | 1217% | 37% | 37% |
| 90% interval coverage (target 90%) | n/a | 83% | 83% |
| **Budget regret** ↓ (0 = ideal plan) | **2.56** | **0.33** | 0.34 |
| Says "can't tell" on confounded channels ↑ | 0% | 67% | 67% |
| Numbers grounded in tool output ↑ | 100% | 100% | 100% |

**How to read it:**
- A budget regret of 2.56 means the naive plan doesn't just miss the gain, it **loses revenue**: it ends up 1.56× the available gain *below* doing nothing. Regressing revenue on raw spend ignores carry-over and saturation, so money gets pulled from video, the channel with long carry-over that is actually under-invested.
- The MMM agent captures about two thirds of the best possible gain, and it shrinks its bets (25% cap instead of 50%) when the data is weak.
- **Calibration with the geo test didn't move the needle, and that's the right result.** The simulated tests are small, so their own intervals are wide, and a calibration weighted by the test's standard error should mostly ignore them. The lesson for the customer is to run a bigger test, not to trust the model more.
- Coverage of 83% against a 90% target means the intervals are a bit narrow. The cause is known (curve parameters come from a grid, see `mmm.py`), and it's listed under "next steps".

## What's inside

```
src/liftlab/
  simulate.py      synthetic multi-geo world with a hidden answer key (ROI, marginal ROI, true lift)
  transforms.py    adstock (carry-over) + Hill saturation
  mmm.py           MMM: grid-searched curves, bounded least squares, block bootstrap, experiment calibration
  geolift.py       synthetic-control geo test with placebo-in-time intervals
  optimize.py      budget reallocation with per-channel guardrails
  agent/
    schema.py      AgentAnswer: the structured contract every agent must return
    tools.py       the tool layer + audit log (shared by every agent)
    agents.py      NaiveAgent (baseline) and AnalystAgent (deterministic plan)
    llm.py         ClaudeAgent: same tools, same contract, Claude does the reasoning
  evals/           scenario suite, metrics, report generator
reports/REPORT.md  full eval report (generated)
```

## Run it

```bash
pip install -e ".[dev]"            # add ,llm for the Claude agent
liftlab demo --scenario collinear --show-truth
liftlab eval                        # ~2 min, writes reports/
pytest -q

# LLM mode (bring your own key)
pip install -e ".[llm]" && export ANTHROPIC_API_KEY=...
liftlab eval --agents analyst claude
```

## Design decisions

1. **Evals before the agent.** The harness and its answer key came first, so every later change (prompt, model, method) gets a number instead of a debate.
2. **Structured output contract.** Agents must commit to numbers, intervals, a confidence level and machine-readable flags. Free text is for the CMO; the JSON is what gets checked.
3. **Groundedness check.** Every number in the prose has to match a tool output. That catches the most damaging LLM failure in analytics, which is a confident made-up figure.
4. **A deterministic baseline next to the LLM.** If Claude can't beat a well-built rules agent on the same eval, the customer doesn't need the LLM for this step.
5. **Guardrails a customer would actually accept.** Total budget stays fixed, each channel moves by at most a set amount, and the cap tightens as confidence drops.
6. **Marginal ROI, not average ROI.** Average ROI from an MMM is an extrapolation to zero spend, and it's often wrong for saturated channels like search here. Budget decisions only need the slope at current spend.

## Next steps (what I'd do in week 2 at a customer)
- Bayesian MMM (PyMC-Marketing / Meridian) with lift tests as priors; compare on this same harness
- Power analysis tool: "how big must the geo test be to cut the interval in half?"
- Run the Claude agent over the suite and publish the LLM-vs-rules comparison
- Connectors for Meta / Google Ads exports in place of the simulator
