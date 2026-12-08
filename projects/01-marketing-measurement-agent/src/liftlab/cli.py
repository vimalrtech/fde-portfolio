"""Command line: ``liftlab demo`` and ``liftlab eval``."""
from __future__ import annotations

import argparse
import json


def main(argv=None):
    p = argparse.ArgumentParser(prog="liftlab")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="answer the CMO question on one simulated dataset")
    d.add_argument("--scenario", choices=["clean", "noisy", "collinear", "experiment"], default="experiment")
    d.add_argument("--agent", choices=["naive", "analyst", "claude"], default="analyst")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--show-truth", action="store_true")

    e = sub.add_parser("eval", help="grade agents on the scenario suite")
    e.add_argument("--agents", nargs="+", default=["naive", "analyst_uncal", "analyst"])
    e.add_argument("--size", choices=["smoke", "full"], default="full")
    e.add_argument("--n-boot", type=int, default=200)
    e.add_argument("--out", default="reports")

    a = p.parse_args(argv)
    if a.cmd == "demo":
        from .evals.metrics import score
        from .evals.run import make_agents
        from .simulate import simulate
        kw = {"clean": {}, "noisy": {"noise": 0.10}, "collinear": {"collinear": ("social", "display")},
              "experiment": {"experiment_channel": "video"}}[a.scenario]
        ds = simulate(seed=a.seed, **kw)
        agent = make_agents([{"analyst": "analyst"}.get(a.agent, a.agent)], 200)[0]
        ans, sess = agent.run(ds.public())
        print(ans.answer, "\n")
        print(json.dumps(ans.model_dump(exclude={"answer"}), indent=1))
        if a.show_truth:
            print("\nTRUE marginal ROI:", {k: round(v, 3) for k, v in ds.truth["mroi"].items()})
            print("Score:", json.dumps(score(ans, sess, ds), indent=1))
    else:
        from .evals.run import run
        run(a.agents, a.size, a.n_boot, a.out)


if __name__ == "__main__":
    main()
