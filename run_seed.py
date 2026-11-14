"""Run a SINGLE seed across all 6 ablation conditions (for parallel execution).

Usage:
    python run_seed.py --seed 42 --generations 500 --population 100 --group-size 5

Writes ``seed_{seed}.json`` (per-condition summaries) into the current working
directory; ``run_experiment`` also writes its own history/signals files under
``results/`` relative to CWD. Run this from a fresh output folder so results are
isolated, then merge with ``run_parallel.ps1``.
"""
import argparse
import json

from ablation_battery import CONDITIONS
from multiagent import run_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--generations", type=int, default=500)
    ap.add_argument("--population", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=5)
    args = ap.parse_args()

    out = {}
    for cond in CONDITIONS:
        name = cond["name"]
        _, _, summary = run_experiment(
            population_size=args.population,
            group_size=args.group_size,
            generations=args.generations,
            mutation_rate=0.05,
            timesteps=20,
            group_selection=cond["group_selection"],
            partial_obs=cond["partial_obs"],
            no_signal=cond["no_signal"],
            shuffle_signal=cond["shuffle_signal"],
            no_selfmodel=cond["no_selfmodel"],
            seed=args.seed,
            notes=f"ablation:{name}_seed{args.seed}",
        )
        out[name] = summary
        # incremental save so a crashed worker still leaves partial data
        with open(f"seed_{args.seed}.json", "w") as f:
            json.dump(out, f, indent=2, default=float)

    print(f"DONE seed {args.seed}")


if __name__ == "__main__":
    main()
