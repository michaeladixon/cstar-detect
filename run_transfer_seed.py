"""Run ONE seed of the transfer/perturbation causal test (for parallel execution).

Usage:
    python run_transfer_seed.py --seed 42 --generations 500 --population 100 --group-size 5

Writes ``transfer_seed_{seed}.json`` (clean / removed / corrupted metrics for the
frozen evolved population) into the current working directory.
"""
import argparse
import json

from multiagent import run_transfer_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--generations", type=int, default=500)
    ap.add_argument("--population", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=5)
    args = ap.parse_args()

    result = run_transfer_experiment(
        population_size=args.population,
        group_size=args.group_size,
        generations=args.generations,
        seed=args.seed,
        notes=f"transfer_seed{args.seed}",
    )

    with open(f"transfer_seed_{args.seed}.json", "w") as f:
        json.dump(result, f, indent=2, default=float)

    print(f"DONE transfer seed {args.seed}")


if __name__ == "__main__":
    main()
