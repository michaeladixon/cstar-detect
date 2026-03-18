"""
Ablation Battery for Multi-Agent Communication Experiment

Runs 6 conditions sequentially, each 500 generations:
1. BASELINE: partial obs + group selection (the full system)
2. NO SIGNAL: partial obs + group selection, communication disabled
3. SHUFFLED SIGNAL: partial obs + group selection, signals randomized
4. NO SELF-MODEL: partial obs + group selection, self-model disabled
5. INDIVIDUAL SELECTION: partial obs + individual selection
6. FULL OBSERVABILITY: full obs + group selection

Prints comparison table at the end showing which mechanisms
are causally necessary for cooperation and communication.

Usage:
    python ablation_battery.py
    python ablation_battery.py --generations 200 --population 50  # quick test
    python ablation_battery.py --seeds 5  # multiple seeds per condition
"""

import time
import json
import os
import numpy as np
from multiagent import run_experiment


# ── Conditions ─────────────────────────────────────────────────────

CONDITIONS = [
    {
        "name": "baseline",
        "notes": "ablation:baseline",
        "partial_obs": True,
        "group_selection": True,
        "no_signal": False,
        "shuffle_signal": False,
        "no_selfmodel": False,
    },
    {
        "name": "no_signal",
        "notes": "ablation:no_signal",
        "partial_obs": True,
        "group_selection": True,
        "no_signal": True,
        "shuffle_signal": False,
        "no_selfmodel": False,
    },
    {
        "name": "shuffled_signal",
        "notes": "ablation:shuffled_signal",
        "partial_obs": True,
        "group_selection": True,
        "no_signal": False,
        "shuffle_signal": True,
        "no_selfmodel": False,
    },
    {
        "name": "no_selfmodel",
        "notes": "ablation:no_selfmodel",
        "partial_obs": True,
        "group_selection": True,
        "no_signal": False,
        "shuffle_signal": False,
        "no_selfmodel": True,
    },
    {
        "name": "individual_selection",
        "notes": "ablation:individual_selection",
        "partial_obs": True,
        "group_selection": False,
        "no_signal": False,
        "shuffle_signal": False,
        "no_selfmodel": False,
    },
    {
        "name": "full_observability",
        "notes": "ablation:full_observability",
        "partial_obs": False,
        "group_selection": True,
        "no_signal": False,
        "shuffle_signal": False,
        "no_selfmodel": False,
    },
]


def run_battery(generations=500, population=100, group_size=5, n_seeds=1):
    """Run all ablation conditions and collect results."""
    all_results = {}
    total_start = time.time()
    total_runs = len(CONDITIONS) * n_seeds

    print(f"{'='*70}")
    print(f"  ABLATION BATTERY")
    print(f"  {len(CONDITIONS)} conditions x {n_seeds} seed(s) = {total_runs} runs")
    print(f"  {generations} generations | {population} agents | groups of {group_size}")
    print(f"{'='*70}\n")

    run_count = 0
    for cond in CONDITIONS:
        seed_results = []

        for seed in range(n_seeds):
            run_count += 1
            seed_val = seed + 42  # deterministic seeds starting at 42

            print(f"\n{'─'*70}")
            print(f"  [{run_count}/{total_runs}] {cond['name']} (seed {seed_val})")
            print(f"{'─'*70}")

            try:
                _, _, summary = run_experiment(
                    population_size=population,
                    group_size=group_size,
                    generations=generations,
                    mutation_rate=0.05,
                    timesteps=20,
                    group_selection=cond["group_selection"],
                    partial_obs=cond["partial_obs"],
                    no_signal=cond["no_signal"],
                    shuffle_signal=cond["shuffle_signal"],
                    no_selfmodel=cond["no_selfmodel"],
                    seed=seed_val,
                    notes=f"{cond['notes']}_seed{seed_val}",
                )
                seed_results.append(summary)

            except Exception as e:
                print(f"  ERROR: {e}")
                seed_results.append(None)

        all_results[cond["name"]] = seed_results

    total_elapsed = time.time() - total_start

    # print comparison table
    print_comparison_table(all_results, total_elapsed)

    # save raw results
    os.makedirs("results", exist_ok=True)
    serializable = {}
    for name, results in all_results.items():
        serializable[name] = [r for r in results if r is not None]
    with open("results/ablation_results.json", "w") as f:
        json.dump(serializable, f, indent=2, default=float)
    print(f"\n  Full results: results/ablation_results.json")

    return all_results


def avg_metric(results, key, default=0.0):
    """Average a metric across seeds, handling missing data."""
    vals = [r.get(key, default) for r in results if r is not None and key in r]
    if not vals:
        return default
    return np.mean(vals)


def std_metric(results, key, default=0.0):
    """Std dev of a metric across seeds."""
    vals = [r.get(key, default) for r in results if r is not None and key in r]
    if len(vals) < 2:
        return 0.0
    return np.std(vals)


def print_comparison_table(all_results, elapsed):
    """Print the ablation comparison table."""
    print(f"\n\n{'='*90}")
    print(f"  ABLATION RESULTS (total time: {elapsed:.0f}s)")
    print(f"{'='*90}")

    # header
    metrics = [
        ("Cooperation", "final_cooperation"),
        ("Self-Model", "final_selfmodel"),
        ("Group Rwd", "final_group_reward"),
        ("Collapse", "collapse_rate"),
        ("Listen MI", "listener_sensitivity"),
        ("World MI", "signal_world_mi"),
    ]

    header = f"  {'Condition':<22}"
    for label, _ in metrics:
        header += f" {label:>10}"
    print(header)
    print(f"  {'─'*22}" + "─" * (11 * len(metrics)))

    # baseline values for comparison
    baseline_results = all_results.get("baseline", [])

    for cond_name in [c["name"] for c in CONDITIONS]:
        results = all_results.get(cond_name, [])
        if not results or all(r is None for r in results):
            print(f"  {cond_name:<22}  FAILED")
            continue

        valid = [r for r in results if r is not None]
        row = f"  {cond_name:<22}"

        for label, key in metrics:
            val = avg_metric(valid, key)
            std = std_metric(valid, key)

            if len(valid) > 1:
                row += f" {val:>8.3f}±{std:.1f}"
            else:
                row += f" {val:>10.3f}"

        # mark if this is baseline
        if cond_name == "baseline":
            row += "  ← BASELINE"

        print(row)

    # interpretation
    print(f"\n  {'─'*70}")
    print(f"  INTERPRETATION")
    print(f"  {'─'*70}")

    baseline = all_results.get("baseline", [None])
    baseline_valid = [r for r in baseline if r is not None]

    if baseline_valid:
        b_coop = avg_metric(baseline_valid, "final_cooperation")
        b_listen = avg_metric(baseline_valid, "listener_sensitivity", 0)
        b_self = avg_metric(baseline_valid, "final_selfmodel")

        for cond in CONDITIONS:
            if cond["name"] == "baseline":
                continue
            results = all_results.get(cond["name"], [])
            valid = [r for r in results if r is not None]
            if not valid:
                continue

            c_coop = avg_metric(valid, "final_cooperation")
            c_listen = avg_metric(valid, "listener_sensitivity", 0)
            c_self = avg_metric(valid, "final_selfmodel")

            effects = []
            if c_coop < b_coop - 0.5:
                effects.append("cooperation degraded")
            if c_listen < b_listen - 0.1:
                effects.append("listening degraded")
            if c_self < b_self * 0.5:
                effects.append("self-model degraded")
            if not effects:
                effects.append("no significant change")

            print(f"  {cond['name']}: {', '.join(effects)}")

    print(f"\n{'='*90}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ablation Battery")
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=1,
                        help="Number of random seeds per condition")
    args = parser.parse_args()

    run_battery(
        generations=args.generations,
        population=args.population,
        group_size=args.group_size,
        n_seeds=args.seeds,
    )
