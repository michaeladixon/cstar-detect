"""
Noise Gradient Sweep

Varies signal corruption from 0% to 100% to find the phase transition
where cooperation collapses. This produces the key figure for the paper.

Usage:
    python noise_sweep.py
    python noise_sweep.py --seeds 5 --generations 500
    python noise_sweep.py --levels 0.0 0.1 0.2 0.3 0.4 0.5 0.75 1.0
"""

import json
import os
import time
import numpy as np
from multiagent import run_experiment

DEFAULT_LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0]


def run_sweep(levels=None, generations=500, population=100, group_size=5, n_seeds=1):
    if levels is None:
        levels = DEFAULT_LEVELS

    total_runs = len(levels) * n_seeds
    print(f"{'='*70}")
    print(f"  NOISE GRADIENT SWEEP")
    print(f"  {len(levels)} noise levels x {n_seeds} seed(s) = {total_runs} runs")
    print(f"  Levels: {[f'{l:.0%}' for l in levels]}")
    print(f"  {generations} generations | {population} agents | groups of {group_size}")
    print(f"{'='*70}\n")

    all_results = {}
    total_start = time.time()
    run_count = 0

    for level in levels:
        seed_results = []

        for seed in range(n_seeds):
            run_count += 1
            seed_val = seed + 42

            print(f"\n{'─'*70}")
            print(f"  [{run_count}/{total_runs}] noise={level:.0%} (seed {seed_val})")
            print(f"{'─'*70}")

            try:
                _, _, summary = run_experiment(
                    population_size=population,
                    group_size=group_size,
                    generations=generations,
                    mutation_rate=0.05,
                    timesteps=20,
                    group_selection=True,
                    partial_obs=True,
                    noise_level=level,
                    seed=seed_val,
                    notes=f"noise_{level:.2f}_seed{seed_val}",
                )
                summary["noise_level"] = level
                seed_results.append(summary)

            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()
                seed_results.append(None)

        all_results[f"{level:.2f}"] = seed_results

    total_elapsed = time.time() - total_start

    # print results table
    print_sweep_table(levels, all_results, total_elapsed, n_seeds)

    # save
    os.makedirs("results", exist_ok=True)
    serializable = {}
    for k, v in all_results.items():
        serializable[k] = [r for r in v if r is not None]
    with open("results/noise_sweep.json", "w") as f:
        json.dump(serializable, f, indent=2, default=float)
    print(f"\n  Full results: results/noise_sweep.json")

    return all_results


def avg(results, key, default=0.0):
    vals = [r.get(key, default) for r in results if r is not None and key in r]
    return np.mean(vals) if vals else default


def std(results, key, default=0.0):
    vals = [r.get(key, default) for r in results if r is not None and key in r]
    return np.std(vals) if len(vals) > 1 else 0.0


def print_sweep_table(levels, all_results, elapsed, n_seeds):
    print(f"\n\n{'='*80}")
    print(f"  NOISE GRADIENT RESULTS (total time: {elapsed:.0f}s)")
    print(f"{'='*80}")

    if n_seeds > 1:
        header = f"  {'Noise':>6}  {'Cooperation':>14}  {'Self-Model':>14}  {'Group Rwd':>14}  {'Collapse':>10}  {'Listen MI':>14}"
    else:
        header = f"  {'Noise':>6}  {'Cooperation':>11}  {'Self-Model':>11}  {'Group Rwd':>11}  {'Collapse':>8}  {'Listen MI':>11}"
    print(header)
    print(f"  {'─'*len(header)}")

    # track for phase transition detection
    cooperation_values = []
    collapse_values = []

    for level in levels:
        key = f"{level:.2f}"
        results = all_results.get(key, [])
        valid = [r for r in results if r is not None]

        if not valid:
            print(f"  {level:>5.0%}   FAILED")
            continue

        c = avg(valid, "final_cooperation")
        s = avg(valid, "final_selfmodel")
        g = avg(valid, "final_group_reward")
        col = avg(valid, "collapse_rate")
        l = avg(valid, "listener_sensitivity", 0)

        cooperation_values.append((level, c))
        collapse_values.append((level, col))

        if n_seeds > 1:
            c_std = std(valid, "final_cooperation")
            s_std = std(valid, "final_selfmodel")
            g_std = std(valid, "final_group_reward")
            l_std = std(valid, "listener_sensitivity", 0)
            print(f"  {level:>5.0%}  {c:>7.3f}±{c_std:<5.2f}  {s:>7.2f}±{s_std:<5.1f}  {g:>7.2f}±{g_std:<5.1f}  {col:>8.0%}  {l:>7.3f}±{l_std:<5.3f}")
        else:
            print(f"  {level:>5.0%}  {c:>11.3f}  {s:>11.2f}  {g:>11.2f}  {col:>8.0%}  {l:>11.3f}")

    # detect phase transition
    print(f"\n  {'─'*60}")
    print(f"  PHASE TRANSITION ANALYSIS")
    print(f"  {'─'*60}")

    if len(cooperation_values) >= 3:
        # find largest drop in cooperation between adjacent noise levels
        max_drop = 0
        transition_level = None
        for i in range(len(cooperation_values) - 1):
            level_a, coop_a = cooperation_values[i]
            level_b, coop_b = cooperation_values[i + 1]
            drop = coop_a - coop_b
            if drop > max_drop:
                max_drop = drop
                transition_level = (level_a, level_b)

        if transition_level and max_drop > 0.1:
            print(f"  Largest cooperation drop: {max_drop:.3f}")
            print(f"  Between noise {transition_level[0]:.0%} and {transition_level[1]:.0%}")
            print(f"  ** Phase transition at ~{(transition_level[0] + transition_level[1])/2:.0%} noise **")
        else:
            print(f"  No clear phase transition detected")

        # find first noise level where collapse > 0
        first_collapse = None
        for level, col in collapse_values:
            if col > 0.05:
                first_collapse = level
                break
        if first_collapse is not None:
            print(f"  First significant collapse at: {first_collapse:.0%} noise")
        else:
            print(f"  No pool collapse at any noise level")

    # cooperation at extremes
    if cooperation_values:
        clean = cooperation_values[0][1]
        noisy = cooperation_values[-1][1]
        print(f"\n  Clean signal cooperation:  {clean:.3f}")
        print(f"  Full noise cooperation:    {noisy:.3f}")
        print(f"  Degradation:               {clean - noisy:.3f}")

    print(f"\n{'='*80}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Noise Gradient Sweep")
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--levels", type=float, nargs="+", default=None,
                        help="Noise levels to test (default: 0 0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.5 0.75 1.0)")
    args = parser.parse_args()

    run_sweep(
        levels=args.levels,
        generations=args.generations,
        population=args.population,
        group_size=args.group_size,
        n_seeds=args.seeds,
    )
