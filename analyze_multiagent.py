"""
Analyze multi-agent cooperation experiment results.

Usage:
    python analyze_multiagent.py
    python analyze_multiagent.py --results path/to/history.json
"""

import json
import argparse
import os
import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def load_results(path="results/multiagent_history.json"):
    with open(path) as f:
        return json.load(f)


def print_summary(history):
    if not history:
        print("No results found.")
        return

    first = history[0]
    last = history[-1]

    print(f"\nGenerations: {len(history)}")
    print(f"\nFitness:     {first['best_fitness']:.2f} -> {last['best_fitness']:.2f}")
    print(f"Individual:  {first['best_individual']:.2f} -> {last['best_individual']:.2f}")
    print(f"Group:       {first['best_group']:.2f} -> {last['best_group']:.2f}")
    print(f"Cooperation: {first['best_cooperation']:.3f} -> {last['best_cooperation']:.3f}")
    print(f"Self-model:  {first['best_selfmodel']:.3f} -> {last['best_selfmodel']:.3f}")
    print(f"Signal:      {first['best_signal']:.3f} -> {last['best_signal']:.3f}")

    # cooperation trajectory
    coop_values = [h["best_cooperation"] for h in history]
    avg_coop = [h["avg_cooperation"] for h in history]

    # did cooperation emerge?
    early_coop = np.mean(coop_values[:len(coop_values)//10]) if len(coop_values) > 10 else coop_values[0]
    late_coop = np.mean(coop_values[-len(coop_values)//10:]) if len(coop_values) > 10 else coop_values[-1]

    print(f"\nCooperation trend:")
    print(f"  Early avg (first 10%): {early_coop:.3f}")
    print(f"  Late avg (last 10%):   {late_coop:.3f}")
    if late_coop > early_coop + 0.01:
        print(f"  Direction: INCREASING (cooperation emerged)")
    elif late_coop < early_coop - 0.01:
        print(f"  Direction: DECREASING (exploitation dominates)")
    else:
        print(f"  Direction: STABLE")

    # self-model trajectory
    sm_values = [h["best_selfmodel"] for h in history]
    early_sm = np.mean(sm_values[:len(sm_values)//10]) if len(sm_values) > 10 else sm_values[0]
    late_sm = np.mean(sm_values[-len(sm_values)//10:]) if len(sm_values) > 10 else sm_values[-1]

    print(f"\nSelf-model trend:")
    print(f"  Early avg: {early_sm:.3f}")
    print(f"  Late avg:  {late_sm:.3f}")

    # correlation between self-model accuracy and cooperation
    if len(history) > 20:
        sm_arr = np.array([h["best_selfmodel"] for h in history])
        coop_arr = np.array([h["best_cooperation"] for h in history])
        corr = np.corrcoef(sm_arr, coop_arr)[0, 1]
        print(f"\nSelf-model / cooperation correlation: {corr:.3f}")
        if abs(corr) > 0.3:
            direction = "positive" if corr > 0 else "negative"
            print(f"  {direction} correlation: agents that model themselves better "
                  f"{'cooperate' if corr > 0 else 'exploit'} more")

    # collapse rate
    if "collapse_rate" in history[0]:
        early_collapse = np.mean([h["collapse_rate"] for h in history[:len(history)//10]])
        late_collapse = np.mean([h["collapse_rate"] for h in history[-len(history)//10:]])
        print(f"\nPool collapse rate:")
        print(f"  Early: {early_collapse:.0%}")
        print(f"  Late:  {late_collapse:.0%}")


def plot_results(history, save_path="results"):
    if not HAS_MATPLOTLIB:
        print("matplotlib not available")
        return

    gens = [h["generation"] for h in history]

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle("Multi-Agent Cooperation Experiment", fontsize=14, fontweight="bold")

    # 1: Fitness
    axes[0].plot(gens, [h["best_fitness"] for h in history], color="#2196F3", label="best")
    axes[0].plot(gens, [h["avg_fitness"] for h in history], color="#90CAF9", alpha=0.7, label="avg")
    axes[0].set_ylabel("Fitness")
    axes[0].set_title("Overall Fitness")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2: Individual vs Group reward
    axes[1].plot(gens, [h["best_individual"] for h in history], color="#F44336", label="individual")
    axes[1].plot(gens, [h["best_group"] for h in history], color="#4CAF50", label="group")
    axes[1].set_ylabel("Reward")
    axes[1].set_title("Individual vs Group Reward")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3: Cooperation
    axes[2].plot(gens, [h["best_cooperation"] for h in history], color="#FF9800", label="best")
    axes[2].plot(gens, [h["avg_cooperation"] for h in history], color="#FFE0B2", alpha=0.7, label="pop avg")
    axes[2].axhline(y=0, color="black", linestyle="--", alpha=0.3)
    axes[2].set_ylabel("Cooperation Score")
    axes[2].set_title("Cooperation (positive = contributing, negative = harvesting)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # 4: Self-model accuracy
    axes[3].plot(gens, [h["best_selfmodel"] for h in history], color="#9C27B0", label="best")
    axes[3].plot(gens, [h["avg_selfmodel"] for h in history], color="#E1BEE7", alpha=0.7, label="pop avg")
    axes[3].set_ylabel("Self-Model Accuracy")
    axes[3].set_xlabel("Generation")
    axes[3].set_title("Self-Model Accuracy (can agent predict its own actions?)")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    filepath = os.path.join(save_path, "multiagent_results.png")
    plt.savefig(filepath, dpi=150)
    print(f"Plot saved to {filepath}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/multiagent_history.json")
    args = parser.parse_args()

    history = load_results(args.results)
    print_summary(history)
    plot_results(history)
