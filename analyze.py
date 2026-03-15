"""
Analyze and plot results from C* detection experiment.

Generates three key charts:
1. Fitness over generations (are agents getting better at self-modeling?)
2. f and r over generations (is the topology becoming more fractal/reflexive?)
3. Entropy ratio over generations (THE chart - looking for the spike)

Usage:
    python analyze.py                         # default results path
    python analyze.py --results path/to/log   # custom path
"""

import os
import json
import argparse
import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib not installed. Install it for plots: pip install matplotlib")


def load_results(path: str = "results/metrics_log.json") -> list:
    with open(path) as f:
        return json.load(f)


def print_summary(history: list):
    """Print text summary of the run."""
    if not history:
        print("No results found.")
        return

    print(f"\nTotal generations logged: {len(history)}")

    # find best fitness
    best = max(history, key=lambda e: e.get("best_fitness", 0))
    print(f"Peak fitness: {best['best_fitness']:.4f} at generation {best['generation']}")

    # find entries with metrics
    metric_entries = [e for e in history if "fractal_dim" in e]
    if metric_entries:
        last = metric_entries[-1]
        print(f"\nLatest metrics (gen {last['generation']}):")
        print(f"  Fractal dimension (f): {last.get('fractal_dim', 0):.4f}")
        print(f"  Reflexivity score (r): {last.get('r_score', 0):.4f}")
        print(f"    depth: {last.get('r_depth', 0)}")
        print(f"    cycle nesting: {last.get('r_cycle_nesting', 0)}")
        print(f"    feedback fraction: {last.get('r_feedback_fraction', 0):.3f}")
        print(f"  Entropy ratio: {last.get('entropy_ratio', 0):.4f}")
        print(f"  Output entropy: {last.get('output_entropy', 0):.4f}")

        # peak values
        peak_f = max(metric_entries, key=lambda e: e.get("fractal_dim", 0))
        peak_r = max(metric_entries, key=lambda e: e.get("r_score", 0))
        peak_e = max(metric_entries, key=lambda e: e.get("entropy_ratio", 0))

        print(f"\nPeak values:")
        print(f"  f = {peak_f['fractal_dim']:.4f} at gen {peak_f['generation']}")
        print(f"  r = {peak_r['r_score']:.4f} at gen {peak_r['generation']}")
        print(f"  E-ratio = {peak_e['entropy_ratio']:.4f} at gen {peak_e['generation']}")

    # check for anomalies
    ratios = [e["entropy_ratio"] for e in metric_entries if "entropy_ratio" in e]
    if len(ratios) > 50:
        from metrics.entropy import detect_discontinuity
        events = detect_discontinuity(ratios)
        if events:
            print(f"\nDISCONTINUITIES DETECTED: {len(events)}")
            for ev in events:
                print(f"  Gen ~{ev['generation'] * 5}: ratio={ev['ratio']:.4f}, z={ev['z_score']:.2f}σ")
        else:
            print("\nNo entropy ratio discontinuities detected.")


def plot_results(history: list, save_path: str = "results"):
    """Generate the three key charts."""
    if not HAS_MATPLOTLIB:
        print("Skipping plots (matplotlib not available)")
        return

    metric_entries = [e for e in history if "fractal_dim" in e]
    if not metric_entries:
        print("No metric entries to plot.")
        return

    gens = [e["generation"] for e in metric_entries]
    f_vals = [e.get("fractal_dim", 0) for e in metric_entries]
    r_vals = [e.get("r_score", 0) for e in metric_entries]
    e_vals = [e.get("entropy_ratio", 0) for e in metric_entries]
    fit_vals = [e.get("best_fitness", 0) for e in metric_entries]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("C* Detection Experiment", fontsize=14, fontweight="bold")

    # Chart 1: Fitness
    axes[0].plot(gens, fit_vals, color="#2196F3", linewidth=1.0, alpha=0.8)
    axes[0].set_ylabel("Best Fitness")
    axes[0].set_title("Self-Modeling Performance")
    axes[0].grid(True, alpha=0.3)

    # Chart 2: f and r
    ax2 = axes[1]
    ln1 = ax2.plot(gens, f_vals, color="#4CAF50", linewidth=1.0, alpha=0.8, label="f (fractal dim)")
    ax2.set_ylabel("Fractal Dimension", color="#4CAF50")
    ax2r = ax2.twinx()
    ln2 = ax2r.plot(gens, r_vals, color="#FF9800", linewidth=1.0, alpha=0.8, label="r (reflexivity)")
    ax2r.set_ylabel("Reflexivity Score", color="#FF9800")
    lines = ln1 + ln2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left")
    ax2.set_title("Structural Evolution: Topology and Self-Reference")
    ax2.grid(True, alpha=0.3)

    # Chart 3: THE chart - entropy ratio
    axes[2].plot(gens, e_vals, color="#F44336", linewidth=1.0, alpha=0.8)
    axes[2].axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="architectural bound")
    axes[2].set_ylabel("Entropy Ratio")
    axes[2].set_xlabel("Generation")
    axes[2].set_title("Information-Theoretic Ratio (watching for the spike)")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.3)

    # mark any detected anomalies
    if len(e_vals) > 50:
        from metrics.entropy import detect_discontinuity
        events = detect_discontinuity(e_vals)
        if events:
            event_gens = [gens[min(ev["generation"], len(gens) - 1)] for ev in events]
            event_vals = [ev["ratio"] for ev in events]
            axes[2].scatter(event_gens, event_vals, color="red", s=100, zorder=5,
                          marker="*", label=f"{len(events)} anomalies")
            axes[2].legend(loc="upper left")

    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    filepath = os.path.join(save_path, "cstar_results.png")
    plt.savefig(filepath, dpi=150)
    print(f"Plot saved to {filepath}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze C* experiment results")
    parser.add_argument("--results", type=str, default="results/metrics_log.json")
    args = parser.parse_args()

    history = load_results(args.results)
    print_summary(history)
    plot_results(history)
