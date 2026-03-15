"""
Analyze and plot results from C* detection experiments.

Now reads from SQLite database, supports cross-run comparison.

Usage:
    python analyze.py                         # latest run
    python analyze.py --run 1                 # specific run
    python analyze.py --compare 1 2 3         # compare multiple runs
    python analyze.py --list                  # list all runs
    python analyze.py --anomalies             # show all anomalies across runs
    python analyze.py --db experiments.db     # custom database
"""

import os
import json
import argparse
import time
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib not installed. Install for plots: pip install matplotlib")

from storage import ExperimentStore


def list_runs(store: ExperimentStore):
    """Print all experiment runs."""
    runs = store.list_runs()
    if not runs:
        print("No runs found in database.")
        return

    print(f"\n{'='*80}")
    print(f"{'Run':>4} | {'Gens':>7} | {'Peak Fit':>9} | {'Peak f':>7} | {'Peak r':>7} | {'Peak E':>7} | {'Anom':>4} | Notes")
    print(f"{'-'*80}")
    for r in runs:
        notes = (r["notes"] or "")[:30]
        print(
            f"{r['run_id']:>4} | "
            f"{r['total_generations'] or 0:>7} | "
            f"{r['peak_fitness'] or 0:>9.3f} | "
            f"{r['peak_fractal_dim'] or 0:>7.3f} | "
            f"{r['peak_r_score'] or 0:>7.3f} | "
            f"{r['peak_entropy_ratio'] or 0:>7.4f} | "
            f"{r['anomaly_count'] or 0:>4} | "
            f"{notes}"
        )
    print(f"{'='*80}\n")


def print_summary(store: ExperimentStore, run_id: int):
    """Print detailed summary of a single run."""
    runs = store.list_runs()
    run = next((r for r in runs if r["run_id"] == run_id), None)
    if not run:
        print(f"Run #{run_id} not found.")
        return

    gens = store.get_generations(run_id)
    anomalies = store.get_anomalies(run_id)

    print(f"\nRun #{run_id}")
    if run["notes"]:
        print(f"Notes: {run['notes']}")
    if run["started_at"]:
        print(f"Started: {datetime.fromtimestamp(run['started_at']).strftime('%Y-%m-%d %H:%M')}")
    print(f"Generations: {run['total_generations'] or len(gens)}")
    print(f"\nPeak values:")
    print(f"  Fitness:       {run['peak_fitness'] or 0:.4f}")
    print(f"  Fractal dim:   {run['peak_fractal_dim'] or 0:.4f}")
    print(f"  Reflexivity:   {run['peak_r_score'] or 0:.4f}")
    print(f"  Entropy ratio: {run['peak_entropy_ratio'] or 0:.4f}")

    if anomalies:
        print(f"\nAnomalies detected: {len(anomalies)}")
        for a in anomalies:
            print(f"  Gen {a['generation']}: E-ratio={a['entropy_ratio']:.4f}, z={a['z_score']:.2f}σ")
    else:
        print("\nNo anomalies detected.")

    # show trajectory of network complexity
    metric_gens = [g for g in gens if g.get("best_genome_nodes") is not None]
    if metric_gens:
        first = metric_gens[0]
        last = metric_gens[-1]
        print(f"\nNetwork growth:")
        print(f"  Gen {first['generation']}: {first.get('best_genome_nodes', '?')} nodes, {first.get('best_genome_connections', '?')} connections")
        print(f"  Gen {last['generation']}: {last.get('best_genome_nodes', '?')} nodes, {last.get('best_genome_connections', '?')} connections")


def show_anomalies(store: ExperimentStore):
    """Show all anomalies across all runs."""
    anomalies = store.get_anomalies()
    if not anomalies:
        print("No anomalies detected across any runs.")
        return

    print(f"\n{'='*60}")
    print(f"Total anomalies across all runs: {len(anomalies)}")
    print(f"{'='*60}")
    for a in anomalies:
        ts = datetime.fromtimestamp(a["detected_at"]).strftime("%Y-%m-%d %H:%M")
        print(f"  Run #{a['run_id']} Gen {a['generation']}: E-ratio={a['entropy_ratio']:.4f}, z={a['z_score']:.2f}σ ({ts})")


def plot_run(store: ExperimentStore, run_id: int, save_path: str = "results"):
    """Generate the three key charts for a single run."""
    if not HAS_MATPLOTLIB:
        print("Skipping plots (matplotlib not available)")
        return

    gens = store.get_generations(run_id)
    metric_entries = [g for g in gens if g.get("fractal_dim") is not None]
    if not metric_entries:
        print("No metric entries to plot.")
        return

    gen_nums = [e["generation"] for e in metric_entries]
    f_vals = [e.get("fractal_dim", 0) or 0 for e in metric_entries]
    r_vals = [e.get("r_score", 0) or 0 for e in metric_entries]
    e_vals = [e.get("entropy_ratio", 0) or 0 for e in metric_entries]
    fit_vals = [e.get("best_fitness", 0) or 0 for e in metric_entries]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"C* Detection Experiment (Run #{run_id})", fontsize=14, fontweight="bold")

    # Chart 1: Fitness
    axes[0].plot(gen_nums, fit_vals, color="#2196F3", linewidth=1.0, alpha=0.8)
    axes[0].set_ylabel("Best Fitness")
    axes[0].set_title("Self-Modeling Performance")
    axes[0].grid(True, alpha=0.3)

    # Chart 2: f and r
    ax2 = axes[1]
    ln1 = ax2.plot(gen_nums, f_vals, color="#4CAF50", linewidth=1.0, alpha=0.8, label="f (fractal dim)")
    ax2.set_ylabel("Fractal Dimension", color="#4CAF50")
    ax2r = ax2.twinx()
    ln2 = ax2r.plot(gen_nums, r_vals, color="#FF9800", linewidth=1.0, alpha=0.8, label="r (reflexivity)")
    ax2r.set_ylabel("Reflexivity Score", color="#FF9800")
    lines = ln1 + ln2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left")
    ax2.set_title("Structural Evolution: Topology and Self-Reference")
    ax2.grid(True, alpha=0.3)

    # Chart 3: entropy ratio
    axes[2].plot(gen_nums, e_vals, color="#F44336", linewidth=1.0, alpha=0.8)
    axes[2].axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="architectural bound")
    axes[2].set_ylabel("Entropy Ratio")
    axes[2].set_xlabel("Generation")
    axes[2].set_title("Information-Theoretic Ratio (watching for the spike)")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.3)

    # mark anomalies
    anomalies = store.get_anomalies(run_id)
    if anomalies:
        a_gens = [a["generation"] for a in anomalies]
        a_vals = [a["entropy_ratio"] for a in anomalies]
        axes[2].scatter(a_gens, a_vals, color="red", s=100, zorder=5,
                       marker="*", label=f"{len(anomalies)} anomalies")
        axes[2].legend(loc="upper left")

    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    filepath = os.path.join(save_path, f"cstar_run{run_id}.png")
    plt.savefig(filepath, dpi=150)
    print(f"Plot saved to {filepath}")
    plt.close()


def plot_compare(store: ExperimentStore, run_ids: list, save_path: str = "results"):
    """Overlay entropy ratio curves from multiple runs."""
    if not HAS_MATPLOTLIB:
        print("Skipping plots (matplotlib not available)")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#F44336", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]

    for i, run_id in enumerate(run_ids):
        data = store.get_metric_series(run_id, "entropy_ratio")
        if data:
            gens, vals = zip(*data)
            runs = store.list_runs()
            run = next((r for r in runs if r["run_id"] == run_id), None)
            label = f"Run #{run_id}"
            if run and run["notes"]:
                label += f" ({run['notes'][:20]})"
            ax.plot(gens, vals, color=colors[i % len(colors)],
                   linewidth=1.0, alpha=0.8, label=label)

    ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.5)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Entropy Ratio")
    ax.set_title("Cross-Run Entropy Ratio Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    filepath = os.path.join(save_path, "cstar_comparison.png")
    plt.savefig(filepath, dpi=150)
    print(f"Comparison plot saved to {filepath}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze C* experiment results")
    parser.add_argument("--db", type=str, default="cstar_data.db")
    parser.add_argument("--run", type=int, default=None, help="Analyze specific run")
    parser.add_argument("--list", action="store_true", help="List all runs")
    parser.add_argument("--compare", type=int, nargs="+", help="Compare multiple runs")
    parser.add_argument("--anomalies", action="store_true", help="Show all anomalies")
    args = parser.parse_args()

    store = ExperimentStore(args.db)

    if args.list:
        list_runs(store)
    elif args.anomalies:
        show_anomalies(store)
    elif args.compare:
        plot_compare(store, args.compare)
        for rid in args.compare:
            print_summary(store, rid)
    else:
        # default: analyze latest or specified run
        if args.run is None:
            runs = store.list_runs()
            if not runs:
                print("No runs found. Run an experiment first with: python run.py")
                exit(1)
            run_id = runs[0]["run_id"]  # most recent
        else:
            run_id = args.run

        print_summary(store, run_id)
        plot_run(store, run_id)
