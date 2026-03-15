"""
C* Detection Experiment - Main Runner

Evolves a population of small recurrent networks under selection
pressure that rewards self-modeling. Measures fractal dimension,
reflexivity depth, and entropy ratio every generation. Logs everything.
Watches for discontinuities.

Usage:
    python run.py                          # 10,000 generations, default config
    python run.py --generations 50000      # longer run
    python run.py --checkpoint gen_5000    # resume from checkpoint
    python run.py --workers 8             # explicit worker count (default: cpu_count - 1)
"""

import os
import sys
import json
import time
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import neat

from metrics.fractal import fractal_dimension
from metrics.reflexivity import reflexivity_depth
from metrics.entropy import entropy_ratio, output_entropy, detect_discontinuity
from evolution.fitness import PredictOwnOutput, StateChangeDetection, MirrorTest


# ── Config ──────────────────────────────────────────────────────────

OUTPUT_DIR = "results"
CHECKPOINT_DIR = "checkpoints"
LOG_INTERVAL = 10       # print summary every N generations
SAVE_INTERVAL = 100     # checkpoint every N generations
MEASURE_INTERVAL = 5    # run full metrics every N generations (expensive)
N_WORKERS = max(1, (multiprocessing.cpu_count() or 1) - 1)  # leave 1 core for main process


# ── Fitness Evaluation ──────────────────────────────────────────────

# task instances (shared across evaluations for consistency)
# On Windows (spawn), worker processes re-import this module and recreate these.
# Fixed seed (42) ensures determinism across all workers.
task_predict = PredictOwnOutput(input_dim=4, response_dim=2, n_trials=20)
task_mirror = MirrorTest(input_dim=4, n_trials=20)


def _eval_genome_worker(args):
    """
    Top-level worker function — must be at module scope to be picklable.
    Returns the full evaluation tuple so the main process can update
    genome attributes that NEAT's built-in ParallelEvaluator would drop.
    """
    genome_id, genome, config = args
    net = neat.nn.RecurrentNetwork.create(genome, config)

    fitness_predict, outputs_predict = task_predict.evaluate(net)
    fitness_mirror, outputs_mirror = task_mirror.evaluate(net)
    combined = 0.7 * fitness_predict + 0.3 * fitness_mirror

    return genome_id, combined, outputs_predict, {
        "predict": fitness_predict,
        "mirror": fitness_mirror,
    }


def _make_evaluate_genomes(pool):
    """
    Returns an evaluate_genomes function that uses the given pool.
    Using a closure avoids module-level mutable state.
    """
    def evaluate_genomes(genomes, config):
        genome_map = {gid: g for gid, g in genomes}
        args = [(gid, g, config) for gid, g in genomes]

        if pool is None:
            # serial fallback (--workers 1)
            results = [_eval_genome_worker(a) for a in args]
        else:
            results = list(pool.map(_eval_genome_worker, args))

        for gid, fitness, outputs, components in results:
            g = genome_map[gid]
            g.fitness = fitness
            g._outputs = outputs
            g._fitness_components = components

    return evaluate_genomes


# ── Metrics Reporter ────────────────────────────────────────────────

class CStarReporter(neat.reporting.BaseReporter):
    """
    Custom NEAT reporter that computes and logs C* metrics every generation.
    This is the measurement harness.
    """

    def __init__(self):
        self.generation = 0
        self.history = []
        self.ratio_history = []
        self.start_time = time.time()

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species_set, best_genome):
        gen = self.generation

        # always log basic fitness
        entry = {
            "generation": gen,
            "best_fitness": best_genome.fitness,
            "timestamp": time.time() - self.start_time,
        }

        if hasattr(best_genome, "_fitness_components"):
            entry["fitness_predict"] = best_genome._fitness_components["predict"]
            entry["fitness_mirror"] = best_genome._fitness_components["mirror"]

        # full metrics only every MEASURE_INTERVAL (they're expensive)
        if gen % MEASURE_INTERVAL == 0:
            entry.update(self._compute_metrics(best_genome, config))

        self.history.append(entry)

        # check for discontinuities in entropy ratio
        if "entropy_ratio" in entry:
            self.ratio_history.append(entry["entropy_ratio"])
            events = detect_discontinuity(self.ratio_history, window_size=50, sigma_threshold=3.0)
            if events:
                latest = events[-1]
                if latest["generation"] == len(self.ratio_history) - 1:
                    print(f"\n{'='*60}")
                    print(f"  ANOMALY DETECTED at generation {gen}")
                    print(f"  Entropy ratio: {latest['ratio']:.4f}")
                    print(f"  Z-score: {latest['z_score']:.2f} sigma above baseline")
                    print(f"{'='*60}\n")

        # periodic summary
        if gen % LOG_INTERVAL == 0:
            self._print_summary(entry)

        # save results periodically
        if gen % SAVE_INTERVAL == 0 and gen > 0:
            self._save_results()

    def _compute_metrics(self, genome, config):
        """
        Compute f, r, and entropy ratio for the best genome.
        Fractal, reflexivity, and entropy are independent — run them concurrently.
        """
        adj = self._genome_to_adjacency(genome, config)

        if adj is None or adj.shape[0] < 4:
            return {"fractal_dim": 0.0, "r_score": 0.0, "entropy_ratio": 0.0}

        n = adj.shape[0]
        input_indices = list(range(min(4, n)))
        output_indices = list(range(max(0, n - 4), n))
        outputs = getattr(genome, "_outputs", None)

        # submit all three metrics concurrently
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_fut = ex.submit(fractal_dimension, adj)
            r_fut = ex.submit(reflexivity_depth, adj, output_indices, input_indices)
            e_fut = ex.submit(entropy_ratio, outputs, adj, 4, 4) if outputs is not None else None
            oe_fut = ex.submit(output_entropy, outputs) if outputs is not None else None

            metrics = {}
            metrics["fractal_dim"] = f_fut.result()

            r_result = r_fut.result()
            metrics["r_score"] = r_result["r_score"]
            metrics["r_depth"] = r_result["depth"]
            metrics["r_cycle_nesting"] = r_result["cycle_nesting"]
            metrics["r_feedback_fraction"] = r_result["feedback_fraction"]

            if e_fut is not None:
                metrics["entropy_ratio"] = e_fut.result()
                metrics["output_entropy"] = oe_fut.result()

        return metrics

    def _genome_to_adjacency(self, genome, config):
        """
        Convert a NEAT genome into an adjacency matrix.
        Node IDs in NEAT aren't contiguous, so we remap them.
        """
        # collect all node IDs
        node_ids = set()
        for key in genome.connections:
            node_ids.add(key[0])
            node_ids.add(key[1])
        for nid in genome.nodes:
            node_ids.add(nid)

        if len(node_ids) < 2:
            return None

        # create ID mapping
        id_list = sorted(node_ids)
        id_map = {nid: idx for idx, nid in enumerate(id_list)}
        n = len(id_list)

        adj = np.zeros((n, n))
        for (src, dst), conn in genome.connections.items():
            if conn.enabled and src in id_map and dst in id_map:
                adj[id_map[src], id_map[dst]] = conn.weight

        return adj

    def _print_summary(self, entry):
        gen = entry["generation"]
        fit = entry["best_fitness"]
        elapsed = entry["timestamp"]

        parts = [f"Gen {gen:>6d} | fitness: {fit:.3f}"]

        if "fractal_dim" in entry:
            parts.append(f"f: {entry['fractal_dim']:.3f}")
        if "r_score" in entry:
            parts.append(f"r: {entry['r_score']:.3f}")
        if "entropy_ratio" in entry:
            parts.append(f"E-ratio: {entry['entropy_ratio']:.4f}")

        parts.append(f"[{elapsed:.0f}s]")
        print(" | ".join(parts))

    def _save_results(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filepath = os.path.join(OUTPUT_DIR, "metrics_log.json")
        with open(filepath, "w") as f:
            json.dump(self.history, f, indent=2)

    def found_solution(self, config, generation, best):
        self._save_results()

    def complete_extinction(self):
        print("WARNING: Complete extinction event. Resetting population.")


# ── Main ────────────────────────────────────────────────────────────

def run(generations: int = 10000, checkpoint: str = None, n_workers: int = N_WORKERS):
    config_path = os.path.join(os.path.dirname(__file__), "neat_config.ini")
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path,
    )

    # create or restore population
    if checkpoint:
        print(f"Restoring from checkpoint: {checkpoint}")
        pop = neat.Checkpointer.restore_checkpoint(checkpoint)
    else:
        pop = neat.Population(config)

    # attach reporters
    pop.add_reporter(neat.StdOutReporter(False))
    cstar_reporter = CStarReporter()
    pop.add_reporter(cstar_reporter)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpointer = neat.Checkpointer(
        generation_interval=SAVE_INTERVAL,
        filename_prefix=os.path.join(CHECKPOINT_DIR, "gen_"),
    )
    pop.add_reporter(checkpointer)

    # build the process pool once; reuse across all generations
    pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    evaluate_genomes = _make_evaluate_genomes(pool)

    print(f"\nStarting C* Detection Experiment")
    print(f"Population: {config.pop_size}")
    print(f"Generations: {generations}")
    print(f"Workers: {n_workers} (parallel genome evaluation)")
    print(f"Metrics measured every {MEASURE_INTERVAL} generations")
    print(f"Checkpoints saved every {SAVE_INTERVAL} generations")
    print(f"{'='*60}\n")

    try:
        winner = pop.run(evaluate_genomes, generations)
    finally:
        if pool is not None:
            pool.shutdown(wait=False)

    # save final results
    cstar_reporter._save_results()

    print(f"\n{'='*60}")
    print(f"Evolution complete.")
    print(f"Best fitness: {winner.fitness:.4f}")
    print(f"Results saved to {OUTPUT_DIR}/metrics_log.json")
    print(f"{'='*60}")

    return winner, cstar_reporter.history


if __name__ == "__main__":
    # Required on Windows: ProcessPoolExecutor uses "spawn" and needs this guard.
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="C* Detection Experiment")
    parser.add_argument("--generations", type=int, default=10000)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=N_WORKERS,
        help=f"Number of parallel worker processes for genome evaluation (default: {N_WORKERS})",
    )
    args = parser.parse_args()

    run(generations=args.generations, checkpoint=args.checkpoint, n_workers=args.workers)
