"""
C* Detection Experiment - Main Runner

Evolves a population of small recurrent networks under selection 
pressure that rewards self-modeling. Measures fractal dimension, 
reflexivity depth, and entropy ratio every generation. Logs everything
to a persistent SQLite database for cross-run analysis.

Usage:
    python run.py                          # 10,000 generations, default config
    python run.py --generations 50000      # longer run
    python run.py --checkpoint gen_5000    # resume from checkpoint
    python run.py --notes "higher mutation rate test"
    python run.py --db experiments.db      # custom database path
"""

import os
import sys
import json
import time
import argparse
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import neat

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from metrics.fractal import fractal_dimension
from metrics.reflexivity import reflexivity_depth
from metrics.entropy import entropy_ratio, output_entropy, detect_discontinuity
from evolution.fitness import (
    PredictOwnOutput, StateChangeDetection, MirrorTest,
    InputTracking, CounterfactualPrediction, PerturbationPrediction,
)
from storage import ExperimentStore


# ── Config ──────────────────────────────────────────────────────────

OUTPUT_DIR = "results"
CHECKPOINT_DIR = "checkpoints"
LOG_INTERVAL = 10       # print summary every N generations
SAVE_INTERVAL = 100     # checkpoint every N generations
MEASURE_INTERVAL = 5    # run full metrics every N generations (expensive)
GENOME_SAVE_INTERVAL = 500  # save best genome every N generations


# ── System Scaling ──────────────────────────────────────────────────

def auto_scale_population() -> int:
    """
    Scale population size based on available RAM.
    v3: Scaled up for Path A pressure test.
    Larger populations = more genetic diversity = faster exploration.
    """
    if not HAS_PSUTIL:
        return 300

    available_mb = psutil.virtual_memory().available / (1024 * 1024)

    if available_mb > 12000:     # 12GB+ free
        return 1000
    elif available_mb > 8000:    # 8GB+ free
        return 750
    elif available_mb > 4000:    # 4GB+ free
        return 500
    elif available_mb > 2000:    # 2GB+ free
        return 300
    else:
        return 150


def print_system_info():
    """Print system resources for tuning reference."""
    cpu_count = multiprocessing.cpu_count()
    print(f"CPUs: {cpu_count}")

    if HAS_PSUTIL:
        ram = psutil.virtual_memory()
        print(f"RAM: {ram.total / (1024**3):.1f}GB total, {ram.available / (1024**3):.1f}GB available ({ram.percent}% used)")
        # CPU freq if available
        freq = psutil.cpu_freq()
        if freq:
            print(f"CPU freq: {freq.current:.0f}MHz")
    else:
        print("(install psutil for detailed system info: pip install psutil)")


# ── Fitness Evaluation ──────────────────────────────────────────────

# Pre-compute all random inputs ONCE. Every genome sees the same inputs
# every generation, which:
# 1. Eliminates redundant RNG work (150 agents * 4 tasks * 30 trials = 18,000 RNG calls saved)
# 2. Makes fitness comparison fair across genomes within a generation
# 3. Makes cross-generation comparison meaningful

INPUT_DIM = 4
N_TRIALS = 30

_rng = np.random.default_rng(42)
PRECOMPUTED_INPUTS = _rng.uniform(-1, 1, (N_TRIALS, INPUT_DIM))
PRECOMPUTED_MIRROR_INPUTS = _rng.uniform(-1, 1, (N_TRIALS, INPUT_DIM))
PRECOMPUTED_FAKE_OUTPUTS = _rng.uniform(-1, 1, (N_TRIALS, INPUT_DIM))
PRECOMPUTED_COUNTERFACTUALS = _rng.uniform(-1, 1, (N_TRIALS, INPUT_DIM))

task_predict = PredictOwnOutput(input_dim=INPUT_DIM, response_dim=2, n_trials=N_TRIALS)
task_tracking = InputTracking(input_dim=INPUT_DIM, n_trials=N_TRIALS)
task_mirror = MirrorTest(input_dim=INPUT_DIM, n_trials=N_TRIALS)
task_state = StateChangeDetection(input_dim=INPUT_DIM, n_trials=N_TRIALS)
task_counterfactual = CounterfactualPrediction(input_dim=INPUT_DIM, n_trials=N_TRIALS)
task_perturbation = PerturbationPrediction(input_dim=INPUT_DIM, n_trials=N_TRIALS)

# HyperNEAT substrate (initialized lazily)
_substrate = None
_substrate_net_factory = None


def get_substrate(hidden_size=24, verbose=True):
    """Lazy init of substrate to avoid import overhead when not using HyperNEAT."""
    global _substrate, _substrate_net_factory
    if _substrate is None:
        from hyperneat import SubstrateConfig, create_substrate_network_factory
        _substrate = SubstrateConfig(hidden_size=hidden_size)
        _substrate_net_factory = create_substrate_network_factory(_substrate)
        if verbose:
            print(f"  Substrate: {_substrate.n_total} nodes "
                  f"({_substrate.input_dim}in + {_substrate.hidden_size}h1 + "
                  f"{_substrate.hidden_size}h2 + {_substrate.output_dim}out)")
            print(f"  Potential connections: {len(_substrate.connection_pairs)}")
    return _substrate, _substrate_net_factory


def evaluate_genome(genome, config):
    """
    NEAT evaluate: evolves the network directly.
    """
    net = neat.nn.RecurrentNetwork.create(genome, config)
    net_factory = neat.nn.RecurrentNetwork.create

    fitness_predict, outputs_predict = task_predict.evaluate(net, PRECOMPUTED_INPUTS)
    fitness_tracking, outputs_tracking = task_tracking.evaluate(net, PRECOMPUTED_INPUTS)
    fitness_mirror, outputs_mirror = task_mirror.evaluate(
        net, PRECOMPUTED_MIRROR_INPUTS, PRECOMPUTED_FAKE_OUTPUTS
    )
    fitness_counterfactual, outputs_cf = task_counterfactual.evaluate(
        net_factory, genome, config,
        PRECOMPUTED_INPUTS, PRECOMPUTED_COUNTERFACTUALS
    )
    fitness_perturbation, outputs_perturb = task_perturbation.evaluate(
        net_factory, genome, config, PRECOMPUTED_INPUTS
    )

    combined = (
        0.35 * fitness_counterfactual +
        0.25 * fitness_perturbation +
        0.15 * fitness_predict +
        0.15 * fitness_tracking +
        0.10 * fitness_mirror
    )

    genome._outputs = outputs_cf
    genome._fitness_components = {
        "counterfactual": fitness_counterfactual,
        "perturbation": fitness_perturbation,
        "predict": fitness_predict,
        "tracking": fitness_tracking,
        "mirror": fitness_mirror,
    }

    return combined


def evaluate_genome_hyperneat(genome, config):
    """
    HyperNEAT evaluate: CPPN genome generates substrate network, 
    substrate network is evaluated on fitness tasks.
    
    The substrate is always large (52+ nodes with default config).
    Evolution can't shrink it because it doesn't control the topology,
    only the weight patterns.
    """
    from hyperneat import clear_substrate_cache
    clear_substrate_cache()

    substrate, net_factory = get_substrate(verbose=False)

    # build the substrate network from this CPPN genome
    net = net_factory(genome, config)

    fitness_predict, outputs_predict = task_predict.evaluate(net, PRECOMPUTED_INPUTS)
    fitness_tracking, outputs_tracking = task_tracking.evaluate(net, PRECOMPUTED_INPUTS)
    fitness_mirror, outputs_mirror = task_mirror.evaluate(
        net, PRECOMPUTED_MIRROR_INPUTS, PRECOMPUTED_FAKE_OUTPUTS
    )
    fitness_counterfactual, outputs_cf = task_counterfactual.evaluate(
        net_factory, genome, config,
        PRECOMPUTED_INPUTS, PRECOMPUTED_COUNTERFACTUALS
    )
    fitness_perturbation, outputs_perturb = task_perturbation.evaluate(
        net_factory, genome, config, PRECOMPUTED_INPUTS
    )

    combined = (
        0.35 * fitness_counterfactual +
        0.25 * fitness_perturbation +
        0.15 * fitness_predict +
        0.15 * fitness_tracking +
        0.10 * fitness_mirror
    )

    genome._outputs = outputs_cf
    genome._fitness_components = {
        "counterfactual": fitness_counterfactual,
        "perturbation": fitness_perturbation,
        "predict": fitness_predict,
        "tracking": fitness_tracking,
        "mirror": fitness_mirror,
    }
    # store substrate size for metrics
    genome._substrate_nodes = substrate.n_total
    genome._substrate_connections = int(np.count_nonzero(
        net.weights
    )) if hasattr(net, 'weights') else 0

    return combined

    return combined


def evaluate_genomes(genomes, config):
    """Batch evaluation function for NEAT mode."""
    for genome_id, genome in genomes:
        genome.fitness = evaluate_genome(genome, config)


def evaluate_genomes_hyperneat(genomes, config):
    """Batch evaluation function for HyperNEAT mode."""
    for genome_id, genome in genomes:
        genome.fitness = evaluate_genome_hyperneat(genome, config)


# ── Metrics Reporter ────────────────────────────────────────────────

class CStarReporter(neat.reporting.BaseReporter):
    """
    Custom NEAT reporter with clean progress bar output.
    All data goes to SQLite. Shell only shows progress + anomalies.
    """

    def __init__(self, store: ExperimentStore, run_id: int, total_generations: int,
                 use_hyperneat: bool = False):
        self.store = store
        self.run_id = run_id
        self.total_generations = total_generations
        self.use_hyperneat = use_hyperneat
        self.generation = 0
        self.history = []
        self.ratio_history = []
        self.start_time = time.time()
        self.last_entry = {}
        self.anomaly_count = 0
        self.bar_width = 40

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species_set, best_genome):
        gen = self.generation

        # in parallel mode, _outputs and _fitness_components are lost
        # re-evaluate just the best genome in the main process to recover them
        if not hasattr(best_genome, "_fitness_components") or best_genome._fitness_components is None:
            if self.use_hyperneat:
                evaluate_genome_hyperneat(best_genome, config)
            else:
                evaluate_genome(best_genome, config)
        
        # always log basic fitness
        entry = {
            "generation": gen,
            "best_fitness": best_genome.fitness,
            "avg_fitness": np.mean([g.fitness for g in population.values() if g.fitness is not None]),
            "timestamp": time.time() - self.start_time,
            "species_count": len(species_set.species),
            "population_size": len(population),
        }

        if hasattr(best_genome, "_fitness_components"):
            entry["fitness_predict"] = best_genome._fitness_components.get("predict")
            entry["fitness_mirror"] = best_genome._fitness_components.get("mirror")
            entry["fitness_tracking"] = best_genome._fitness_components.get("tracking")
            entry["fitness_counterfactual"] = best_genome._fitness_components.get("counterfactual")
            entry["fitness_perturbation"] = best_genome._fitness_components.get("perturbation")

        # genome size tracking
        if hasattr(best_genome, "_substrate_nodes"):
            # HyperNEAT: report substrate size (the actual agent network)
            entry["best_genome_nodes"] = best_genome._substrate_nodes
            entry["best_genome_connections"] = getattr(best_genome, "_substrate_connections", 0)
            entry["cppn_nodes"] = len(best_genome.nodes)
            entry["cppn_connections"] = sum(
                1 for c in best_genome.connections.values() if c.enabled
            )
        else:
            # NEAT: report network directly
            entry["best_genome_nodes"] = len(best_genome.nodes)
            entry["best_genome_connections"] = sum(
                1 for c in best_genome.connections.values() if c.enabled
            )

        # full metrics only every MEASURE_INTERVAL (they're expensive)
        if gen % MEASURE_INTERVAL == 0:
            entry.update(self._compute_metrics(best_genome, config))

        self.history.append(entry)
        self.last_entry = entry

        # persist to database
        self.store.log_generation(self.run_id, gen, entry)

        # check for discontinuities in entropy ratio
        if "entropy_ratio" in entry:
            self.ratio_history.append(entry["entropy_ratio"])
            events = detect_discontinuity(self.ratio_history, window_size=50, sigma_threshold=3.0)
            if events:
                latest = events[-1]
                if latest["generation"] == len(self.ratio_history) - 1:
                    self.anomaly_count += 1
                    # clear both progress lines, print anomaly, progress resumes
                    print(f"\r\033[K\n\033[K\033[A", end="")
                    print(f"\r\033[K  *** ANOMALY #{self.anomaly_count} at gen {gen} | "
                          f"E-ratio: {latest['ratio']:.4f} | "
                          f"z-score: {latest['z_score']:.2f}σ ***")

                    self.store.log_anomaly(
                        self.run_id, gen,
                        latest["ratio"], latest["z_score"],
                        context=entry,
                    )

        # save best genome periodically
        if gen % GENOME_SAVE_INTERVAL == 0 and gen > 0:
            self.store.save_genome(
                self.run_id, gen, best_genome, best_genome.fitness
            )

        # update progress bar
        self._print_progress(entry)

        # save JSON results periodically (kept for backward compat)
        if gen % SAVE_INTERVAL == 0 and gen > 0:
            self._save_results()

    def _print_progress(self, entry):
        """Single-line progress bar. Fits within 120 chars."""
        gen = entry["generation"]
        pct = (gen + 1) / self.total_generations

        elapsed = entry["timestamp"]
        if gen > 0:
            eta_seconds = (elapsed / (gen + 1)) * (self.total_generations - gen - 1)
            if eta_seconds > 3600:
                eta_str = f"{eta_seconds/3600:.1f}h"
            elif eta_seconds > 60:
                eta_str = f"{eta_seconds/60:.0f}m"
            else:
                eta_str = f"{eta_seconds:.0f}s"
        else:
            eta_str = "..."

        fit = entry["best_fitness"]
        r_val = entry.get("r_score")
        e_val = entry.get("entropy_ratio")
        nodes = entry.get("best_genome_nodes", 0)

        # two-line display: bar on top, metrics below, both overwritten each tick
        bar_width = 30
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)

        line1 = f"  {bar} {pct*100:5.1f}% | gen {gen}/{self.total_generations} | ETA {eta_str}"
        line2 = f"  fit:{fit:.1f} | {nodes}n"
        if r_val is not None:
            line2 += f" | r:{r_val:.2f}"
        if e_val is not None:
            line2 += f" | E:{e_val:.3f}"

        # clear both lines and rewrite
        # move up one line, clear it, print line1, move to next line, clear it, print line2
        print(f"\r\033[K{line1}\n\033[K{line2}\033[A", end="", flush=True)

    def _compute_metrics(self, genome, config):
        """Compute f, r, and entropy ratio for the best genome."""
        metrics = {}

        if self.use_hyperneat:
            # build substrate network and use its weight matrix
            substrate, net_factory = get_substrate()
            net = net_factory(genome, config)
            adj = net.weights
        else:
            net = neat.nn.RecurrentNetwork.create(genome, config)
            adj = self._genome_to_adjacency(genome, config)

        if adj is not None and adj.shape[0] >= 4:
            metrics["fractal_dim"] = fractal_dimension(adj)

            n = adj.shape[0]
            input_indices = list(range(min(4, n)))
            output_indices = list(range(max(0, n - 4), n))
            r_result = reflexivity_depth(adj, output_indices, input_indices)
            metrics["r_score"] = r_result["r_score"]
            metrics["r_depth"] = r_result["depth"]
            metrics["r_cycle_nesting"] = r_result["cycle_nesting"]
            metrics["r_feedback_fraction"] = r_result["feedback_fraction"]

            if hasattr(genome, "_outputs") and genome._outputs is not None:
                metrics["entropy_ratio"] = entropy_ratio(
                    genome._outputs, adj,
                    input_dim=4, output_dim=4
                )
                metrics["output_entropy"] = output_entropy(genome._outputs)
        else:
            metrics["fractal_dim"] = 0.0
            metrics["r_score"] = 0.0
            metrics["entropy_ratio"] = 0.0

        return metrics

    def _genome_to_adjacency(self, genome, config):
        node_ids = set()
        for key in genome.connections:
            node_ids.add(key[0])
            node_ids.add(key[1])
        for nid in genome.nodes:
            node_ids.add(nid)

        if len(node_ids) < 2:
            return None

        id_list = sorted(node_ids)
        id_map = {nid: idx for idx, nid in enumerate(id_list)}
        n = len(id_list)

        adj = np.zeros((n, n))
        for (src, dst), conn in genome.connections.items():
            if conn.enabled and src in id_map and dst in id_map:
                adj[id_map[src], id_map[dst]] = conn.weight

        return adj

    def _save_results(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filepath = os.path.join(OUTPUT_DIR, "metrics_log.json")
        with open(filepath, "w") as f:
            json.dump(self.history, f, indent=2, default=float)

    def found_solution(self, config, generation, best):
        self._save_results()

    def complete_extinction(self):
        print(f"\r\033[K", end="")
        print("  WARNING: Complete extinction event. Resetting population.")


# ── Silent Checkpointer ────────────────────────────────────────────

class SilentCheckpointer(neat.Checkpointer):
    """Checkpointer that doesn't print to stdout."""
    def save_checkpoint(self, config, population, species_set, generation):
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            super().save_checkpoint(config, population, species_set, generation)


# ── Main ────────────────────────────────────────────────────────────

def run(
    generations: int = 10000,
    checkpoint: str = None,
    notes: str = None,
    db_path: str = "cstar_data.db",
    workers: int = None,
    pop_size: int = None,
    no_gpu: bool = False,
    gpu_only: bool = False,
    use_hyperneat: bool = False,
    hidden_size: int = 24,
):
    # system info
    print_system_info()

    # select config file based on mode
    if use_hyperneat:
        config_path = os.path.join(os.path.dirname(__file__), "cppn_config.ini")
        print(f"Mode: HyperNEAT (CPPN -> {4 + hidden_size*2 + 4} node substrate)")
        # initialize substrate early so it prints info
        get_substrate(hidden_size)
    else:
        config_path = os.path.join(os.path.dirname(__file__), "neat_config.ini")
        print("Mode: NEAT (direct encoding)")

    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path,
    )

    # auto-scale population if not specified
    if pop_size is not None:
        config.pop_size = pop_size
    elif pop_size is None and not checkpoint:
        scaled = auto_scale_population()
        if scaled != config.pop_size:
            print(f"Auto-scaled population: {config.pop_size} -> {scaled}")
            config.pop_size = scaled

    # initialize persistent storage
    store = ExperimentStore(db_path)

    config_dict = {
        "pop_size": config.pop_size,
        "generations": generations,
        "measure_interval": MEASURE_INTERVAL,
        "genome_save_interval": GENOME_SAVE_INTERVAL,
        "checkpoint": checkpoint,
        "workers": workers or multiprocessing.cpu_count(),
        "mode": "hyperneat" if use_hyperneat else "neat",
        "hidden_size": hidden_size if use_hyperneat else None,
    }
    for param in ["conn_add_prob", "conn_delete_prob", "node_add_prob",
                   "node_delete_prob", "weight_mutate_rate", "bias_mutate_rate"]:
        val = getattr(config.genome_config, param, None)
        if val is not None:
            config_dict[param] = val

    run_id = store.start_run(config_dict, notes=notes)

    # create or restore population
    if checkpoint:
        print(f"Restoring from checkpoint: {checkpoint}")
        pop = neat.Checkpointer.restore_checkpoint(checkpoint)
    else:
        pop = neat.Population(config)

    # attach reporters
    cstar_reporter = CStarReporter(store, run_id, generations, use_hyperneat=use_hyperneat)
    pop.add_reporter(cstar_reporter)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    checkpointer = SilentCheckpointer(
        generation_interval=SAVE_INTERVAL,
        filename_prefix=os.path.join(CHECKPOINT_DIR, "gen_"),
    )
    pop.add_reporter(checkpointer)

    # select evaluation function
    num_workers = workers or multiprocessing.cpu_count()

    if use_hyperneat:
        # HyperNEAT: check for GPU first (ideal case - fixed 56x56 matrices)
        hn_gpu = False
        if gpu_only or (not no_gpu):
            try:
                from gpu_evaluator import HAS_TORCH, create_hyperneat_gpu_evaluate_function
                if HAS_TORCH:
                    import torch
                    if torch.cuda.is_available():
                        hn_gpu = True
            except ImportError:
                pass

        if hn_gpu:
            eval_fn = create_hyperneat_gpu_evaluate_function(
                PRECOMPUTED_INPUTS, PRECOMPUTED_COUNTERFACTUALS,
                PRECOMPUTED_MIRROR_INPUTS, PRECOMPUTED_FAKE_OUTPUTS,
                hidden_size=hidden_size,
            )
            if eval_fn is not None:
                eval_mode = "HyperNEAT GPU"
            else:
                hn_gpu = False

        if not hn_gpu:
            if gpu_only:
                print("WARNING: --gpu-only requested but GPU not available. Using CPU.")
            eval_mode = f"HyperNEAT CPU x{num_workers}"
            if num_workers > 1:
                pe = neat.ParallelEvaluator(num_workers, evaluate_genome_hyperneat)
                eval_fn = pe.evaluate
            else:
                eval_fn = evaluate_genomes_hyperneat
    else:
        # NEAT: check for GPU, fall back to CPU parallel
        use_gpu = False
        if gpu_only or (not no_gpu):
            try:
                from gpu_evaluator import HAS_TORCH, create_gpu_evaluate_function
                if HAS_TORCH:
                    import torch
                    if torch.cuda.is_available():
                        use_gpu = True
            except ImportError:
                pass

        if use_gpu:
            max_nodes = 128
            eval_fn = create_gpu_evaluate_function(
                config, PRECOMPUTED_INPUTS, PRECOMPUTED_COUNTERFACTUALS,
                PRECOMPUTED_MIRROR_INPUTS, PRECOMPUTED_FAKE_OUTPUTS,
                max_nodes=max_nodes,
            )
            eval_mode = "GPU"
        elif num_workers > 1:
            pe = neat.ParallelEvaluator(num_workers, evaluate_genome)
            eval_fn = pe.evaluate
            eval_mode = f"CPU x{num_workers}"
        else:
            eval_fn = evaluate_genomes
            eval_mode = "CPU serial"

    print(f"\nC* Detection Experiment (run #{run_id})")
    print(f"  {config.pop_size} agents | {generations} generations | {eval_mode}")
    if notes:
        print(f"  {notes}")
    print()

    try:
        winner = pop.run(eval_fn, generations)
    except KeyboardInterrupt:
        print(f"\r\033[K")
        print("Interrupted. Saving progress...")
        cstar_reporter._save_results()
        store.finish_run(run_id)
        print(f"Run #{run_id} saved. Resume with --checkpoint flag.")
        return None, cstar_reporter.history
    
    # save final results
    cstar_reporter._save_results()
    store.save_genome(run_id, generations, winner, winner.fitness)
    store.finish_run(run_id, total_generations=generations)

    elapsed = time.time() - cstar_reporter.start_time
    last = cstar_reporter.last_entry

    # clear progress bar and print summary
    print(f"\r\033[K")
    print(f"{'='*60}")
    print(f"  Run #{run_id} complete | {generations} generations | {elapsed:.0f}s")
    print(f"  Best fitness: {winner.fitness:.4f}")
    if last.get("fractal_dim") is not None:
        print(f"  Final f: {last.get('fractal_dim', 0):.4f} | r: {last.get('r_score', 0):.4f} | E-ratio: {last.get('entropy_ratio', 0):.4f}")
    print(f"  Network: {last.get('best_genome_nodes', '?')} nodes, {last.get('best_genome_connections', '?')} connections")
    print(f"  Anomalies detected: {cstar_reporter.anomaly_count}")
    print(f"  Database: {db_path}")
    print(f"{'='*60}")
    print(f"  Run: python analyze.py --run {run_id}")

    return winner, cstar_reporter.history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="C* Detection Experiment")
    parser.add_argument("--generations", type=int, default=10000)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--notes", type=str, default=None,
                        help="Description of this run for later reference")
    parser.add_argument("--db", type=str, default="cstar_data.db",
                        help="Path to SQLite database")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel workers (default: CPU count)")
    parser.add_argument("--pop-size", type=int, default=None,
                        help="Population size (default: auto-scale based on RAM)")
    parser.add_argument("--no-gpu", action="store_true",
                        help="Force CPU evaluation even if GPU is available")
    parser.add_argument("--gpu-only", action="store_true",
                        help="Force GPU evaluation for all tasks")
    parser.add_argument("--hyperneat", action="store_true",
                        help="Use HyperNEAT (CPPN generates large substrate networks)")
    parser.add_argument("--hidden-size", type=int, default=24,
                        help="Nodes per hidden layer in HyperNEAT substrate (default: 24)")
    args = parser.parse_args()

    run(
        generations=args.generations,
        checkpoint=args.checkpoint,
        notes=args.notes,
        db_path=args.db,
        workers=args.workers,
        pop_size=args.pop_size,
        no_gpu=args.no_gpu,
        gpu_only=args.gpu_only,
        use_hyperneat=args.hyperneat,
        hidden_size=args.hidden_size,
    )
