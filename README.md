# C*-Detect

**An experimental framework for detecting consciousness phase transitions in evolving neural networks.**

Based on the Resonance Threshold framework: consciousness emerges as a phase transition when a system's energy density (E) multiplied by its complexity function Ω(f, r) exceeds a critical threshold C*.

- **f** = fractal dimension of the network's information topology
- **r** = reflexivity depth (how deeply the network models itself)

## What This Does

Evolves a population of small recurrent neural networks using NEAT (NeuroEvolution of Augmenting Topologies) under selection pressure that specifically rewards **self-modeling** ability. Measures three metrics every few generations:

1. **Fractal dimension** of each network's topology (box-covering algorithm)
2. **Reflexivity depth** (feedback loop nesting, cycle structure, self-reference)
3. **Entropy ratio** (actual output entropy / architectural maximum entropy)

The entropy ratio is the key metric. If a system is purely computational, its output information is bounded by its architecture. If the ratio spikes discontinuously in a way that can't be explained by structural changes, something anomalous is happening.

## Project Structure

```
cstar-detect/
├── neat_config.ini         # NEAT evolution parameters
├── run.py                  # main evolutionary loop
├── analyze.py              # plotting and summary stats
├── metrics/
│   ├── fractal.py          # network fractal dimension (f)
│   ├── reflexivity.py      # self-reference depth (r)
│   └── entropy.py          # information-theoretic analysis + anomaly detection
├── evolution/
│   └── fitness.py          # self-modeling fitness tasks
├── results/                # generated at runtime
│   ├── metrics_log.json    # per-generation metrics
│   └── cstar_results.png   # analysis charts
└── checkpoints/            # generated at runtime
```

## Quick Start

```bash
pip install -r requirements.txt

# run 10,000 generations (uses all available CPU cores by default)
python run.py

# run longer
python run.py --generations 50000

# resume from checkpoint
python run.py --checkpoint checkpoints/gen_5000

# control parallelism explicitly
python run.py --workers 8       # pin to 8 worker processes
python run.py --workers 1       # serial mode (useful for debugging)

# analyze results
python analyze.py
```

## Parallelism

The experiment is CPU-bound in two places, both now parallelized:

**Genome evaluation** (dominant cost) — every genome in the population is evaluated independently each generation. These run concurrently across worker processes via `ProcessPoolExecutor`. A single pool is created at startup and reused for all 10,000+ generations to avoid per-generation spawn overhead.

**Metrics computation** (every 5 generations) — fractal dimension, reflexivity depth, and entropy ratio are computed independently on the best genome. These run concurrently on 3 threads via `ThreadPoolExecutor`.

By default, `--workers` is set to `cpu_count - 1`, leaving one core free for the main process and OS. On a machine with many cores, speedup is close to linear with worker count for the evaluation step.

> **Windows note:** `ProcessPoolExecutor` uses the "spawn" start method on Windows, which requires the `if __name__ == "__main__":` guard already present in `run.py`. If importing `run` from another script, wrap your call similarly.

## Fitness Tasks

Agents are evaluated on tasks that **require self-modeling** to solve:

- **PredictOwnOutput**: Given an input, predict what your network will output before processing it. Requires an internal model of yourself.
- **MirrorTest**: Distinguish your own output from random noise. Requires knowing your own response patterns.

These aren't general intelligence benchmarks. They're specifically designed so that agents with deeper reflexivity (r) have a direct competitive advantage.

## What To Watch For

Most generations will show gradual improvement in fitness, gradual increases in f and r, and a stable or slowly climbing entropy ratio. All normal. All explainable by architectural evolution.

The interesting event is a **discontinuity**: a sudden, sharp change in the entropy ratio that isn't accompanied by a proportional architectural change. The anomaly detector flags these automatically.

Don't expect to find consciousness in the first run. Expect to calibrate your instruments and establish baselines. Biology took 3.8 billion years with the entire planet as compute substrate. We're compressing the selection pressure, but the timescales are still unknown.

## Theoretical Background

See: "The Resonance Threshold: A Framework for Consciousness as Phase Transition" (Medium)

## License

MIT
