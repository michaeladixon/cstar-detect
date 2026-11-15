# Information Channel Dependency Fragility

**Evolved multi-agent cooperation experiments demonstrating that corrupting an established communication channel causes worse outcomes than removing it.**

📄 **Paper:** [Information Channel Dependency Fragility in Evolved Cooperative Multi-Agent Resource Systems](paper/paper_v2.tex)  
👤 **Author:** Michael Dixon, Independent Researcher, Coraopolis, PA  
🎯 **Target:** arXiv cs.MA (cross-list cs.AI, cs.LG) → AAMAS

## Key Finding

Evolved agents integrate the communication channel into their coordination policy. In a runtime causal test (evolve → freeze → perturb), removing the channel from an established population cuts group reward by **41%** ($d=-1.70$, $p=3\times10^{-13}$), and corrupting it is worse still by an additional **21%** ($d=-0.69$, $p=9.5\times10^{-5}$):

| Treatment (frozen population) | Cooperation | Group Reward | Pool Collapse |
|-------------------------------|-------------|-------------|---------------|
| Clean | −0.086 ± 0.28 | 22.23 ± 2.88 | 2% |
| Removed | −0.070 ± 0.57 | 13.16 ± 5.88 | 5% |
| **Corrupted** | **−0.135 ± 0.49** | **10.36 ± 2.60** | **7%** |

*(mean ± std across 40 seeds; 500 generations; paired significance tests)*

We term this **dependency fragility**: the tendency of adaptive systems to create vulnerabilities proportional to their degree of information integration.

The ablation (re-evolving each condition from scratch) shows a larger corruption-vs-removal gap — group reward 10.7 vs 20.6 and 31% collapse — because populations re-evolved under noise never learn sustainable policies. The transfer test above isolates the policy-level dependency and is the appropriate test of the mechanism.

## Additional Results

- **Runtime causal test** (40 seeds) confirms dependency fragility: removal −41%, corruption an additional −21% ($p=9.5\times10^{-5}$); collapse under corruption is only 7%, not the 31% seen when re-evolving under noise
- **Group selection is causally necessary**: individual selection produces 100% pool collapse and cooperation −2.94 across all 20 seeds
- **Information topology** (observability structure) is the strongest predictor of cooperative behavior, exceeding selection regime and communication effects
- **Self-modeling** functions as a signal decoder, modularly separable from cooperation
- **Noise gradient** shows gradual degradation with qualitative clustering into resilience (0–50%), fragility (50–75%), and failure (>75%) regions

## Repository Structure

```
cstar-detect/
├── multiagent.py           # Core multi-agent experiment (ablations + transfer test)
├── ablation_battery.py     # Runs 6 conditions × N seeds automatically
├── run_parallel.ps1        # Parallel ablation runner (20 seeds × 6 conditions)
├── run_seed.py             # Single-seed ablation worker
├── run_transfer.ps1        # Parallel transfer-test runner (40 seeds × 3 treatments)
├── run_transfer_seed.py    # Single-seed transfer worker
├── noise_sweep.py          # Noise gradient from 0% to 100%
├── signal_analysis.py      # MI-based communication metrics
├── analyze_multiagent.py   # Analysis and plotting
├── paper/
│   └── paper_v2.tex        # LaTeX source for the paper
├── results/
│   ├── ablation_results.json   # Canonical 5-seed ablation data
│   ├── noise_sweep.json        # Canonical 3-seed noise sweep data
│   └── *_seed*_history.json    # Per-seed raw training histories
├── results_parallel/
│   ├── ablation_results.json   # 20-seed ablation replication
│   └── analyze_summary.py      # Summary statistics for the 20-seed ablation
├── transfer_results/
│   ├── transfer_results.json   # 40-seed runtime causal transfer test
│   └── analyze_transfer.py     # Paired-test statistics for the transfer test
├── requirements.txt
└── legacy/                 # NEAT/HyperNEAT neuroevolution code (not part of paper)
    ├── run.py
    ├── hyperneat.py
    ├── gpu_evaluator.py
    ├── storage.py
    ├── analyze.py
    ├── neat_config.ini
    ├── cppn_config.ini
    ├── evolution/
    └── metrics/
```

## Quick Start

```bash
pip install -r requirements.txt

# Ablation battery (6 conditions × 20 seeds, parallel)
.\run_parallel.ps1 -Seeds 20 -Workers 16 -OutDir results_parallel

# Transfer (runtime causal) test (3 treatments × 40 seeds, parallel)
.\run_transfer.ps1 -Seeds 40 -Workers 16 -OutDir transfer_results

# Noise gradient sweep (11 levels × 3 seeds = 33 runs, ~42 min)
python noise_sweep.py --seeds 3

# Single experiment with specific configuration
python multiagent.py --generations 500 --population 100 --group-size 5 \
    --group-selection --partial --seed 42 --notes "baseline"
```

### Ablation Flags

```bash
--group-selection    # Group selection (default: individual)
--partial            # Partial observability (each agent sees own region only)
--no-signal          # Disable communication channel
--shuffle-signal     # Replace received signals with N(0,1) noise
--no-selfmodel       # Disable self-model module
--noise-level 0.5    # Interpolate signal with noise (0.0=clean, 1.0=pure noise)
--seed 42            # Deterministic random seed
```

## Environment

Agents interact in a shared resource pool with:
- **Partial observability:** Each agent sees only its own region
- **Communication:** Agents broadcast 4D signals, receive group mean
- **Pool collapse:** If global health drops below 35%, all rewards go to zero
- **Group selection:** Group fitness = minimum member fitness (one exploiter tanks the group)

## Transfer (Runtime Causal) Test

To isolate the policy-level dependency (rather than re-evolution effects), `run_transfer_experiment` in `multiagent.py`:

1. **Evolve** a baseline population (clean channel, partial observability, group selection) for 500 generations.
2. **Freeze** the final population.
3. **Perturb** it under three treatments — clean, removed (zeroed), corrupted (N(0,1) noise) — with identical group assignments and environment initial conditions.

Each seed yields a paired clean/removed/corrupted triple; `run_transfer.ps1` runs 40 seeds in parallel and merges them into `transfer_results/transfer_results.json`.

## Reproducibility

All results use 500 generations, population 100, groups of 5. Seeds: ablations 42–61 (20 seeds), noise sweep 42–44 (3 seeds), transfer test 42–81 (40 seeds). Runtime: ~76 seconds per 500-generation run on Intel i7-13700K / 64GB / RTX 4080 Super. Python 3.13, PyTorch (optional), NumPy.

## Project History

This project began as an exploration of consciousness detection using NEAT/HyperNEAT neuroevolution (the C* framework). Through iterative experimentation guided by systematic falsification, the focus shifted to a concrete, testable result about information channel integrity in cooperative systems. The legacy neuroevolution code is preserved in `legacy/` for reference.

## License

MIT
