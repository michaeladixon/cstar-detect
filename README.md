# Information Channel Dependency Fragility

**Evolved multi-agent cooperation experiments demonstrating that corrupting an established communication channel causes worse outcomes than removing it entirely.**

📄 **Paper:** [Information Channel Dependency Fragility in Evolved Cooperative Multi-Agent Resource Systems](paper/paper_v2.tex)  
👤 **Author:** Michael Dixon, Independent Researcher, Coraopolis, PA  
🎯 **Target:** arXiv cs.MA (cross-list cs.AI, cs.LG) → AAMAS

## Key Finding

Agents that evolve with functional communication channels integrate those channels into their decision policies. When the channel is then **corrupted** (replaced with noise), performance degrades more than when the channel is **removed entirely**:

| Condition | Cooperation | Group Reward | Pool Collapse |
|-----------|------------|-------------|---------------|
| Baseline | −0.018 ± 0.10 | 23.7 ± 0.1 | 0% |
| No Signal (removed) | −0.451 ± 0.60 | 21.9 ± 2.3 | 2% |
| **Shuffled Signal (corrupted)** | **−1.080 ± 0.20** | **10.1 ± 2.0** | **33%** |

We term this **dependency fragility**: the tendency of adaptive systems to create vulnerabilities proportional to their degree of information integration.

## Additional Results

- **Information topology** (observability structure) is the strongest predictor of cooperative behavior, exceeding selection regime and communication effects
- **Self-modeling** functions as a signal decoder, modularly separable from cooperation
- **Noise gradient** shows gradual degradation with qualitative clustering into resilience (0–50%), fragility (50–75%), and failure (>75%) regions

## Repository Structure

```
cstar-detect/
├── multiagent.py           # Core multi-agent experiment (configurable ablations)
├── ablation_battery.py     # Runs 6 conditions × N seeds automatically
├── noise_sweep.py          # Noise gradient from 0% to 100%
├── signal_analysis.py      # MI-based communication metrics
├── analyze_multiagent.py   # Analysis and plotting
├── paper/
│   └── paper_v2.tex        # LaTeX source for the paper
├── results/
│   ├── ablation_results.json   # Canonical 5-seed ablation data
│   ├── noise_sweep.json        # Canonical 3-seed noise sweep data
│   └── *_seed*_history.json    # Per-seed raw training histories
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

# Run full ablation battery (6 conditions × 5 seeds = 30 runs, ~38 min)
python ablation_battery.py --seeds 5

# Run noise gradient sweep (11 levels × 3 seeds = 33 runs, ~42 min)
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

## Reproducibility

All results in the paper use seeds 42–46 (ablations) and 42–44 (noise sweep), 500 generations, population 100, groups of 5. Runtime: ~76 seconds per run on Intel i7-13700K / 64GB / RTX 4080 Super. Python 3.13, PyTorch, NumPy.

## Project History

This project began as an exploration of consciousness detection using NEAT/HyperNEAT neuroevolution (the C* framework). Through iterative experimentation guided by systematic falsification, the focus shifted to a concrete, testable result about information channel integrity in cooperative systems. The legacy neuroevolution code is preserved in `legacy/` for reference.

## License

MIT
