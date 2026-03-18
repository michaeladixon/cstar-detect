# C*-Detect

**An experimental platform for evolving neural networks under selection pressure and measuring emergent cooperation, self-modeling, and information-theoretic properties.**

## Overview

This project started as an exploration of consciousness as phase transition (see the [Medium article](https://medium.com)). Through iterative experimentation, it evolved into a platform with two distinct experiment tracks:

1. **Neuroevolution experiments** (NEAT / HyperNEAT) exploring whether reflexivity and self-modeling emerge under targeted selection pressure
2. **Multi-agent cooperation experiments** exploring how selection regime and environment structure determine whether cooperation or exploitation evolves

### Key findings so far

- Under individual selection, evolution always finds reactive shortcuts that avoid self-modeling, regardless of task design
- NEAT agents actively shrink their networks to minimize complexity, discarding reflexivity even when fitness tasks reward it
- HyperNEAT substrates maintain structural reflexivity (r > 0) because topology is fixed, but evolved weight patterns don't leverage it
- **Multi-agent cooperation emerges under group selection with fragile shared resources** but not under individual selection
- Self-modeling accuracy correlates with cooperation (r = 0.597) but collapses under both selection regimes at current network scale
- Pool collapse mechanics (shared resources that die when over-exploited) are necessary to make exploitation genuinely costly

## Project Structure

```
cstar-detect/
├── multiagent.py           # multi-agent cooperation experiment
├── analyze_multiagent.py   # multi-agent analysis and plots
├── run.py                  # neuroevolution experiment (NEAT/HyperNEAT)
├── analyze.py              # neuroevolution analysis and plots
├── hyperneat.py            # HyperNEAT substrate and CPPN network generation
├── gpu_evaluator.py        # GPU-accelerated evaluation (PyTorch)
├── storage.py              # SQLite persistence for neuroevolution runs
├── neat_config.ini         # NEAT direct-encoding config
├── cppn_config.ini         # CPPN config for HyperNEAT
├── requirements.txt
├── metrics/
│   ├── fractal.py          # network fractal dimension
│   ├── reflexivity.py      # self-reference depth measurement
│   └── entropy.py          # information-theoretic analysis + anomaly detection
├── evolution/
│   └── fitness.py          # self-modeling fitness tasks (5 tasks, v3)
├── results/                # generated at runtime
├── checkpoints/            # generated at runtime
└── cstar_data.db           # SQLite database (generated at runtime)
```

## Quick Start

```bash
pip install -r requirements.txt

# optional: GPU acceleration (requires NVIDIA GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Multi-Agent Cooperation (recommended starting point)

```bash
# individual selection (exploitation dominates)
python multiagent.py --generations 100 --population 50 --group-size 5 \
    --notes "individual selection baseline"

# group selection (cooperation emerges)
python multiagent.py --generations 100 --population 50 --group-size 5 \
    --group-selection --notes "group selection"

# analyze results
python analyze_multiagent.py
```

### Neuroevolution (NEAT)

```bash
# standard NEAT with v3 fitness tasks
python run.py --generations 10000 --no-gpu --pop-size 300 \
    --notes "NEAT baseline"

# analyze
python analyze.py --run 1
```

### Neuroevolution (HyperNEAT)

```bash
# HyperNEAT: CPPN generates 56-node substrate networks
python run.py --generations 20000 --hyperneat --no-gpu --pop-size 300 \
    --notes "HyperNEAT 56-node"

# larger substrate (104 nodes)
python run.py --generations 20000 --hyperneat --hidden-size 48 --no-gpu \
    --notes "HyperNEAT 104-node"
```

## Multi-Agent Experiment

Agents with perception, communication, self-modeling, and memory modules interact in a shared resource environment.

**Agent architecture:** Each agent has a hidden layer, action head, signal head (communication), self-model head (predicts own next action), and recurrent memory.

**Environment:** Shared resource pool that agents can harvest (deplete) or contribute to (replenish). Pool regenerates slowly. If pool health drops below 35%, it collapses and all agents receive zero reward for the rest of the episode.

**Selection modes:**
- `--group-selection`: Top groups reproduce. Group fitness = minimum member fitness. One exploiter tanks the whole group. **This produces cooperation.**
- Default (individual): Top individuals reproduce regardless of group. **This produces exploitation.**

**Fitness:** 30% individual reward + 30% group reward + 20% self-model accuracy + 10% cooperation + 10% signal consistency.

**Key metrics:**
- Cooperation score: positive = contributing, negative = harvesting
- Self-model accuracy: can the agent predict its own next action?
- Collapse rate: what fraction of groups triggered pool collapse?
- Self-model / cooperation correlation: measured across population

## Neuroevolution Fitness Tasks (v3)

Five tasks, weighted toward self-modeling:

- **CounterfactualPrediction (35%):** Process input X fully, then predict output for X' with only 1 activation step. Requires self-knowledge to compensate for contaminated recurrent state.
- **PerturbationPrediction (25%):** Predict how perturbing one input dimension changes your output. Requires knowing your own input-output sensitivity.
- **PredictOwnOutput (15%):** Predict your response before generating it. With diversity gate to prevent catatonia.
- **InputTracking (15%):** Track a nonlinear function of input mixed with your own previous output.
- **MirrorTest (10%):** Distinguish your own output from random noise. With bias penalty.

All tasks include diversity gates: constant output = zero fitness.

## Measurement Harness

- **Fractal dimension:** Box-covering algorithm on network topology
- **Reflexivity depth:** Feedback loop nesting, cycle structure, self-reference depth
- **Entropy ratio:** Output Shannon entropy / architectural max-flow capacity
- **Anomaly detection:** Rolling z-score detector flags entropy ratio discontinuities

## What We Learned

1. **Evolution is relentlessly efficient.** It will always find the cheapest reactive shortcut before building genuine self-modeling. Task design must close every door.
2. **Network scale matters less than selection regime.** 56-node HyperNEAT substrates with guaranteed structural reflexivity didn't produce functional self-modeling. But group selection on simple agents produced cooperation.
3. **Environment structure determines outcomes.** Fragile shared resources + group selection = cooperation. Robust resources OR individual selection = exploitation. The agents don't matter as much as the world they live in.
4. **Self-modeling and cooperation correlate but the causal direction is unclear.** Agents that model themselves better cooperate more (r = 0.597), but self-modeling collapses under selection pressure in both regimes. The relationship exists but isn't robust enough to survive evolution yet.

## License

MIT
