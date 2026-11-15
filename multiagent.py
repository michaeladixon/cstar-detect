"""
Multi-Agent Evolutionary Experiment

Builds on Quill's single-agent proof-of-principle. Multiple agents
interact in a shared environment where:
- Resources are limited (forces cooperation OR competition)
- Agents can send signals to each other (communication channel)
- Delayed rewards favor agents that invest in group outcomes
- Individual fitness depends partly on group performance

What we're measuring:
- Does cooperation emerge without being designed in?
- Do agents develop communication protocols?
- Do self-modeling agents cooperate more effectively?
- What network structures correlate with cooperative behavior?

All measurable. All falsifiable. No metaphysics.
"""

import numpy as np
from copy import deepcopy
import time
import os
import json
import sys

# Windows robustness: the progress bar and result tables use box-drawing/block
# characters (█ ░ ─) which raise UnicodeEncodeError when stdout is redirected
# (CI, piping, `> log.txt`). Replace instead of crash.
if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import torch
    HAS_TORCH = True
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAS_TORCH = False
    DEVICE = 'cpu'

if not HAS_TORCH:
    print("WARNING: torch not installed; running the numpy fallback. This uses a "
          "different RNG for weight init (np.random vs torch.randn), so results will "
          "NOT match torch-mode runs even with the same seed. Install torch to "
          "reproduce the paper's numbers.")

# Minimal tensor compatibility layer for numpy fallback
if not HAS_TORCH:
    class TorchCompat:
        """Mimics basic torch tensor ops with numpy for testing."""
        @staticmethod
        def randn(*shape, device=None):
            return np.random.randn(*shape).astype(np.float32)
        @staticmethod
        def zeros(*shape, device=None):
            return np.zeros(shape, dtype=np.float32)
        @staticmethod
        def ones(*shape, device=None):
            return np.ones(shape, dtype=np.float32)
        @staticmethod
        def cat(tensors):
            return np.concatenate(tensors)
        @staticmethod
        def tanh(x):
            return np.tanh(x)
        @staticmethod
        def sum(x):
            return np.sum(x)
        @staticmethod
        def min(a, b):
            return np.minimum(a, b)
        @staticmethod
        def max(a, b):
            return np.maximum(a, b)
        @staticmethod
        def stack(tensors):
            return np.stack(tensors)
        @staticmethod
        def tensor(data, device=None):
            return np.array(data, dtype=np.float32)
        @staticmethod
        def mean(x, dim=0):
            return np.mean(x, axis=dim)
        @staticmethod
        def topk(tensor, k):
            indices = np.argsort(tensor)[-k:][::-1]
            class Result:
                pass
            r = Result()
            r.indices = indices
            return r
        @staticmethod
        def randn_like(x):
            return np.random.randn(*x.shape).astype(np.float32)
        @staticmethod
        def ones_like(x):
            return np.ones_like(x)
        @staticmethod
        def save(obj, path):
            np.savez(path, **{k: v for k, v in obj.items()})
    torch = TorchCompat()
    def _matmul(a, b):
        return a @ b
else:
    def _matmul(a, b):
        return a @ b


# ── Agent ──────────────────────────────────────────────────────────

class Agent:
    """
    Multi-agent capable agent with:
    - Main parameters (perception + decision)
    - Communication module (signal production + reception)
    - Self-model module (predicts own next action)
    - Memory (recurrent state across timesteps)
    """
    def __init__(self, world_dim=16, signal_dim=4, memory_dim=8):
        self.world_dim = world_dim
        self.signal_dim = signal_dim
        self.memory_dim = memory_dim

        # perception: world_state + incoming_signals + memory -> hidden
        input_size = world_dim + signal_dim + memory_dim
        hidden_size = 32

        self.W_hidden = torch.randn(input_size, hidden_size, device=DEVICE) * 0.1
        self.b_hidden = torch.zeros(hidden_size, device=DEVICE)

        # action head: hidden -> action (resource allocation decisions)
        self.W_action = torch.randn(hidden_size, world_dim, device=DEVICE) * 0.1
        self.b_action = torch.zeros(world_dim, device=DEVICE)

        # signal head: hidden -> outgoing signal to other agents
        self.W_signal = torch.randn(hidden_size, signal_dim, device=DEVICE) * 0.1
        self.b_signal = torch.zeros(signal_dim, device=DEVICE)

        # self-model: hidden -> predicted own next action
        self.W_selfmodel = torch.randn(hidden_size, world_dim, device=DEVICE) * 0.1
        self.b_selfmodel = torch.zeros(world_dim, device=DEVICE)

        # memory update: hidden -> next memory state
        self.W_memory = torch.randn(hidden_size, memory_dim, device=DEVICE) * 0.1
        self.b_memory = torch.zeros(memory_dim, device=DEVICE)

        # internal state
        self.memory = torch.zeros(memory_dim, device=DEVICE)
        self.last_action = None
        self.last_prediction = None

    def reset(self):
        self.memory = torch.zeros(self.memory_dim, device=DEVICE)
        self.last_action = None
        self.last_prediction = None

    def forward(self, world_state, incoming_signal):
        """
        Process one timestep. Returns (action, signal, self_prediction).
        """
        # concatenate inputs
        inp = torch.cat([world_state, incoming_signal, self.memory])

        # hidden layer
        hidden = torch.tanh(inp @ self.W_hidden + self.b_hidden)

        # action: how to allocate resources
        action = torch.tanh(hidden @ self.W_action + self.b_action)

        # signal: what to communicate to others
        signal = torch.tanh(hidden @ self.W_signal + self.b_signal)

        # self-model: predict what I'll do next
        self_prediction = torch.tanh(hidden @ self.W_selfmodel + self.b_selfmodel)

        # update memory
        self.memory = torch.tanh(hidden @ self.W_memory + self.b_memory)

        # store for self-model accuracy measurement
        self.last_prediction = self_prediction
        self.last_action = action

        return action, signal, self_prediction

    def get_all_params(self):
        """Return list of all parameter tensors for mutation."""
        return [
            self.W_hidden, self.b_hidden,
            self.W_action, self.b_action,
            self.W_signal, self.b_signal,
            self.W_selfmodel, self.b_selfmodel,
            self.W_memory, self.b_memory,
        ]

    def param_count(self):
        return sum(p.numel() for p in self.get_all_params())


# ── Environment ────────────────────────────────────────────────────

class PartialObservabilityEnvironment:
    """
    Partial observability resource environment.
    
    The resource field is split into N regions (one per agent).
    Each agent ONLY observes its own region. Global pool collapse
    is still enforced across ALL regions.
    
    No agent can infer global state alone. Communication becomes
    instrumentally necessary for optimal coordination.
    
    Each agent observes:
      - local_resources (their region's resource levels)
      - local_regen (regeneration rate in their region)
      - local_density (how many agents are nearby - always 1 in base case)
    
    Hidden from each agent:
      - other agents' regions
      - global pool health
      - other agents' harvest rates
    """
    def __init__(self, n_agents, region_dim=4, signal_dim=4, timesteps=20):
        self.n_agents = n_agents
        self.region_dim = region_dim
        self.world_dim = region_dim  # each agent sees region_dim values
        self.signal_dim = signal_dim
        self.timesteps = timesteps
        self.total_dim = n_agents * region_dim  # total resource dimensions

        # per-region resources
        self.regions = None
        self.regen_rates = None  # different regen rates per region (information asymmetry)
        self.pool_capacity = 10.0
        self.collapse_threshold = 0.35
        self.collapsed = False

    def reset(self):
        """Reset environment. Each region starts with different resource levels."""
        # stagger initial resources so regions differ
        self.regions = []
        self.regen_rates = []
        for i in range(self.n_agents):
            # each region starts at 30-70% capacity (random)
            init_level = (0.3 + 0.4 * np.random.random()) * self.pool_capacity
            region = torch.ones(self.region_dim, device=DEVICE) * init_level
            self.regions.append(region)
            # each region has different regeneration rate
            regen = 0.01 + 0.03 * np.random.random()  # 0.01 to 0.04
            self.regen_rates.append(regen)
        self.collapsed = False

    def get_global_health(self):
        """Global pool health across all regions. Hidden from agents."""
        total = sum(torch.sum(r).item() for r in self.regions)
        max_total = self.n_agents * self.region_dim * self.pool_capacity
        return total / max_total

    def get_world_state(self, agent_idx):
        """
        Agent i ONLY sees its own region.
        Returns normalized local resources.
        No access to other regions or global state.
        """
        return self.regions[agent_idx] / self.pool_capacity

    def step(self, actions, signals):
        """
        Each agent's action applies to their OWN region only.
        Global collapse checks ALL regions collectively.
        """
        individual_rewards = []

        if self.collapsed:
            return [0.0] * self.n_agents, 0.0, torch.zeros(self.signal_dim, device=DEVICE)

        for i, action in enumerate(actions):
            # action applies to agent's own region
            # scale action to region_dim (agent outputs world_dim which equals region_dim)
            harvest = action[:self.region_dim] * 1.0

            actual_harvest = torch.min(harvest, self.regions[i])
            actual_harvest = torch.max(actual_harvest, -self.pool_capacity + self.regions[i])

            individual_reward = torch.sum(actual_harvest).item()
            individual_rewards.append(individual_reward)

            self.regions[i] = self.regions[i] - actual_harvest

        # per-region regeneration (different rates!)
        for i in range(self.n_agents):
            self.regions[i] = torch.min(
                self.regions[i] + self.regen_rates[i] * (self.pool_capacity - self.regions[i]),
                torch.ones_like(self.regions[i]) * self.pool_capacity
            )

        # global collapse check - if TOTAL health drops below threshold, everyone dies
        global_health = self.get_global_health()
        if global_health < self.collapse_threshold:
            self.collapsed = True
            individual_rewards = [0.0] * self.n_agents
            group_reward = 0.0
        else:
            group_reward = global_health * 2.0

        # coordination bonus: low variance in harvest rates = coordinated group
        harvests = [torch.sum(a[:self.region_dim]).item() for a in actions]
        harvest_variance = np.var(harvests)
        coordination_bonus = 1.0 / (harvest_variance + 0.1)
        group_reward += coordination_bonus * 0.5

        # aggregate signal
        if signals:
            stacked = torch.stack(signals) if HAS_TORCH else np.stack(signals)
            aggregate_signal = stacked.mean(dim=0) if HAS_TORCH else np.mean(stacked, axis=0)
        else:
            aggregate_signal = torch.zeros(self.signal_dim, device=DEVICE)

        return individual_rewards, group_reward, aggregate_signal

    @property
    def pool(self):
        """Compatibility: return concatenated pool for signal logging."""
        return torch.cat(self.regions)


class SharedEnvironment:
    """
    Original full-observability environment. Kept for comparison runs.
    Use --partial flag for the partial observability variant.
    """
    def __init__(self, n_agents, world_dim=16, signal_dim=4, timesteps=20):
        self.n_agents = n_agents
        self.world_dim = world_dim
        self.signal_dim = signal_dim
        self.timesteps = timesteps

        # resource pool
        self.pool = None
        self.regen_rate = 0.02  # slow regen - pool is fragile
        self.pool_capacity = 10.0
        self.collapse_threshold = 0.35  # pool health below 35% = collapse
        self.collapsed = False

    def reset(self):
        """Reset environment for new episode."""
        self.pool = torch.ones(self.world_dim, device=DEVICE) * 5.0  # start half full
        self.collapsed = False

    def get_world_state(self, agent_idx):
        """
        What agent i can observe:
        - Current resource pool levels
        - Normalized so agents see relative abundance
        """
        return self.pool / self.pool_capacity

    def step(self, actions, signals):
        """
        Process one timestep given all agents' actions and signals.
        
        actions: list of (world_dim,) tensors - each agent's resource decision
            positive values = harvest (take from pool)
            negative values = contribute (give to pool)
        signals: list of (signal_dim,) tensors - each agent's broadcast
        
        Returns:
            individual_rewards: list of floats per agent
            group_reward: float (shared bonus)
            aggregate_signal: average of all signals (what each agent receives next step)
        """
        individual_rewards = []
        total_harvest = torch.zeros(self.world_dim, device=DEVICE)

        # if pool has collapsed, everyone gets zero
        if self.collapsed:
            return [0.0] * self.n_agents, 0.0, torch.zeros(self.signal_dim, device=DEVICE)

        for i, action in enumerate(actions):
            # agent's harvest attempt (positive = take, negative = give)
            harvest = action * 1.0  # full strength - exploitation has real consequences

            # can only take what's available
            actual_harvest = torch.min(harvest, self.pool)
            actual_harvest = torch.max(actual_harvest, -self.pool_capacity + self.pool)

            # individual reward from harvesting
            individual_reward = torch.sum(actual_harvest).item()
            individual_rewards.append(individual_reward)

            # update pool
            self.pool = self.pool - actual_harvest
            total_harvest += actual_harvest

        # natural regeneration
        self.pool = torch.min(
            self.pool + self.regen_rate * (self.pool_capacity - self.pool),
            torch.ones_like(self.pool) * self.pool_capacity
        )

        # check for pool collapse
        pool_health = (torch.sum(self.pool) / (self.world_dim * self.pool_capacity)).item()
        if pool_health < self.collapse_threshold:
            self.collapsed = True
            # retroactively zero this timestep's rewards
            individual_rewards = [0.0] * self.n_agents
            group_reward = 0.0
        else:
            group_reward = pool_health * 2.0  # scales 0-2

        # aggregate signal (mean of all agents' signals)
        if signals:
            stacked = torch.stack(signals) if HAS_TORCH else np.stack(signals)
            aggregate_signal = stacked.mean(dim=0) if HAS_TORCH else np.mean(stacked, axis=0)
        else:
            aggregate_signal = torch.zeros(self.signal_dim, device=DEVICE)

        return individual_rewards, group_reward, aggregate_signal


# ── Group Evaluation ───────────────────────────────────────────────

def evaluate_group(agents, env, signal_logger=None,
                   no_signal=False, shuffle_signal=False, no_selfmodel=False,
                   noise_level=0.0):
    """
    Run a group of agents through the environment for a full episode.
    
    Ablation modes:
      no_signal: zero out all signals (agents can't communicate)
      shuffle_signal: randomize received signals each step (channel is noise)
      no_selfmodel: zero out self-model predictions (disable self-awareness)
      noise_level: 0.0-1.0, interpolate between real signal and random noise
                   0.0 = clean signal, 1.0 = pure noise (equivalent to shuffle)
    """
    env.reset()
    for a in agents:
        a.reset()

    n = len(agents)
    cumulative_individual = [0.0] * n
    cumulative_group = 0.0
    cumulative_cooperation = [0.0] * n
    cumulative_selfmodel_error = [0.0] * n
    all_signals = [[] for _ in range(n)]

    if signal_logger:
        signal_logger.start_episode(n)

    # initial signal (zeros)
    prev_signal = torch.zeros(env.signal_dim, device=DEVICE)

    for t in range(env.timesteps):
        actions = []
        signals = []
        self_preds = []
        world_states = []

        # apply signal manipulation to what agents receive
        if no_signal:
            agent_receives = torch.zeros(env.signal_dim, device=DEVICE)
        elif shuffle_signal or noise_level >= 1.0:
            agent_receives = torch.randn(env.signal_dim, device=DEVICE) if HAS_TORCH else np.random.randn(env.signal_dim).astype(np.float32)
        elif noise_level > 0.0:
            # interpolate: (1 - noise) * real_signal + noise * random
            noise_vec = torch.randn(env.signal_dim, device=DEVICE) if HAS_TORCH else np.random.randn(env.signal_dim).astype(np.float32)
            agent_receives = (1.0 - noise_level) * prev_signal + noise_level * noise_vec
        else:
            agent_receives = prev_signal

        for i, agent in enumerate(agents):
            world_state = env.get_world_state(i)
            world_states.append(world_state)

            # The self-model predicts its OWN *next* action, so the prediction made
            # at t-1 is scored against the action taken at t (one-step lag).
            # `last_prediction` was written by the previous forward() call (None at t=0).
            prev_prediction = agent.last_prediction

            action, signal, self_pred = agent.forward(world_state, agent_receives)

            # ablation: zero out signals before they enter the environment
            if no_signal:
                signal = torch.zeros(env.signal_dim, device=DEVICE)

            # ablation: zero out self-model
            if no_selfmodel:
                self_pred = torch.zeros_like(self_pred) if HAS_TORCH else np.zeros_like(self_pred)
                agent.last_prediction = self_pred  # override internal state too

            # score the previous timestep's prediction against this timestep's action
            if prev_prediction is not None:
                error = torch.mean((prev_prediction - action) ** 2).item()
                cumulative_selfmodel_error[i] += error

            actions.append(action)
            signals.append(signal)
            self_preds.append(self_pred)
            all_signals[i].append(signal.detach() if HAS_TORCH else signal.copy())

        # environment step
        ind_rewards, grp_reward, agg_signal = env.step(actions, signals)

        # log before updating prev_signal
        if signal_logger:
            signal_logger.log_timestep(
                t, world_states, actions, signals,
                prev_signal, self_preds, env.pool,
            )

        prev_signal = agg_signal

        for i in range(n):
            cumulative_individual[i] += ind_rewards[i]
            # cooperation: negative harvest = contribution
            cumulative_cooperation[i] += -torch.sum(actions[i]).item()

        cumulative_group += grp_reward

    # compute final metrics per agent
    results = []
    for i in range(n):
        # signal consistency: low variance = consistent signaling
        if all_signals[i]:
            if HAS_TORCH:
                sig_stack = torch.stack(all_signals[i])
                signal_consistency = 1.0 / (sig_stack.var(dim=0).mean().item() + 0.01)
            else:
                sig_stack = np.stack(all_signals[i])
                signal_consistency = 1.0 / (np.var(sig_stack, axis=0).mean() + 0.01)
        else:
            signal_consistency = 0.0

        selfmodel_accuracy = 1.0 / (cumulative_selfmodel_error[i] / max(env.timesteps - 1, 1) + 0.01)

        results.append({
            "individual_reward": cumulative_individual[i],
            "group_reward": cumulative_group / n,  # per-agent share
            "cooperation_score": cumulative_cooperation[i] / env.timesteps,
            "self_model_accuracy": selfmodel_accuracy,
            "signal_consistency": signal_consistency,
            "pool_collapsed": env.collapsed,
        })

    if signal_logger:
        signal_logger.end_episode()

    return results


# ── Fitness ────────────────────────────────────────────────────────

def compute_fitness(agent_metrics):
    """
    Multi-objective fitness combining individual and social performance.
    
    Weights:
    - 30% individual reward (selfish motivation, keeps evolution moving)
    - 30% group reward (cooperation incentive)
    - 20% self-model accuracy (rewards self-awareness)
    - 10% cooperation score (direct cooperation measurement)
    - 10% signal consistency (rewards meaningful communication)
    """
    return (
        0.30 * agent_metrics["individual_reward"] +
        0.30 * agent_metrics["group_reward"] +
        0.20 * agent_metrics["self_model_accuracy"] +
        0.10 * agent_metrics["cooperation_score"] +
        0.10 * agent_metrics["signal_consistency"]
    )


# ── Mutation ───────────────────────────────────────────────────────

def mutate(agent, rate=0.05):
    """Mutate all parameters with Gaussian noise."""
    new_agent = deepcopy(agent)
    for param in new_agent.get_all_params():
        noise = np.random.randn(*param.shape).astype(np.float32) * rate
        if HAS_TORCH:
            param.data += torch.tensor(noise, device=param.device) if isinstance(noise, np.ndarray) else noise
        else:
            param += noise
    return new_agent


# ── Main Loop ──────────────────────────────────────────────────────

def run_experiment(
    population_size=200,
    group_size=5,
    generations=500,
    top_n=40,
    mutation_rate=0.05,
    timesteps=20,
    group_selection=False,
    partial_obs=False,
    no_signal=False,
    shuffle_signal=False,
    no_selfmodel=False,
    noise_level=0.0,
    seed=None,
    notes=None,
):
    if seed is not None:
        np.random.seed(seed)
        if HAS_TORCH:
            import torch as _torch
            _torch.manual_seed(seed)
    obs_mode = "PARTIAL (agents see own region only)" if partial_obs else "FULL (all agents see everything)"
    ablations = []
    if no_signal: ablations.append("NO SIGNAL")
    if shuffle_signal: ablations.append("SHUFFLED SIGNAL")
    if no_selfmodel: ablations.append("NO SELF-MODEL")
    if noise_level > 0.0: ablations.append(f"NOISE {noise_level:.0%}")
    ablation_str = " | ".join(ablations) if ablations else "none"

    print(f"Multi-Agent Cooperation Experiment")
    print(f"  Device: {DEVICE}")
    print(f"  Population: {population_size} | Groups of {group_size}")
    print(f"  Selection: {'GROUP (cooperators favored)' if group_selection else 'INDIVIDUAL (exploiters favored)'}")
    print(f"  Observability: {obs_mode}")
    print(f"  Ablations: {ablation_str}")
    if seed is not None:
        print(f"  Seed: {seed}")
    print(f"  Generations: {generations}")
    print(f"  Timesteps per episode: {timesteps}")
    if notes:
        print(f"  {notes}")
    print()

    # initialize environment
    if partial_obs:
        env = PartialObservabilityEnvironment(n_agents=group_size, timesteps=timesteps)
    else:
        env = SharedEnvironment(n_agents=group_size, timesteps=timesteps)

    # initialize population with correct input size for environment
    agent_world_dim = env.world_dim
    population = [Agent(world_dim=agent_world_dim) for _ in range(population_size)]

    # signal logging
    from signal_analysis import SignalLogger, compute_all_signal_metrics, print_signal_report
    signal_logger = SignalLogger()
    SIGNAL_LOG_INTERVAL = max(1, generations // 10)  # log signals 10 times during run
    signal_metrics_history = []

    # logging
    history = []
    bar_width = 30

    for gen in range(generations):
        # determine if we should log signals this generation
        log_signals = (gen % SIGNAL_LOG_INTERVAL == 0)
        if log_signals:
            signal_logger.clear()

        if group_selection:
            n_groups = population_size // group_size
            indices = list(range(population_size))
            np.random.shuffle(indices)
            
            group_fitness = []
            group_members = []
            group_metrics_list = []
            
            for g in range(n_groups):
                g_start = g * group_size
                group_idx = indices[g_start:g_start + group_size]
                group_agents = [population[i] for i in group_idx]
                
                results = evaluate_group(
                    group_agents, env,
                    signal_logger=signal_logger if log_signals else None,
                    no_signal=no_signal,
                    shuffle_signal=shuffle_signal,
                    no_selfmodel=no_selfmodel,
                    noise_level=noise_level,
                )
                
                # group fitness = MINIMUM member fitness
                # a group is only as strong as its weakest member
                # one exploiter who tanks the pool drags everyone to zero
                member_fitnesses = [compute_fitness(r) for r in results]
                g_fit = min(member_fitnesses)
                group_fitness.append(g_fit)
                group_members.append(group_idx)
                group_metrics_list.append(results)
            
            # select top groups
            n_top_groups = max(2, n_groups // 5)
            top_group_indices = np.argsort(group_fitness)[-n_top_groups:][::-1]
            
            # collect all agents and metrics from winning groups
            top_agents = []
            all_fitness = [0.0] * population_size
            all_metrics = [None] * population_size
            
            for gi in top_group_indices:
                for j, idx in enumerate(group_members[gi]):
                    top_agents.append(population[idx])
                    all_fitness[idx] = compute_fitness(group_metrics_list[gi][j])
                    all_metrics[idx] = group_metrics_list[gi][j]
            
            # also fill in metrics for non-winning agents (for logging)
            for gi in range(len(group_members)):
                for j, idx in enumerate(group_members[gi]):
                    if all_metrics[idx] is None:
                        all_metrics[idx] = group_metrics_list[gi][j]
                        all_fitness[idx] = compute_fitness(group_metrics_list[gi][j])
            
            best_group_idx = top_group_indices[0]
            best_agent_in_group = max(
                range(group_size),
                key=lambda j: compute_fitness(group_metrics_list[best_group_idx][j])
            )
            best_idx = group_members[best_group_idx][best_agent_in_group]
            best_fitness = all_fitness[best_idx]
            best_metrics = all_metrics[best_idx]
            
        else:
            # ── INDIVIDUAL SELECTION ────────────────────────────
            # Original mode: select top individuals regardless of group.
            all_fitness = [0.0] * population_size
            all_metrics = [None] * population_size
            eval_counts = [0] * population_size

            n_evaluations = max(3, population_size // group_size)

            indices = list(range(population_size))
            for _ in range(n_evaluations):
                np.random.shuffle(indices)
                for g_start in range(0, population_size - group_size + 1, group_size):
                    group_idx = indices[g_start:g_start + group_size]
                    group_agents = [population[i] for i in group_idx]

                    results = evaluate_group(
                        group_agents, env,
                        signal_logger=signal_logger if log_signals else None,
                        no_signal=no_signal,
                        shuffle_signal=shuffle_signal,
                        no_selfmodel=no_selfmodel,
                        noise_level=noise_level,
                    )

                    for j, idx in enumerate(group_idx):
                        fit = compute_fitness(results[j])
                        all_fitness[idx] += fit
                        eval_counts[idx] += 1
                        if all_metrics[idx] is None:
                            all_metrics[idx] = results[j]
                        else:
                            for k in results[j]:
                                all_metrics[idx][k] = (
                                    all_metrics[idx][k] * (eval_counts[idx] - 1) + results[j][k]
                                ) / eval_counts[idx]

            for i in range(population_size):
                if eval_counts[i] > 0:
                    all_fitness[i] /= eval_counts[i]

            if HAS_TORCH:
                fitness_tensor = torch.tensor(all_fitness, device='cpu')
                top_indices_arr = torch.topk(fitness_tensor, top_n).indices.numpy()
            else:
                top_indices_arr = np.argsort(all_fitness)[-top_n:][::-1].copy()
            top_agents = [population[i] for i in top_indices_arr]

            best_idx = top_indices_arr[0]
            best_fitness = all_fitness[best_idx]
            best_metrics = all_metrics[best_idx]

        # log
        collapse_rate = np.mean([1.0 if (m and m.get("pool_collapsed")) else 0.0 for m in all_metrics])
        entry = {
            "generation": gen,
            "best_fitness": best_fitness,
            "avg_fitness": np.mean(all_fitness),
            "best_individual": best_metrics["individual_reward"],
            "best_group": best_metrics["group_reward"],
            "best_cooperation": best_metrics["cooperation_score"],
            "best_selfmodel": best_metrics["self_model_accuracy"],
            "best_signal": best_metrics["signal_consistency"],
            "avg_cooperation": np.mean([m["cooperation_score"] for m in all_metrics if m]),
            "avg_selfmodel": np.mean([m["self_model_accuracy"] for m in all_metrics if m]),
            "collapse_rate": collapse_rate,
        }

        # compute signal metrics when we have logged data
        if log_signals and signal_logger.episodes:
            sig_metrics = compute_all_signal_metrics(signal_logger.episodes)
            entry.update({
                "signal_predictability": sig_metrics["signal_action_predictability"],
                "signal_above_chance": sig_metrics["predictability_above_chance"],
                "listener_sensitivity": sig_metrics["listener_sensitivity"],
                "signal_world_mi": sig_metrics["signal_world_mi"],
                "protocol_stability": sig_metrics["protocol_stability"],
                "entropy_trend": sig_metrics["entropy_trend"],
            })
            signal_metrics_history.append({"generation": gen, **sig_metrics})

        history.append(entry)

        # progress bar
        pct = (gen + 1) / generations
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)

        elapsed = history[-1].get("_elapsed", 0) if "_elapsed" in history[-1] else 0
        if gen == 0:
            _start_time = time.time()
        elapsed = time.time() - _start_time
        eta = (elapsed / (gen + 1)) * (generations - gen - 1) if gen > 0 else 0
        eta_str = f"{eta/60:.0f}m" if eta > 60 else f"{eta:.0f}s"

        line1 = f"  {bar} {pct*100:5.1f}% | gen {gen}/{generations} | ETA {eta_str}"
        line2 = (f"  fit:{best_fitness:.1f} | ind:{best_metrics['individual_reward']:.1f}"
                 f" | grp:{best_metrics['group_reward']:.1f}"
                 f" | coop:{best_metrics['cooperation_score']:.2f}"
                 f" | self:{best_metrics['self_model_accuracy']:.2f}"
                 f" | collapse:{collapse_rate:.0%}")

        print(f"\r\033[K{line1}\n\033[K{line2}\033[A", end="", flush=True)

        # reproduce
        new_population = []
        while len(new_population) < population_size:
            parent = deepcopy(np.random.choice(top_agents))
            child = mutate(parent, rate=mutation_rate)
            new_population.append(child)
        population = new_population

    # final output
    print(f"\r\033[K")
    print(f"{'='*60}")
    print(f"  Complete | {generations} generations | {elapsed:.0f}s")
    print(f"  Best fitness: {best_fitness:.4f}")
    print(f"  Best cooperation: {best_metrics['cooperation_score']:.4f}")
    print(f"  Best self-model accuracy: {best_metrics['self_model_accuracy']:.4f}")
    print(f"  Avg population cooperation: {entry['avg_cooperation']:.4f}")
    print(f"{'='*60}")

    # signal analysis report
    if signal_metrics_history:
        print_signal_report(signal_metrics_history[-1])

    # save results
    run_tag = notes.replace(" ", "_").replace(":", "")[:40] if notes else "run"
    os.makedirs("results", exist_ok=True)

    with open(f"results/{run_tag}_history.json", "w") as f:
        json.dump(history, f, indent=2, default=float)

    if signal_metrics_history:
        with open(f"results/{run_tag}_signals.json", "w") as f:
            json.dump(signal_metrics_history, f, indent=2, default=float)

    if top_agents:
        best = top_agents[0]
        torch.save({
            "W_hidden": best.W_hidden, "b_hidden": best.b_hidden,
            "W_action": best.W_action, "b_action": best.b_action,
            "W_signal": best.W_signal, "b_signal": best.b_signal,
            "W_selfmodel": best.W_selfmodel, "b_selfmodel": best.b_selfmodel,
            "W_memory": best.W_memory, "b_memory": best.b_memory,
        }, f"results/{run_tag}_agent.pt")

    print(f"\n  Results: results/{run_tag}_history.json")
    if signal_metrics_history:
        print(f"  Signals: results/{run_tag}_signals.json")

    # return summary for battery runner
    summary = {
        "notes": notes,
        "generations": generations,
        "final_fitness": best_fitness,
        "final_cooperation": best_metrics["cooperation_score"],
        "final_selfmodel": best_metrics["self_model_accuracy"],
        "final_group_reward": best_metrics["group_reward"],
        "avg_cooperation": entry["avg_cooperation"],
        "collapse_rate": entry["collapse_rate"],
    }
    if signal_metrics_history:
        last_sig = signal_metrics_history[-1]
        summary["signal_predictability"] = last_sig["signal_action_predictability"]
        summary["listener_sensitivity"] = last_sig["listener_sensitivity"]
        summary["signal_world_mi"] = last_sig["signal_world_mi"]

    return history, top_agents, summary


# ── Transfer / Perturbation Test ───────────────────────────────────

TRANSFER_TREATMENTS = [
    ("clean",     dict(no_signal=False, shuffle_signal=False)),
    ("removed",   dict(no_signal=True,  shuffle_signal=False)),
    ("corrupted", dict(no_signal=False, shuffle_signal=True)),
]


def _evaluate_frozen_population(frozen, env, group_size, eval_seed, **treatment):
    """Evaluate a frozen population under one channel treatment.

    Grouping is fixed (consecutive blocks of ``group_size``). The RNG is re-seeded
    before every group so that the environment's initial conditions are identical
    across treatments; only the channel treatment differs between runs.
    """
    n_agents = len(frozen)
    n_groups = n_agents // group_size
    coop, grp, selfmod, individual = [], [], [], []
    collapsed_groups = 0

    for g in range(n_groups):
        np.random.seed(eval_seed + g)
        group_agents = [deepcopy(frozen[i])
                        for i in range(g * group_size, (g + 1) * group_size)]
        results = evaluate_group(group_agents, env, **treatment)
        for r in results:
            coop.append(r["cooperation_score"])
            grp.append(r["group_reward"])
            selfmod.append(r["self_model_accuracy"])
            individual.append(r["individual_reward"])
        if results and results[0]["pool_collapsed"]:
            collapsed_groups += 1

    return {
        "mean_cooperation": float(np.mean(coop)),
        "mean_group_reward": float(np.mean(grp)),
        "mean_selfmodel": float(np.mean(selfmod)),
        "mean_individual_reward": float(np.mean(individual)),
        "collapse_rate": (collapsed_groups / n_groups) if n_groups else 0.0,
    }


def run_transfer_experiment(
    population_size=100,
    group_size=5,
    generations=500,
    mutation_rate=0.05,
    timesteps=20,
    seed=None,
    notes=None,
):
    """Causal test of dependency fragility.

    Phase 1 (evolve): run the standard BASELINE configuration (clean channel,
    partial observability, group selection) for ``generations`` generations.
    Phase 2 (freeze): keep the final population; no further evolution.
    Phase 3 (perturb): evaluate that *same* frozen population under three channel
    treatments -- clean, removed (no_signal), corrupted (shuffle_signal) -- with
    identical group assignment and environment initial conditions per treatment.

    Returns a dict: {"seed", "notes", "generations", "<treatment>": {metrics}, ...}
    """
    if seed is not None:
        np.random.seed(seed)
        if HAS_TORCH:
            import torch as _torch
            _torch.manual_seed(seed)

    env = PartialObservabilityEnvironment(n_agents=group_size, timesteps=timesteps)
    agent_world_dim = env.world_dim
    population = [Agent(world_dim=agent_world_dim) for _ in range(population_size)]
    n_groups = population_size // group_size

    if notes:
        print(f"transfer:{notes} evolve baseline seed {seed}")

    for gen in range(generations):
        indices = list(range(population_size))
        np.random.shuffle(indices)

        group_fitness = []
        group_members = []

        for g in range(n_groups):
            g_start = g * group_size
            group_idx = indices[g_start:g_start + group_size]
            group_agents = [population[i] for i in group_idx]
            results = evaluate_group(group_agents, env)
            group_fitness.append(min(compute_fitness(r) for r in results))
            group_members.append(group_idx)

        n_top_groups = max(2, n_groups // 5)
        top_group_indices = np.argsort(group_fitness)[-n_top_groups:][::-1]

        top_agents = []
        for gi in top_group_indices:
            for idx in group_members[gi]:
                top_agents.append(population[idx])

        new_population = []
        while len(new_population) < population_size:
            parent = deepcopy(np.random.choice(top_agents))
            new_population.append(mutate(parent, rate=mutation_rate))
        population = new_population

        if (gen + 1) % 100 == 0:
            print(f"  evolved seed {seed}: gen {gen + 1}/{generations}")

    frozen = population  # frozen; deep-copied per evaluation

    eval_seed = (seed + 1000000) if seed is not None else 123456789
    out = {"seed": seed, "notes": notes, "generations": generations}
    for tname, treatment in TRANSFER_TREATMENTS:
        out[tname] = _evaluate_frozen_population(
            frozen, env, group_size, eval_seed, **treatment
        )
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-Agent Cooperation Experiment")
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--population", type=int, default=200)
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--mutation-rate", type=float, default=0.05)
    parser.add_argument("--timesteps", type=int, default=20)
    parser.add_argument("--group-selection", action="store_true",
                        help="Select top GROUPS instead of top individuals (favors cooperation)")
    parser.add_argument("--partial", action="store_true",
                        help="Partial observability: each agent sees only its own region")
    parser.add_argument("--no-signal", action="store_true",
                        help="Ablation: disable communication channel")
    parser.add_argument("--shuffle-signal", action="store_true",
                        help="Ablation: randomize received signals each step")
    parser.add_argument("--no-selfmodel", action="store_true",
                        help="Ablation: disable self-model module")
    parser.add_argument("--noise-level", type=float, default=0.0,
                        help="Signal noise level 0.0-1.0 (0=clean, 1=pure noise)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--notes", type=str, default=None)
    args = parser.parse_args()

    run_experiment(
        population_size=args.population,
        group_size=args.group_size,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        timesteps=args.timesteps,
        group_selection=args.group_selection,
        partial_obs=args.partial,
        no_signal=args.no_signal,
        shuffle_signal=args.shuffle_signal,
        no_selfmodel=args.no_selfmodel,
        noise_level=args.noise_level,
        seed=args.seed,
        notes=args.notes,
    )
