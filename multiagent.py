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

class SharedEnvironment:
    """
    A shared resource environment where N agents interact.
    
    Resources:
    - Pool of shared resources that agents can harvest or contribute to
    - Individual resources that agents maintain privately
    - Harvesting depletes the pool; contributing replenishes it
    
    Dynamics:
    - Resources regenerate slowly (tragedy of the commons possible)
    - Agents can signal each other (cheap talk)
    - Group performance bonus when pool stays healthy
    - Individual performance from private resource accumulation
    
    This creates a social dilemma: selfish harvesting pays individually
    but destroys group outcomes. Cooperation pays collectively but
    is exploitable by free-riders. Classic multi-agent problem with
    well-studied theory to compare against.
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

def evaluate_group(agents, env):
    """
    Run a group of agents through the environment for a full episode.
    
    Returns per-agent metrics dict with:
    - total_reward: individual + group rewards
    - individual_reward: selfish resource accumulation
    - group_reward: shared pool health bonus
    - cooperation_score: how much agent contributed vs harvested
    - self_model_accuracy: how well agent predicted own actions
    - signal_consistency: how stable agent's signals are over time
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

    # initial signal (zeros)
    prev_signal = torch.zeros(env.signal_dim, device=DEVICE)

    for t in range(env.timesteps):
        actions = []
        signals = []

        for i, agent in enumerate(agents):
            world_state = env.get_world_state(i)
            action, signal, self_pred = agent.forward(world_state, prev_signal)
            actions.append(action)
            signals.append(signal)
            all_signals[i].append(signal.detach() if HAS_TORCH else signal.copy())

            # self-model accuracy (compare prediction from LAST step to THIS action)
            if agent.last_prediction is not None and t > 0:
                # last_prediction was made at t-1, predicting action at t
                # but we stored it after forward(), so we compare with previous
                pass  # handled below

        # measure self-model accuracy using two-step lag
        if t > 0:
            for i, agent in enumerate(agents):
                if agent.last_prediction is not None and agent.last_action is not None:
                    error = torch.mean((agent.last_prediction - agent.last_action) ** 2).item()
                    cumulative_selfmodel_error[i] += error

        # environment step
        ind_rewards, grp_reward, agg_signal = env.step(actions, signals)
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
    notes=None,
):
    print(f"Multi-Agent Cooperation Experiment")
    print(f"  Device: {DEVICE}")
    print(f"  Population: {population_size} | Groups of {group_size}")
    print(f"  Selection: {'GROUP (cooperators favored)' if group_selection else 'INDIVIDUAL (exploiters favored)'}")
    print(f"  Generations: {generations}")
    print(f"  Timesteps per episode: {timesteps}")
    if notes:
        print(f"  {notes}")
    print()

    # initialize population
    population = [Agent() for _ in range(population_size)]
    env = SharedEnvironment(n_agents=group_size, timesteps=timesteps)

    # logging
    history = []
    bar_width = 30

    for gen in range(generations):
        if group_selection:
            # ── GROUP SELECTION ─────────────────────────────────
            # Form random groups. Evaluate each group. Select top GROUPS.
            # All members of winning groups reproduce. This is how
            # cooperation evolves in biology: groups that cooperate
            # outcompete groups that don't.
            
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
                
                results = evaluate_group(group_agents, env)
                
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

                    results = evaluate_group(group_agents, env)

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

    # save results
    os.makedirs("results", exist_ok=True)

    with open("results/multiagent_history.json", "w") as f:
        json.dump(history, f, indent=2, default=float)

    if top_agents:
        best = top_agents[0]
        torch.save({
            "W_hidden": best.W_hidden, "b_hidden": best.b_hidden,
            "W_action": best.W_action, "b_action": best.b_action,
            "W_signal": best.W_signal, "b_signal": best.b_signal,
            "W_selfmodel": best.W_selfmodel, "b_selfmodel": best.b_selfmodel,
            "W_memory": best.W_memory, "b_memory": best.b_memory,
        }, "results/best_agent.pt")

    print(f"  Results: results/multiagent_history.json")
    print(f"  Best agent: results/best_agent.pt")

    return history, top_agents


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
    parser.add_argument("--notes", type=str, default=None)
    args = parser.parse_args()

    run_experiment(
        population_size=args.population,
        group_size=args.group_size,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        timesteps=args.timesteps,
        group_selection=args.group_selection,
        notes=args.notes,
    )
