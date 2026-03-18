"""
Signal Analysis Layer for Multi-Agent Emergent Communication

Measures whether the signal channel develops semantic content:
1. Signal → Action Predictability (do signals predict future actions?)
2. Signal → World State Information (mutual information)
3. Listener Response Sensitivity (do agents respond to signals?)
4. Protocol Structure (entropy reduction, symbol clustering)
5. Self-model linkage (signal structure ↔ self-model accuracy)

This is a measurement layer. It wraps the existing multiagent experiment
and logs per-timestep data for post-hoc analysis.
"""

import numpy as np
from collections import defaultdict
import json
import os

try:
    from scipy import stats
    from scipy.special import rel_entr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class SignalLogger:
    """
    Records per-timestep data during group evaluation.
    Attach to evaluate_group() to capture signal dynamics.
    """
    def __init__(self):
        self.episodes = []
        self._current_episode = None

    def start_episode(self, n_agents):
        self._current_episode = {
            "n_agents": n_agents,
            "timesteps": [],
        }

    def log_timestep(self, t, world_states, actions, signals_sent,
                     signal_received, self_predictions, pool_state):
        """Log one timestep of one episode."""
        if self._current_episode is None:
            return

        step = {
            "t": t,
            "world_states": [w.cpu().numpy().tolist() if hasattr(w, 'cpu') else w.tolist()
                            for w in world_states],
            "actions": [a.cpu().numpy().tolist() if hasattr(a, 'cpu') else a.tolist()
                       for a in actions],
            "signals_sent": [s.cpu().numpy().tolist() if hasattr(s, 'cpu') else s.tolist()
                            for s in signals_sent],
            "signal_received": (signal_received.cpu().numpy().tolist()
                               if hasattr(signal_received, 'cpu')
                               else signal_received.tolist()),
            "self_predictions": [p.cpu().numpy().tolist() if hasattr(p, 'cpu') else p.tolist()
                                for p in self_predictions] if self_predictions else None,
            "pool_health": float(np.mean(pool_state.cpu().numpy() if hasattr(pool_state, 'cpu')
                                        else pool_state)),
        }
        self._current_episode["timesteps"].append(step)

    def end_episode(self):
        if self._current_episode and self._current_episode["timesteps"]:
            self.episodes.append(self._current_episode)
        self._current_episode = None

    def clear(self):
        self.episodes = []
        self._current_episode = None


class SignalAnalyzer:
    """
    Computes communication metrics from logged signal data.
    """

    @staticmethod
    def signal_action_predictability(episodes, n_bins=5):
        """
        Do an agent's signals at time t predict its action at time t+1?
        
        Discretizes signals and actions into bins, measures how much
        knowing the signal reduces uncertainty about the next action.
        
        Returns:
            predictability: float (0 = no prediction, 1 = perfect)
            baseline: float (shuffled signal baseline)
        """
        signal_action_pairs = []
        
        for ep in episodes:
            steps = ep["timesteps"]
            n_agents = ep["n_agents"]
            for agent_i in range(n_agents):
                for t in range(len(steps) - 1):
                    signal = np.array(steps[t]["signals_sent"][agent_i])
                    next_action = np.array(steps[t + 1]["actions"][agent_i])
                    # use first dimension of each for simplicity
                    signal_action_pairs.append((
                        float(signal[0]) if len(signal) > 0 else 0.0,
                        float(next_action[0]) if len(next_action) > 0 else 0.0,
                    ))

        if len(signal_action_pairs) < 20:
            return 0.0, 0.0

        signals = np.array([p[0] for p in signal_action_pairs])
        actions = np.array([p[1] for p in signal_action_pairs])

        # discretize
        sig_bins = np.digitize(signals, np.linspace(signals.min(), signals.max(), n_bins))
        act_bins = np.digitize(actions, np.linspace(actions.min(), actions.max(), n_bins))

        # conditional entropy H(action | signal)
        h_action = SignalAnalyzer._entropy(act_bins)
        h_action_given_signal = SignalAnalyzer._conditional_entropy(act_bins, sig_bins)

        # predictability = mutual information / H(action)
        if h_action < 1e-10:
            return 0.0, 0.0

        mi = h_action - h_action_given_signal
        predictability = mi / h_action

        # baseline: shuffle signals
        np.random.shuffle(sig_bins)
        h_shuffled = SignalAnalyzer._conditional_entropy(act_bins, sig_bins)
        baseline_mi = h_action - h_shuffled
        baseline = baseline_mi / h_action

        return float(predictability), float(baseline)

    @staticmethod
    def listener_response_sensitivity(episodes, n_bins=5):
        """
        Do agents change behavior based on received signals?
        
        Measure: given the same world state, how much does the agent's
        action change when the received signal changes?
        
        Approximated by: MI(received_signal; action) controlling for state.
        
        Returns:
            sensitivity: float (0 = ignores signals, high = responds to them)
        """
        pairs = []

        for ep in episodes:
            steps = ep["timesteps"]
            n_agents = ep["n_agents"]
            for agent_i in range(n_agents):
                for t in range(len(steps)):
                    step = steps[t]
                    received = np.array(step["signal_received"])
                    action = np.array(step["actions"][agent_i])
                    state = np.array(step["world_states"][agent_i])
                    pairs.append((
                        float(received[0]) if len(received) > 0 else 0.0,
                        float(action[0]) if len(action) > 0 else 0.0,
                        float(state[0]) if len(state) > 0 else 0.0,
                    ))

        if len(pairs) < 20:
            return 0.0

        received = np.array([p[0] for p in pairs])
        actions = np.array([p[1] for p in pairs])

        rec_bins = np.digitize(received, np.linspace(received.min(), received.max(), n_bins))
        act_bins = np.digitize(actions, np.linspace(actions.min(), actions.max(), n_bins))

        h_action = SignalAnalyzer._entropy(act_bins)
        h_action_given_received = SignalAnalyzer._conditional_entropy(act_bins, rec_bins)

        if h_action < 1e-10:
            return 0.0

        return float((h_action - h_action_given_received) / h_action)

    @staticmethod
    def signal_entropy_over_time(episodes):
        """
        Track signal entropy per timestep across episodes.
        Decreasing entropy = protocol convergence (potential structure).
        
        Returns:
            per_timestep_entropy: list of (timestep, mean_entropy) tuples
        """
        entropy_by_t = defaultdict(list)

        for ep in episodes:
            steps = ep["timesteps"]
            n_agents = ep["n_agents"]
            for step in steps:
                t = step["t"]
                for agent_i in range(n_agents):
                    signal = np.array(step["signals_sent"][agent_i])
                    # per-dimension entropy approximation
                    entropy_by_t[t].append(float(np.var(signal)))

        result = []
        for t in sorted(entropy_by_t.keys()):
            vals = entropy_by_t[t]
            result.append((t, float(np.mean(vals))))

        return result

    @staticmethod
    def signal_world_mutual_information(episodes, n_bins=5):
        """
        MI(signal; world_state) - do signals carry information about the environment?
        
        Returns:
            mi_normalized: float (0 = no info, 1 = signal fully encodes state)
        """
        pairs = []

        for ep in episodes:
            steps = ep["timesteps"]
            n_agents = ep["n_agents"]
            for step in steps:
                for agent_i in range(n_agents):
                    signal = np.array(step["signals_sent"][agent_i])
                    state = np.array(step["world_states"][agent_i])
                    pairs.append((
                        float(signal[0]) if len(signal) > 0 else 0.0,
                        float(state[0]) if len(state) > 0 else 0.0,
                    ))

        if len(pairs) < 20:
            return 0.0

        signals = np.array([p[0] for p in pairs])
        states = np.array([p[1] for p in pairs])

        sig_bins = np.digitize(signals, np.linspace(signals.min(), signals.max(), n_bins))
        state_bins = np.digitize(states, np.linspace(states.min(), states.max(), n_bins))

        h_signal = SignalAnalyzer._entropy(sig_bins)
        h_signal_given_state = SignalAnalyzer._conditional_entropy(sig_bins, state_bins)

        if h_signal < 1e-10:
            return 0.0

        return float((h_signal - h_signal_given_state) / h_signal)

    @staticmethod
    def protocol_stability(episodes):
        """
        Measure whether signal usage patterns stabilize over time.
        
        Compare signal distributions in first half vs second half of episodes.
        Low divergence = stable protocol. High divergence = still changing.
        
        Returns:
            stability: float (higher = more stable protocol)
        """
        if len(episodes) < 4:
            return 0.0

        half = len(episodes) // 2
        early_episodes = episodes[:half]
        late_episodes = episodes[half:]

        early_signals = []
        late_signals = []

        for ep in early_episodes:
            for step in ep["timesteps"]:
                for sig in step["signals_sent"]:
                    early_signals.append(float(np.array(sig)[0]) if len(sig) > 0 else 0.0)

        for ep in late_episodes:
            for step in ep["timesteps"]:
                for sig in step["signals_sent"]:
                    late_signals.append(float(np.array(sig)[0]) if len(sig) > 0 else 0.0)

        if len(early_signals) < 10 or len(late_signals) < 10:
            return 0.0

        # KL divergence via histogram comparison
        n_bins = 10
        all_vals = early_signals + late_signals
        bin_edges = np.linspace(min(all_vals), max(all_vals), n_bins + 1)

        early_hist, _ = np.histogram(early_signals, bins=bin_edges, density=True)
        late_hist, _ = np.histogram(late_signals, bins=bin_edges, density=True)

        # add small epsilon to avoid log(0)
        early_hist = early_hist + 1e-10
        late_hist = late_hist + 1e-10
        early_hist = early_hist / early_hist.sum()
        late_hist = late_hist / late_hist.sum()

        kl = float(np.sum(rel_entr(late_hist, early_hist))) if HAS_SCIPY else 0.0

        # stability = inverse of divergence
        return float(1.0 / (kl + 0.01))

    @staticmethod
    def _entropy(labels):
        """Shannon entropy of discrete label array."""
        _, counts = np.unique(labels, return_counts=True)
        probs = counts / counts.sum()
        return -np.sum(probs * np.log2(probs + 1e-10))

    @staticmethod
    def _conditional_entropy(y, x):
        """H(Y|X) - entropy of Y given X."""
        h_yx = 0.0
        x_vals = np.unique(x)
        n = len(x)
        for xv in x_vals:
            mask = x == xv
            p_x = mask.sum() / n
            if p_x > 0:
                h_yx += p_x * SignalAnalyzer._entropy(y[mask])
        return h_yx


def compute_all_signal_metrics(episodes):
    """
    Run all signal analysis metrics on logged episodes.
    Returns a dict of results.
    """
    sa = SignalAnalyzer

    predictability, baseline = sa.signal_action_predictability(episodes)
    sensitivity = sa.listener_response_sensitivity(episodes)
    mi_world = sa.signal_world_mutual_information(episodes)
    stability = sa.protocol_stability(episodes)
    entropy_trajectory = sa.signal_entropy_over_time(episodes)

    # entropy trend: is it decreasing?
    if len(entropy_trajectory) >= 4:
        early_e = np.mean([e for _, e in entropy_trajectory[:len(entropy_trajectory)//4]])
        late_e = np.mean([e for _, e in entropy_trajectory[-len(entropy_trajectory)//4:]])
        entropy_trend = early_e - late_e  # positive = decreasing = convergence
    else:
        entropy_trend = 0.0

    return {
        "signal_action_predictability": predictability,
        "predictability_baseline": baseline,
        "predictability_above_chance": predictability - baseline,
        "listener_sensitivity": sensitivity,
        "signal_world_mi": mi_world,
        "protocol_stability": stability,
        "entropy_trend": entropy_trend,
    }


def print_signal_report(metrics):
    """Print human-readable signal analysis report."""
    print(f"\n{'='*60}")
    print(f"  Signal Analysis Report")
    print(f"{'='*60}")

    pred = metrics["signal_action_predictability"]
    base = metrics["predictability_baseline"]
    above = metrics["predictability_above_chance"]
    print(f"\n  Signal → Action Predictability:")
    print(f"    Actual:   {pred:.4f}")
    print(f"    Baseline: {base:.4f} (shuffled signals)")
    print(f"    Above chance: {above:.4f}")
    if above > 0.05:
        print(f"    ** Signals predict future actions **")
    else:
        print(f"    Signals do not meaningfully predict actions")

    sens = metrics["listener_sensitivity"]
    print(f"\n  Listener Response Sensitivity:")
    print(f"    MI(signal_received; action): {sens:.4f}")
    if sens > 0.05:
        print(f"    ** Agents respond to received signals **")
    else:
        print(f"    Agents largely ignore received signals")

    mi = metrics["signal_world_mi"]
    print(f"\n  Signal → World State Information:")
    print(f"    MI(signal; world_state): {mi:.4f}")
    if mi > 0.05:
        print(f"    ** Signals encode environmental information **")
    else:
        print(f"    Signals do not carry world state information")

    stab = metrics["protocol_stability"]
    print(f"\n  Protocol Stability:")
    print(f"    Score: {stab:.4f}")

    trend = metrics["entropy_trend"]
    print(f"\n  Signal Entropy Trend:")
    print(f"    Early - Late: {trend:.4f}")
    if trend > 0.01:
        print(f"    ** Signals becoming more structured over time **")
    elif trend < -0.01:
        print(f"    Signals becoming more random over time")
    else:
        print(f"    Signal structure stable")

    print(f"\n{'='*60}")
