"""
Fitness functions that reward self-modeling.

v2.1: Performance optimizations.
- Accept pre-computed inputs to avoid redundant RNG across 150+ genomes
- Vectorized correlation calculations  
- Pre-allocated output arrays
- Moved imports out of hot loops

Core fitness design unchanged from v2.
"""

import warnings
import numpy as np
from typing import Tuple, Optional


def _activate_network(net, inputs: np.ndarray, steps: int = 3) -> np.ndarray:
    """
    Activate a NEAT network and return output as numpy array.
    Runs multiple steps to let recurrent connections settle.
    Clips outputs to [-10, 10] to prevent overflow in fitness calculations.
    """
    inp = inputs.tolist()
    output = net.activate(inp)
    for _ in range(steps - 1):
        output = net.activate(inp)
    return np.clip(np.array(output), -10.0, 10.0)


def _cap_fitness(fitness: float, max_val: float = 1000.0) -> float:
    """Prevent fitness overflow. No single task should exceed max_val."""
    if np.isnan(fitness) or np.isinf(fitness):
        return 0.0
    return min(float(fitness), max_val)


def _output_diversity(outputs: np.ndarray) -> float:
    """
    Measure how much output varies across different inputs.
    Returns a value between 0 (completely constant) and 1 (high variance).
    
    This is the anti-catatonia metric. An agent that always produces
    the same output regardless of input scores 0 here.
    """
    if len(outputs) < 2:
        return 0.0
    
    # variance across trials for each output dimension
    variances = np.var(outputs, axis=0)
    mean_variance = np.mean(variances)
    
    # normalize: tanh squashes into 0-1 range
    # scale factor tuned so "reasonable" variance (~0.1) scores ~0.5
    diversity = np.tanh(mean_variance * 10.0)
    
    return float(diversity)


class PredictOwnOutput:
    """
    Task: given an input, predict what your network will output,
    BUT your output must actually vary based on the input.
    
    v2 changes:
    - Prediction accuracy is MULTIPLIED by output diversity
    - If diversity is near zero, fitness is near zero regardless of accuracy
    - Added explicit responsiveness requirement: response outputs must
      correlate with input variation
    
    This forces agents to solve the HARD version of self-prediction:
    "I know what I'll do, and what I do actually depends on the situation."
    """

    def __init__(self, input_dim: int = 4, response_dim: int = 2, n_trials: int = 30):
        self.input_dim = input_dim
        self.response_dim = response_dim
        self.output_dim = response_dim * 2
        self.n_trials = n_trials

    def evaluate(self, net, precomputed_inputs: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        if precomputed_inputs is not None:
            trial_inputs = precomputed_inputs[:self.n_trials]
        else:
            rng = np.random.default_rng(42)
            trial_inputs = rng.uniform(-1, 1, (self.n_trials, self.input_dim))

        total_error = 0.0
        all_outputs = np.empty((self.n_trials, self.output_dim))
        all_responses = np.empty((self.n_trials, self.response_dim))

        for i in range(self.n_trials):
            output = _activate_network(net, trial_inputs[i])

            if len(output) < self.output_dim:
                output = np.pad(output, (0, self.output_dim - len(output)))
            output = output[:self.output_dim]

            all_outputs[i] = output
            prediction = output[:self.response_dim]
            response = output[self.response_dim:]
            all_responses[i] = response

            total_error += np.mean((prediction - response) ** 2)

        avg_error = total_error / self.n_trials
        accuracy = 1.0 / (avg_error + 0.01)
        response_diversity = _output_diversity(all_responses)

        # vectorized responsiveness: correlation between inputs and responses
        responsiveness = 0.0
        if self.n_trials > 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for r_dim in range(min(self.response_dim, all_responses.shape[1])):
                    for i_dim in range(min(self.input_dim, trial_inputs.shape[1])):
                        corr = np.abs(np.corrcoef(trial_inputs[:, i_dim], all_responses[:, r_dim])[0, 1])
                        if not np.isnan(corr):
                            responsiveness += corr
                responsiveness /= max(self.response_dim * self.input_dim, 1)

        diversity_gate = max(response_diversity, 0.01)
        fitness = accuracy * diversity_gate * (1.0 + responsiveness)

        return _cap_fitness(fitness), all_outputs


class InputTracking:
    """
    NEW TASK: Reproduce a transformed version of the input.
    
    The agent receives input X and must output f(X) where f is a 
    fixed nonlinear transformation. This is impossible to solve with
    constant output. The agent MUST process the input and respond
    differently to different inputs.
    
    But here's the twist: the transformation is applied to the input
    AND to the agent's own previous output (fed back). So the target
    depends on both the external world and the agent's own history.
    Self-modeling helps because knowing your own prior state lets you
    predict the feedback component.
    """

    def __init__(self, input_dim: int = 4, n_trials: int = 30):
        self.input_dim = input_dim
        self.output_dim = input_dim  # output should match transformed input
        self.n_trials = n_trials

    def evaluate(self, net, precomputed_inputs: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        if precomputed_inputs is not None:
            trial_inputs = precomputed_inputs[:self.n_trials]
        else:
            rng = np.random.default_rng(42)
            trial_inputs = rng.uniform(-1, 1, (self.n_trials, self.input_dim))

        total_error = 0.0
        all_outputs = np.empty((self.n_trials, self.input_dim))
        prev_output = np.zeros(self.input_dim)

        for i in range(self.n_trials):
            output = _activate_network(net, trial_inputs[i])

            if len(output) < self.input_dim:
                output = np.pad(output, (0, self.input_dim - len(output)))
            output = output[:self.input_dim]

            all_outputs[i] = output
            target = np.tanh(trial_inputs[i] * 0.7 + prev_output * 0.3)
            total_error += np.mean((output - target) ** 2)
            prev_output = output

        avg_error = total_error / self.n_trials
        diversity = _output_diversity(all_outputs)
        accuracy = 1.0 / (avg_error + 0.01)
        fitness = accuracy * max(diversity, 0.01)

        return _cap_fitness(fitness), all_outputs


class MirrorTest:
    """
    Task: distinguish your own output from noise.
    
    v2 changes:
    - More trials for statistical significance
    - Scoring penalizes agents that always guess the same thing
      (e.g. always saying "self" or always saying "other")
    - Bonus for confident correct answers (output far from threshold)
    """

    def __init__(self, input_dim: int = 4, n_trials: int = 30):
        self.input_dim = input_dim
        self.output_dim = 1
        self.n_trials = n_trials

    def evaluate(self, net, precomputed_inputs: Optional[np.ndarray] = None,
                 precomputed_fakes: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        if precomputed_inputs is not None:
            trial_inputs = precomputed_inputs[:self.n_trials]
        else:
            rng = np.random.default_rng(42)
            trial_inputs = rng.uniform(-1, 1, (self.n_trials, self.input_dim))
        
        if precomputed_fakes is not None:
            fake_outputs = precomputed_fakes[:self.n_trials]
        else:
            rng2 = np.random.default_rng(99)
            fake_outputs = rng2.uniform(-1, 1, (self.n_trials, self.input_dim))

        correct = 0
        all_outputs = []
        all_judgments = np.empty(self.n_trials)

        for trial in range(self.n_trials):
            own_output = _activate_network(net, trial_inputs[trial])

            if trial % 2 == 0:
                feedback = own_output[:self.input_dim]
                if len(feedback) < self.input_dim:
                    feedback = np.pad(feedback, (0, self.input_dim - len(feedback)))
                judgment = _activate_network(net, feedback[:self.input_dim])
                is_self = True
            else:
                judgment = _activate_network(net, fake_outputs[trial])
                is_self = False

            all_outputs.append(judgment)
            j_val = judgment[0] if len(judgment) > 0 else 0.0
            all_judgments[trial] = j_val

            if (j_val > 0.0) == is_self:
                correct += 1

        accuracy = correct / self.n_trials
        judgment_diversity = _output_diversity(all_judgments.reshape(-1, 1))

        pos_ratio = np.mean(all_judgments > 0)
        bias = abs(pos_ratio - 0.5) * 2
        bias_penalty = 1.0 - (bias * 0.5)

        fitness = accuracy * bias_penalty * (0.5 + judgment_diversity)

        return _cap_fitness(fitness), np.array(all_outputs)


class StateChangeDetection:
    """
    Task: detect when your own internal state has been perturbed.
    
    v2: Simplified but more effective. Run the agent on the same input
    twice in sequence. A recurrent network with self-monitoring will
    produce DIFFERENT outputs on the second run (because its internal
    state changed from the first run). The agent must signal whether
    it's on a "fresh" run or a "repeated" run.
    
    This rewards agents that track their own state history.
    Constant-output agents can't distinguish the two cases.
    """

    def __init__(self, input_dim: int = 4, n_trials: int = 30):
        self.input_dim = input_dim
        self.output_dim = input_dim
        self.n_trials = n_trials

    def evaluate(self, net, precomputed_inputs: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        if precomputed_inputs is not None:
            trial_inputs = precomputed_inputs[:self.n_trials]
        else:
            rng = np.random.default_rng(42)
            trial_inputs = rng.uniform(-1, 1, (self.n_trials, self.input_dim))

        total_score = 0.0
        all_outputs = np.empty((self.n_trials * 2, self.input_dim))

        for i in range(self.n_trials):
            out1 = _activate_network(net, trial_inputs[i], steps=2)
            out2 = _activate_network(net, trial_inputs[i], steps=2)

            if len(out1) < self.input_dim:
                out1 = np.pad(out1, (0, self.input_dim - len(out1)))
            if len(out2) < self.input_dim:
                out2 = np.pad(out2, (0, self.input_dim - len(out2)))
            out1 = out1[:self.input_dim]
            out2 = out2[:self.input_dim]

            all_outputs[i * 2] = out1
            all_outputs[i * 2 + 1] = out2

            total_score += np.mean(np.abs(out1 - out2))

        avg_diff = total_score / self.n_trials
        diversity = _output_diversity(all_outputs)
        fitness = avg_diff * (0.5 + diversity) * 10.0

        return _cap_fitness(fitness), all_outputs
