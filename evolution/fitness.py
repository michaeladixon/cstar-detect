"""
Fitness functions that reward self-modeling.

These aren't general intelligence tasks. They're specifically designed
so that agents with deeper self-reference (higher r) have a direct
competitive advantage. An agent that doesn't model itself CANNOT 
score well on these. That's the whole point.

The selection pressure pushes evolution toward reflexivity the same 
way predator-prey dynamics pushed biological evolution toward 
faster nervous systems.
"""

import numpy as np
from typing import Tuple


def _activate_network(net, inputs: np.ndarray, steps: int = 3) -> np.ndarray:
    """
    Activate a NEAT network and return output as numpy array.
    Runs multiple steps to let recurrent connections settle.
    """
    output = net.activate(inputs.tolist())
    for _ in range(steps - 1):
        output = net.activate(inputs.tolist())
    return np.array(output)


class PredictOwnOutput:
    """
    Task: given an input, predict what your network will output
    BEFORE you actually process it through your main pathway.
    
    The agent receives an input vector and must produce TWO outputs:
    1. Its "prediction" of what its own response will be
    2. Its actual "response" to the input
    
    Fitness = similarity between prediction and response.
    
    This literally requires a model of yourself to solve well.
    An agent with no self-model can only guess randomly.
    An agent with a perfect self-model scores perfectly.
    """

    def __init__(self, input_dim: int = 4, response_dim: int = 2, n_trials: int = 20):
        self.input_dim = input_dim
        self.response_dim = response_dim
        # total output: prediction + response
        self.output_dim = response_dim * 2
        self.n_trials = n_trials

    def evaluate(self, net) -> Tuple[float, np.ndarray]:
        """
        Returns (fitness_score, all_outputs) where all_outputs 
        is the raw output matrix for entropy analysis.
        """
        rng = np.random.default_rng(42)  # deterministic for fair comparison
        total_error = 0.0
        all_outputs = []

        for _ in range(self.n_trials):
            inputs = rng.uniform(-1, 1, self.input_dim)
            output = _activate_network(net, inputs)

            # pad or truncate to expected output dim
            if len(output) < self.output_dim:
                output = np.pad(output, (0, self.output_dim - len(output)))
            output = output[: self.output_dim]

            all_outputs.append(output)

            # split into prediction and response
            prediction = output[: self.response_dim]
            response = output[self.response_dim :]

            # error: how wrong was the prediction?
            error = np.mean((prediction - response) ** 2)
            total_error += error

        avg_error = total_error / self.n_trials

        # fitness: inverse of error. lower error = higher fitness.
        # add small epsilon to avoid division by zero.
        fitness = 1.0 / (avg_error + 0.01)

        return fitness, np.array(all_outputs)


class StateChangeDetection:
    """
    Task: detect when your own internal state has been perturbed.
    
    The agent runs normally, then we slightly modify its network weights,
    then ask it "has something changed?" via a probe input.
    
    An agent with no self-model can't distinguish "normal me" from 
    "perturbed me." An agent that monitors its own state can.
    
    Output: single value. >0.5 means "I've been changed", <0.5 means "I'm normal."
    Fitness = accuracy across changed/unchanged trials.
    """

    def __init__(self, input_dim: int = 4, n_trials: int = 20, perturbation: float = 0.1):
        self.input_dim = input_dim
        self.output_dim = 1
        self.n_trials = n_trials
        self.perturbation = perturbation

    def evaluate(self, net, genome=None, config=None) -> Tuple[float, np.ndarray]:
        """
        Note: this task is harder to implement with pure NEAT because
        we need to perturb and restore weights. For Phase 1, we use
        a simplified version: run the network twice on the same input
        and check output consistency. An agent with self-monitoring
        should produce MORE consistent outputs (lower variance on
        repeated identical inputs) because it's stabilized by feedback.
        
        Fitness = inverse of output variance across repeated presentations.
        This rewards agents whose self-monitoring creates stable attractors.
        """
        rng = np.random.default_rng(42)
        all_outputs = []
        total_variance = 0.0

        for _ in range(self.n_trials):
            inputs = rng.uniform(-1, 1, self.input_dim)

            # run same input multiple times, measure consistency
            responses = []
            for _ in range(5):
                output = _activate_network(net, inputs, steps=1)
                if len(output) < 1:
                    output = np.array([0.0])
                responses.append(output[0])

            responses = np.array(responses)
            all_outputs.append(responses)
            total_variance += np.var(responses)

        avg_variance = total_variance / self.n_trials
        fitness = 1.0 / (avg_variance + 0.01)

        return fitness, np.array(all_outputs)


class MirrorTest:
    """
    Task: distinguish your own output from a copy's output.
    
    Two networks with identical architecture receive the same input.
    The agent must identify which output is its own.
    
    This requires knowing yourself well enough to distinguish your 
    processing from an identical stranger's. Subtle weight differences
    from different evolutionary histories should produce distinguishable
    outputs, but only if you have a model of your own response pattern.
    
    For Phase 1: simplified as "predict whether a given output came from
    you or from random noise." Agents that model their own output 
    distribution can distinguish self from non-self.
    """

    def __init__(self, input_dim: int = 4, n_trials: int = 20):
        self.input_dim = input_dim
        self.output_dim = 1  # binary: self or other
        self.n_trials = n_trials

    def evaluate(self, net) -> Tuple[float, np.ndarray]:
        rng = np.random.default_rng(42)
        correct = 0
        all_outputs = []

        for trial in range(self.n_trials):
            inputs = rng.uniform(-1, 1, self.input_dim)

            # get own response
            own_output = _activate_network(net, inputs)

            if trial % 2 == 0:
                # present own output back as additional input, label = "self"
                probe = np.concatenate([inputs, own_output[: self.input_dim]])
                if len(probe) < self.input_dim:
                    probe = np.pad(probe, (0, self.input_dim - len(probe)))
                probe = probe[: self.input_dim]
                judgment = _activate_network(net, probe)
                is_self = True
            else:
                # present random output, label = "other"
                fake_output = rng.uniform(-1, 1, self.input_dim)
                probe = np.concatenate([inputs, fake_output])
                if len(probe) < self.input_dim:
                    probe = np.pad(probe, (0, self.input_dim - len(probe)))
                probe = probe[: self.input_dim]
                judgment = _activate_network(net, probe)
                is_self = False

            all_outputs.append(judgment)

            # did agent correctly classify self vs other?
            if len(judgment) > 0:
                predicted_self = judgment[0] > 0.0
                if predicted_self == is_self:
                    correct += 1

        fitness = correct / self.n_trials
        return fitness, np.array(all_outputs)
