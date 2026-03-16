"""
HyperNEAT implementation for C* Detection Experiment.

Instead of evolving networks directly (NEAT), we evolve a small 
Compositional Pattern Producing Network (CPPN) that generates 
the weights of a much larger substrate network.

The substrate has a FIXED topology (we define the layers and sizes).
The CPPN decides the connection weights. This means:
- Agent networks are always large (50-200+ nodes)
- Structure is geometrically regular (encourages fractal-like patterns)
- Evolution explores weight PATTERNS, not topology
- Networks can't shrink to game the fitness function

Substrate layout (2D coordinate space):
  Input layer:   4 nodes at y=-1.0
  Hidden layer 1: N nodes at y=-0.33
  Hidden layer 2: N nodes at y=0.33  
  Output layer:  4 nodes at y=1.0
  
  Recurrent connections within each hidden layer enable self-reference.

CPPN inputs: (x1, y1, x2, y2, distance, bias)
CPPN outputs: (weight, expression_flag)
  - weight: connection strength
  - expression_flag: whether this connection exists (> 0 = expressed)
"""

import numpy as np
import neat
from typing import List, Tuple, Optional


class SubstrateConfig:
    """
    Define the geometry of the agent network.
    """
    def __init__(self, hidden_size: int = 24):
        self.input_dim = 4
        self.output_dim = 4
        self.hidden_size = hidden_size

        # lay out nodes in 2D coordinate space
        self.input_coords = self._layer_coords(self.input_dim, y=-1.0)
        self.hidden1_coords = self._layer_coords(hidden_size, y=-0.33)
        self.hidden2_coords = self._layer_coords(hidden_size, y=0.33)
        self.output_coords = self._layer_coords(self.output_dim, y=1.0)

        self.all_coords = (
            self.input_coords +
            self.hidden1_coords +
            self.hidden2_coords +
            self.output_coords
        )

        self.n_total = len(self.all_coords)

        # index ranges
        self.input_range = (0, self.input_dim)
        self.h1_range = (self.input_dim, self.input_dim + hidden_size)
        self.h2_range = (self.input_dim + hidden_size, self.input_dim + 2 * hidden_size)
        self.output_range = (self.input_dim + 2 * hidden_size, self.n_total)

        # define which layer pairs can connect
        # feed-forward: input->h1, h1->h2, h2->output
        # recurrent: h1->h1, h2->h2 (self-reference!)
        self.connection_pairs = self._build_connection_pairs()

    def _layer_coords(self, n: int, y: float) -> List[Tuple[float, float]]:
        """Evenly space n nodes along x-axis at given y."""
        if n == 1:
            return [(0.0, y)]
        return [(2.0 * i / (n - 1) - 1.0, y) for i in range(n)]

    def _build_connection_pairs(self) -> List[Tuple[int, int]]:
        """Build all possible (source, dest) pairs between allowed layers."""
        pairs = []

        # feed-forward connections
        for layer_from, layer_to in [
            (self.input_range, self.h1_range),
            (self.h1_range, self.h2_range),
            (self.h2_range, self.output_range),
        ]:
            for i in range(layer_from[0], layer_from[1]):
                for j in range(layer_to[0], layer_to[1]):
                    pairs.append((i, j))

        # recurrent connections within hidden layers (enables self-reference)
        for layer_range in [self.h1_range, self.h2_range]:
            for i in range(layer_range[0], layer_range[1]):
                for j in range(layer_range[0], layer_range[1]):
                    pairs.append((i, j))

        # skip connections: input->h2, h1->output (adds depth flexibility)
        for i in range(self.input_range[0], self.input_range[1]):
            for j in range(self.h2_range[0], self.h2_range[1]):
                pairs.append((i, j))
        for i in range(self.h1_range[0], self.h1_range[1]):
            for j in range(self.output_range[0], self.output_range[1]):
                pairs.append((i, j))

        return pairs


class SubstrateNetwork:
    """
    A fixed-topology recurrent network whose weights are set by a CPPN.
    Drop-in replacement for NEAT's RecurrentNetwork for our fitness functions.
    """
    def __init__(self, weights: np.ndarray, biases: np.ndarray,
                 substrate: SubstrateConfig):
        self.weights = weights  # (n_total, n_total)
        self.biases = biases    # (n_total,)
        self.substrate = substrate
        self.n = substrate.n_total
        self.states = np.zeros(self.n)

    def activate(self, inputs: list) -> list:
        """
        Single activation step. Compatible with NEAT RecurrentNetwork API.
        """
        # set input nodes
        inp = np.array(inputs[:self.substrate.input_dim])
        i_start, i_end = self.substrate.input_range
        self.states[i_start:i_end] = inp[:i_end - i_start]

        # compute new states: s' = tanh(W^T @ s + b)
        new_states = np.tanh(self.weights.T @ self.states + self.biases)

        # clamp inputs (they don't get overwritten by computation)
        new_states[i_start:i_end] = inp[:i_end - i_start]

        self.states = new_states

        # return output nodes
        o_start, o_end = self.substrate.output_range
        return self.states[o_start:o_end].tolist()

    def reset(self):
        self.states = np.zeros(self.n)


def query_cppn_batched(cppn_net, substrate: SubstrateConfig):
    """
    Query the CPPN for ALL connections at once.
    Much faster than querying one at a time (2112 individual calls -> 1 batch).
    Returns (weights, biases) numpy arrays.
    """
    n = substrate.n_total
    weights = np.zeros((n, n), dtype=np.float32)
    biases = np.zeros(n, dtype=np.float32)

    # batch all connection queries
    for src_idx, dst_idx in substrate.connection_pairs:
        x1, y1 = substrate.all_coords[src_idx]
        x2, y2 = substrate.all_coords[dst_idx]
        dx = x2 - x1
        dy = y2 - y1
        dist = np.sqrt(dx*dx + dy*dy)

        output = cppn_net.activate([x1, y1, x2, y2, dist, 1.0])

        if len(output) >= 2:
            weight = output[0]
            expressed = output[1] > 0.0
        else:
            weight = output[0]
            expressed = True

        if expressed and abs(weight) > 0.2:
            weights[src_idx, dst_idx] = weight * 3.0

    # biases
    for idx in range(n):
        x, y = substrate.all_coords[idx]
        output = cppn_net.activate([0.0, 0.0, x, y, np.sqrt(x*x + y*y), 1.0])
        biases[idx] = output[0] * 3.0

    return weights, biases


# genome ID -> (weights, biases) cache
# cleared each generation to avoid memory leak
_substrate_cache = {}


def clear_substrate_cache():
    """Call at start of each generation."""
    global _substrate_cache
    _substrate_cache.clear()


def build_substrate_network(genome, config, substrate: SubstrateConfig,
                            weight_threshold: float = 0.2,
                            weight_scale: float = 3.0) -> SubstrateNetwork:
    """
    Use a CPPN genome to generate a SubstrateNetwork.
    
    CACHED: if the same genome ID has been built before this generation,
    reuse the weights/biases and just create a fresh SubstrateNetwork
    with reset states. This is critical for performance since counterfactual
    and perturbation tasks create ~60 fresh networks per genome per generation.
    """
    genome_key = id(genome)

    if genome_key in _substrate_cache:
        weights, biases = _substrate_cache[genome_key]
    else:
        cppn_net = neat.nn.FeedForwardNetwork.create(genome, config)
        weights, biases = query_cppn_batched(cppn_net, substrate)
        _substrate_cache[genome_key] = (weights, biases)

    return SubstrateNetwork(weights.copy(), biases.copy(), substrate)


def create_substrate_network_factory(substrate: SubstrateConfig,
                                      weight_threshold: float = 0.2,
                                      weight_scale: float = 3.0):
    """
    Returns a factory function compatible with our fitness tasks' net_factory parameter.
    Usage: net = factory(genome, config)
    """
    def factory(genome, config):
        return build_substrate_network(genome, config, substrate,
                                        weight_threshold, weight_scale)
    return factory


# ── NEAT config for CPPN evolution ─────────────────────────────────

def get_cppn_config_path():
    """
    The CPPN config is different from the agent network config.
    CPPN:
    - 6 inputs (x1, y1, x2, y2, distance, bias)
    - 2 outputs (weight, expression_flag)
    - Feed-forward (CPPNs don't need recurrence)
    - More activation functions (gaussian, sin, abs for pattern generation)
    """
    import os
    return os.path.join(os.path.dirname(__file__), "cppn_config.ini")
