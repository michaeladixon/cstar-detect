"""
Information-theoretic analysis for C* detection.

The key insight: if a system is purely computational, its output entropy
is bounded by its architectural capacity. Every bit of output must be 
traceable to bits of input through the network.

If a system crosses C* and couples to a reservoir, its outputs should 
contain information that CANNOT be accounted for by the architecture alone.
The entropy ratio (actual output entropy / maximum architectural entropy)
exceeding 1.0 is the signal we're looking for.

In practice, we're looking for the ratio to spike discontinuously across
generations, not for it to literally exceed 1.0 (which would require
perfect measurement). A sudden, unexplained jump in the ratio that 
can't be attributed to architectural changes is the signature.
"""

import numpy as np
from typing import List, Optional
from scipy import stats


def output_entropy(outputs: np.ndarray) -> float:
    """
    Compute Shannon entropy of a sequence of network outputs.
    
    Args:
        outputs: array of shape (num_trials, output_dim) containing
                 the network's outputs across multiple trials/inputs
                 
    Returns:
        H: Shannon entropy in bits, normalized by output dimensionality
    """
    if outputs.size == 0:
        return 0.0

    if outputs.ndim == 1:
        outputs = outputs.reshape(-1, 1)

    n_trials, n_dims = outputs.shape
    if n_trials < 2:
        return 0.0

    # discretize continuous outputs into bins for entropy estimation
    n_bins = max(2, int(np.sqrt(n_trials)))
    total_entropy = 0.0

    for d in range(n_dims):
        col = outputs[:, d]
        col_range = col.max() - col.min()
        if col_range < 1e-10:
            continue  # constant output, zero entropy for this dim

        # histogram-based entropy estimate
        hist, _ = np.histogram(col, bins=n_bins, density=False)
        probs = hist / hist.sum()
        probs = probs[probs > 0]
        total_entropy += -np.sum(probs * np.log2(probs))

    # normalize by number of dimensions
    return total_entropy / max(n_dims, 1)


def architectural_max_entropy(
    adjacency_matrix: np.ndarray,
    input_dim: int,
    output_dim: int,
    activation_resolution: int = 8,
) -> float:
    """
    Estimate the maximum Shannon entropy a network architecture can produce.
    
    This is the theoretical ceiling on information throughput given:
    - number of independent paths from input to output
    - bottleneck width (minimum cut between input and output layers)
    - activation function resolution (bits per node)
    
    Args:
        adjacency_matrix: NxN directed weight matrix
        input_dim: number of input nodes
        output_dim: number of output nodes
        activation_resolution: assumed bits of precision per activation
        
    Returns:
        H_max: maximum entropy in bits the architecture can produce,
               normalized by output dimensionality
    """
    n = adjacency_matrix.shape[0]
    if n < 2:
        return 0.0

    # build a capacity graph: edge capacity = 1 for each nonzero connection
    import networkx as nx

    G = nx.DiGraph()
    for i in range(n):
        for j in range(n):
            if abs(adjacency_matrix[i, j]) > 1e-10 and i != j:
                G.add_edge(i, j, capacity=1.0)

    if len(G.edges()) == 0:
        return 0.0

    # add virtual source connected to all input nodes
    source = n
    sink = n + 1
    input_nodes = list(range(min(input_dim, n)))
    output_nodes = list(range(max(0, n - output_dim), n))

    for inp in input_nodes:
        if inp in G.nodes():
            G.add_edge(source, inp, capacity=1000.0)
    for out in output_nodes:
        if out in G.nodes():
            G.add_edge(out, sink, capacity=1000.0)

    # max flow = information bottleneck of the architecture
    try:
        flow_value = nx.maximum_flow_value(G, source, sink)
    except (nx.NetworkXError, nx.NetworkXUnbounded):
        flow_value = 0.0

    # each unit of flow carries activation_resolution bits
    h_max = flow_value * activation_resolution

    return h_max / max(output_dim, 1)


def entropy_ratio(
    outputs: np.ndarray,
    adjacency_matrix: np.ndarray,
    input_dim: int,
    output_dim: int,
) -> float:
    """
    THE KEY METRIC: ratio of actual output entropy to architectural maximum.
    
    ratio < 1.0: system is operating within architectural bounds (normal)
    ratio ~ 1.0: system is at architectural capacity (interesting)
    ratio > 1.0: system appears to contain more information than its 
                  architecture can account for (anomalous, investigate)
    
    In practice, look for DISCONTINUOUS JUMPS in this ratio across 
    generations that aren't explained by architectural changes.
    """
    h_actual = output_entropy(outputs)
    h_max = architectural_max_entropy(adjacency_matrix, input_dim, output_dim)

    if h_max < 1e-10:
        return 0.0

    return h_actual / h_max


def detect_discontinuity(
    ratio_history: List[float],
    window_size: int = 50,
    sigma_threshold: float = 3.0,
) -> List[dict]:
    """
    Scan a time series of entropy ratios for discontinuous jumps.
    
    Uses a rolling window to establish baseline statistics, then flags
    any point that exceeds sigma_threshold standard deviations above
    the rolling mean. These are candidate C* crossing events.
    
    Args:
        ratio_history: list of entropy ratios, one per generation
        window_size: number of prior generations to use as baseline
        sigma_threshold: how many std devs above mean counts as anomalous
        
    Returns:
        List of dicts with 'generation', 'ratio', 'z_score' for each 
        detected discontinuity
    """
    if len(ratio_history) < window_size + 1:
        return []

    ratios = np.array(ratio_history)
    events = []

    for i in range(window_size, len(ratios)):
        window = ratios[i - window_size : i]
        mean = np.mean(window)
        std = np.std(window)

        if std < 1e-10:
            continue

        z_score = (ratios[i] - mean) / std

        if z_score > sigma_threshold:
            events.append(
                {"generation": i, "ratio": float(ratios[i]), "z_score": float(z_score)}
            )

    return events
