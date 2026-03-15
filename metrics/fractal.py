"""
Fractal dimension of network topology via box-covering algorithm.

Based on Song, Havlin, Makse (2005) - "Self-similarity of complex networks"
adapted for small evolving agent networks.

The fractal dimension D_f tells us how the network's complexity scales 
across different resolutions. A higher D_f means meaningful structure 
at more scales simultaneously, which is what f measures in the framework.
"""

import numpy as np
import networkx as nx
from typing import Optional


def _box_cover_greedy(G: nx.Graph, box_diameter: int) -> int:
    """
    Greedy box-covering: count minimum boxes of given diameter 
    needed to cover the entire network.
    
    A 'box' is a set of nodes where all pairwise shortest paths 
    within the box are <= box_diameter.
    """
    if len(G) == 0:
        return 0

    shortest_paths = dict(nx.all_pairs_shortest_path_length(G))
    uncovered = set(G.nodes())
    num_boxes = 0

    # greedy: start from highest-degree uncovered node
    while uncovered:
        # pick the uncovered node with most uncovered neighbors within diameter
        best_center = max(
            uncovered,
            key=lambda n: sum(
                1 for other in uncovered
                if other in shortest_paths.get(n, {})
                and shortest_paths[n][other] <= box_diameter
            ),
        )

        # all uncovered nodes within box_diameter of center
        box = {
            n
            for n in uncovered
            if n in shortest_paths.get(best_center, {})
            and shortest_paths[best_center][n] <= box_diameter
        }

        uncovered -= box
        num_boxes += 1

    return num_boxes


def fractal_dimension(
    adjacency_matrix: np.ndarray,
    min_box_size: int = 1,
    max_box_size: Optional[int] = None,
) -> float:
    """
    Compute the fractal dimension of a network from its adjacency matrix.
    
    Uses box-covering algorithm: N_b(l_b) ~ l_b^(-D_f)
    where N_b is number of boxes of diameter l_b needed to cover the network.
    D_f is estimated as the negative slope of log(N_b) vs log(l_b).
    
    Args:
        adjacency_matrix: NxN numpy array (will be binarized, undirected)
        min_box_size: minimum box diameter to test
        max_box_size: maximum box diameter (defaults to network diameter)
        
    Returns:
        D_f: estimated fractal dimension. Higher = more fractal structure.
        Returns 0.0 for trivially small or disconnected networks.
    """
    # build undirected graph from adjacency matrix
    binary = (np.abs(adjacency_matrix) > 1e-10).astype(int)
    symmetric = np.maximum(binary, binary.T)
    np.fill_diagonal(symmetric, 0)
    G = nx.from_numpy_array(symmetric)

    # remove isolated nodes
    G.remove_nodes_from(list(nx.isolates(G)))

    if len(G) < 4:
        return 0.0

    # use largest connected component
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()

    if len(G) < 4:
        return 0.0

    diameter = nx.diameter(G)
    if diameter < 2:
        return 0.0

    if max_box_size is None:
        max_box_size = diameter

    max_box_size = min(max_box_size, diameter)

    # compute box counts at different scales
    box_sizes = list(range(min_box_size, max_box_size + 1))
    box_counts = []

    for lb in box_sizes:
        nb = _box_cover_greedy(G, lb)
        if nb > 0:
            box_counts.append(nb)
        else:
            box_counts.append(1)

    if len(box_sizes) < 2:
        return 0.0

    # linear regression on log-log: log(N_b) = -D_f * log(l_b) + c
    log_lb = np.log(box_sizes)
    log_nb = np.log(box_counts)

    # filter out any constant regions
    valid = np.diff(log_nb) != 0
    if not np.any(valid):
        return 0.0

    # least squares fit
    A = np.vstack([log_lb, np.ones(len(log_lb))]).T
    result = np.linalg.lstsq(A, log_nb, rcond=None)
    slope = result[0][0]

    # D_f is negative slope (N_b decreases as l_b increases)
    d_f = -slope

    return max(d_f, 0.0)


def fractal_dimension_from_graph(G: nx.Graph) -> float:
    """Convenience: compute D_f directly from a networkx Graph."""
    if len(G) == 0:
        return 0.0
    adj = nx.to_numpy_array(G)
    return fractal_dimension(adj)
