"""
Reflexivity depth measurement for agent networks.

Reflexivity (r) measures how deeply a network models itself.
This isn't just "does it have feedback loops" -- it's "how many 
layers deep does self-reference go?"

We measure this structurally by analyzing:
1. Direct feedback loops (output -> input routing)
2. Nested feedback (feedback signals that themselves incorporate feedback)
3. State-monitoring depth (nodes that observe other monitoring nodes)

The reflexivity depth is the maximum nesting level of self-referential
pathways in the network. A thermostat has r=1 (single feedback loop).
A system that monitors its own monitoring has r=2. And so on.
"""

import numpy as np
import networkx as nx
from typing import List, Set, Tuple


def _find_feedback_nodes(
    G: nx.DiGraph, output_nodes: Set[int], input_nodes: Set[int]
) -> List[Set[int]]:
    """
    Identify feedback pathways at successive nesting depths.
    
    Depth 0: output nodes that route back to input nodes
    Depth 1: nodes that monitor depth-0 feedback signals
    Depth 2: nodes that monitor depth-1 monitors
    ...
    """
    layers = []

    # depth 0: nodes on any shortest path from output back to input
    feedback_nodes_d0 = set()
    for out_node in output_nodes:
        for in_node in input_nodes:
            if nx.has_path(G, out_node, in_node):
                try:
                    path = nx.shortest_path(G, out_node, in_node)
                    feedback_nodes_d0.update(path)
                except nx.NetworkXNoPath:
                    continue
    
    # also include nodes reachable from outputs that can reach inputs
    reachable_from_output = set()
    for out_node in output_nodes:
        if out_node in G:
            reachable_from_output.update(nx.descendants(G, out_node))
    can_reach_input = set()
    for in_node in input_nodes:
        if in_node in G:
            can_reach_input.update(nx.ancestors(G, in_node))
    feedback_nodes_d0.update(reachable_from_output & can_reach_input)

    if not feedback_nodes_d0:
        return layers

    layers.append(feedback_nodes_d0)

    # deeper layers: nodes that receive input from previous layer's
    # feedback nodes AND route back to those same feedback nodes
    current_layer = feedback_nodes_d0
    visited = set(feedback_nodes_d0)

    for _ in range(len(G)):  # bounded by network size
        next_layer = set()
        for node in G.nodes():
            if node in visited:
                continue
            # does this node receive from current feedback layer?
            predecessors = set(G.predecessors(node))
            receives_from_feedback = bool(predecessors & current_layer)
            # does this node route back to current feedback layer?
            successors = set(G.successors(node))
            sends_to_feedback = bool(successors & current_layer)
            # a monitor node both observes and influences the feedback layer
            if receives_from_feedback and sends_to_feedback:
                next_layer.add(node)

        if not next_layer:
            break

        layers.append(next_layer)
        visited.update(next_layer)
        current_layer = next_layer

    return layers


def _cycle_nesting_depth(G: nx.DiGraph) -> int:
    """
    Measure the maximum nesting depth of cycles in the network.
    
    A cycle within a cycle is deeper self-reference: the network
    has feedback about its own feedback. This is a structural proxy
    for recursive self-modeling.
    """
    try:
        from itertools import islice
        cycles = list(islice(nx.simple_cycles(G), 100))
    except Exception:
        return 0

    if not cycles:
        return 0

    cycle_sets = [set(c) for c in cycles]

    # find nesting: cycle A is nested in cycle B if A is a proper subset of B
    max_depth = 1
    for i, ca in enumerate(cycle_sets):
        depth = 1
        for j, cb in enumerate(cycle_sets):
            if i != j and ca < cb:  # proper subset
                depth += 1
        max_depth = max(max_depth, depth)

    # cap at 10 to keep r_score in a sane range
    return min(max_depth, 10)


def reflexivity_depth(
    adjacency_matrix: np.ndarray,
    output_indices: List[int] = None,
    input_indices: List[int] = None,
) -> dict:
    """
    Compute reflexivity depth of a network.
    
    Args:
        adjacency_matrix: NxN numpy array (directed, weighted)
        output_indices: which nodes are "output" (default: last 10%)
        input_indices: which nodes are "input" (default: first 10%)
        
    Returns:
        dict with:
            'depth': int, maximum reflexivity nesting level
            'feedback_fraction': float, fraction of nodes involved in feedback
            'cycle_nesting': int, maximum depth of nested cycles
            'r_score': float, composite reflexivity score (the actual r value)
    """
    n = adjacency_matrix.shape[0]

    if n < 3:
        return {"depth": 0, "feedback_fraction": 0.0, "cycle_nesting": 0, "r_score": 0.0}

    # build directed graph
    G = nx.DiGraph()
    for i in range(n):
        for j in range(n):
            if abs(adjacency_matrix[i, j]) > 1e-10 and i != j:
                G.add_edge(i, j, weight=adjacency_matrix[i, j])

    if len(G.edges()) == 0:
        return {"depth": 0, "feedback_fraction": 0.0, "cycle_nesting": 0, "r_score": 0.0}

    # default: first/last 10% of nodes as input/output
    boundary_size = max(1, n // 10)
    if input_indices is None:
        input_indices = list(range(boundary_size))
    if output_indices is None:
        output_indices = list(range(n - boundary_size, n))

    input_set = set(input_indices) & set(G.nodes())
    output_set = set(output_indices) & set(G.nodes())

    # measure feedback layers
    layers = _find_feedback_nodes(G, output_set, input_set)
    depth = len(layers)

    # measure cycle nesting
    cycle_depth = _cycle_nesting_depth(G)

    # feedback fraction
    all_feedback_nodes = set()
    for layer in layers:
        all_feedback_nodes.update(layer)
    feedback_fraction = len(all_feedback_nodes) / max(len(G.nodes()), 1)

    # composite r score:
    # depth contributes logarithmically (diminishing returns on raw depth)
    # cycle nesting contributes linearly (nested cycles are genuinely harder)
    # feedback fraction scales the whole thing (more of the network involved = stronger)
    r_score = (np.log1p(depth) + cycle_depth) * (0.5 + feedback_fraction)

    return {
        "depth": depth,
        "feedback_fraction": feedback_fraction,
        "cycle_nesting": cycle_depth,
        "r_score": r_score,
    }
