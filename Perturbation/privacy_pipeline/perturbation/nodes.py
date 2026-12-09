from dataclasses import dataclass
from typing import Optional


@dataclass
class PerturbationNode:
    trajectory: list
    entropy: float
    probs: dict | None = None  # {user_id: prob} over the anonymity set
    smoothness: float = 0.0  # smoothness of the last replacement
    total_smoothness: float = 0.0  # summed over all replacements since the root
    replaced_from: int | None = None
    replaced_to: int | None = None
    depth: int = 0
    parent: Optional["PerturbationNode"] = None


def build_perturbation_stages(best_node, index_to_key):
    """
    Walks the winning beam-search path from root to best_node and returns one
    (geohash, indices, entropy) tuple per replacement stage:
    - geohash: the location the trajectory was changed *to* at that stage
    - indices: positions in the trajectory where that geohash was placed
    - entropy: the resulting entropy over the anonymity set after that stage
    """
    chain = []
    node = best_node
    while node.parent is not None:
        chain.append(node)
        node = node.parent
    chain.reverse()  # chronological order: first replacement -> last

    stages = []
    for node in chain:
        parent_traj = node.parent.trajectory
        indices = [i for i, tok in enumerate(parent_traj) if tok == node.replaced_from]
        geohash = index_to_key[node.replaced_to]
        stages.append((geohash, indices, round(node.entropy, 4)))
    return stages
