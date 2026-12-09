import numpy as np

from .candidates import (
    all_anonymity_set_locations,
    anonymity_set_candidates,
    apply_location_replacement,
    neighbor_anonymity_set_candidates,
    neighbor_candidates,
)
from .nodes import PerturbationNode
from .smoothness import rank_candidates_by_smoothness


def _minmax_normalize(x, eps=1e-8):
    """Min-max normalize to [0, 1]; all 0.5 if all values are (nearly) equal."""
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    if hi - lo < eps:
        return np.full_like(x, 0.5)
    return (x - lo) / (hi - lo)


def beam_search_trajectory_perturbation(
    scorer,
    original_traj,
    anon_user_ids,
    anon_trajectories,
    neighbors,
    H_target,
    beam_width,
    max_depth,
    max_candidates_per_loc,
    alpha,
    padding_token,
    index_to_key=None,
    key_to_index=None,
):
    """Beam search over location replacements that raise TULER's entropy over the anonymity set.

    Each step replaces all occurrences of one original location l by a candidate q: a geohash
    neighbor of l that someone else in the anonymity set visited (otherwise any location of the
    anonymity set), ranked by smoothness. The beam keeps the beam_width trajectories with the best
    score = alpha * entropy + (1 - alpha) * cumulative smoothness (both min-max normalized per step).
    Stops as soon as one trajectory reaches H_target, otherwise after max_depth steps, and returns
    (highest-entropy node, root).
    """

    root_probs, root_entropy = scorer.probs_and_entropy(
        [original_traj], anon_user_ids
    )
    root = PerturbationNode(
        trajectory=original_traj,
        entropy=root_entropy[0],
        probs=root_probs[0],
        depth=0,
    )

    beam = [root]
    best_node = root

    # Candidate replacements per original location (the same in every step).
    all_anon_locations = all_anonymity_set_locations(
        anon_trajectories, padding_index=key_to_index.get(padding_token)
    )

    candidate_sets_by_loc = {}
    for l in set(original_traj):
        q_candidates_anon = anonymity_set_candidates(l, all_anon_locations)

        geohash = index_to_key[l]
        neighbor_geohashes = neighbors.get(geohash, [])
        q_candidates_neighbors = neighbor_candidates(neighbor_geohashes, key_to_index)

        q_candidates = neighbor_anonymity_set_candidates(
            q_candidates_anon,
            q_candidates_neighbors,
        )

        # No location is both a neighbor and in the anonymity set: fall back to the anonymity set.
        if len(q_candidates) == 0:
            q_candidates = q_candidates_anon

        candidate_sets_by_loc[l] = q_candidates

    for depth in range(max_depth):
        new_beam = []

        # All candidates of this step; they have the same length, so they are scored in one batch.
        depth_candidates = []
        for node in beam:
            traj = node.trajectory
            for l in set(original_traj):
                if l not in traj:  # already replaced on this branch
                    continue
                ranked_candidates = rank_candidates_by_smoothness(
                    traj,
                    l,
                    candidate_sets_by_loc[l],
                    index_to_key,
                )[:max_candidates_per_loc]

                for q, smoothness in ranked_candidates:
                    depth_candidates.append(
                        {
                            "node": node,
                            "l": l,
                            "q": q,
                            "smoothness": smoothness,
                            "new_traj": apply_location_replacement(traj, l, q),
                        }
                    )

        if len(depth_candidates) == 0:
            break

        new_trajs = [c["new_traj"] for c in depth_candidates]
        probs_list, entropies = scorer.probs_and_entropy(new_trajs, anon_user_ids)

        found_qualifying = False  # any candidate this depth reaching H_target
        for idx, (c, entropy) in enumerate(zip(depth_candidates, entropies)):
            node = c["node"]
            smoothness = c["smoothness"]

            child = PerturbationNode(
                trajectory=c["new_traj"],
                entropy=entropy,
                probs=probs_list[idx],
                smoothness=smoothness,
                total_smoothness=(
                    smoothness
                    if node.total_smoothness is None
                    else node.total_smoothness + smoothness
                ),
                replaced_from=c["l"],
                replaced_to=c["q"],
                depth=node.depth + 1,
                parent=node,
            )

            new_beam.append(child)

            # best_node and the stopping rule use the raw (not normalized) entropy.
            if entropy > best_node.entropy:
                best_node = child

            if entropy >= H_target:
                found_qualifying = True

        if found_qualifying:
            # best_node is the highest-entropy candidate of this step and reaches H_target.
            return best_node, root

        # Normalize per step so that alpha weighs privacy against smoothness.
        entropies = np.array([n.entropy for n in new_beam])
        total_smoothness = np.array([n.total_smoothness for n in new_beam])

        H_norm = _minmax_normalize(entropies)
        Sm_norm = _minmax_normalize(total_smoothness)

        scores = alpha * H_norm + (1 - alpha) * Sm_norm

        beam = [
            n
            for _, n in sorted(zip(scores, new_beam), key=lambda t: t[0], reverse=True)
        ][:beam_width]

    return best_node, root
