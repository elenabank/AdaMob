from .candidates import (
    all_anonymity_set_locations,
    anonymity_set_candidates,
    apply_location_replacement,
)
from .nodes import PerturbationNode


def random_replacement_trajectory_perturbation(
    scorer,
    original_traj,
    anon_user_ids,
    anon_trajectories,
    H_target,
    max_depth,
    padding_token,
    rng,
    index_to_key=None,
    key_to_index=None,
):
    """Random baseline for beam search.

    Each step replaces all occurrences of a random location of the current trajectory by a random
    location of the anonymity set, and keeps the change even if entropy drops. Stops at H_target
    or after max_depth steps. Returns (last node, root) like beam search.
    """

    all_anon_locations = all_anonymity_set_locations(
        anon_trajectories, padding_index=key_to_index.get(padding_token)
    )

    root_probs, root_entropy = scorer.probs_and_entropy(
        [original_traj], anon_user_ids
    )
    root = PerturbationNode(
        trajectory=original_traj,
        entropy=root_entropy[0],
        probs=root_probs[0],
        depth=0,
    )

    current = root
    for depth in range(max_depth):
        if current.entropy >= H_target:
            break

        traj = current.trajectory
        l = rng.choice(list(set(traj)))
        candidates = anonymity_set_candidates(l, all_anon_locations)
        if not candidates:
            # Nothing to replace it with: the step still counts toward max_depth.
            continue
        q = rng.choice(candidates)

        new_traj = apply_location_replacement(traj, l, q)
        probs, entropies = scorer.probs_and_entropy([new_traj], anon_user_ids)

        child = PerturbationNode(
            trajectory=new_traj,
            entropy=entropies[0],
            probs=probs[0],
            replaced_from=l,
            replaced_to=q,
            depth=depth + 1,
            parent=current,
        )
        current = child

    return current, root
