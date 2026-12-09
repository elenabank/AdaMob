import math
from collections import defaultdict

import pandas as pd


def mark_trajectories_by_entropy(
    trajectories,
    row_ids,
    traj_ids,
    orig_user_ids,
    user_ids,
    user_to_cluster,
    scorer,
    anonymity_set_passed,
    k_percent=10,
    H_target_frac=0.8,
):
    """Mark the k% lowest-entropy trajectories per anonymity set for perturbation.

    Only trajectories below their entropy target, from sets that have not passed yet, are candidates.
    """

    rows = []

    cluster_to_users = defaultdict(list)
    for uid, cid in user_to_cluster.items():
        cluster_to_users[cid].append(uid)

    for traj, u, row_id, traj_id, orig_user_id in zip(
        trajectories, user_ids, row_ids, traj_ids, orig_user_ids
    ):
        anon_set_id = user_to_cluster[u]

        if anon_set_id in anonymity_set_passed:
            continue

        anon_user_ids = cluster_to_users[anon_set_id]
        entropy = scorer.entropy([traj], anon_user_ids)[0]
        H_max = math.log(len(anon_user_ids))
        H_target = H_target_frac * H_max

        if entropy >= H_target:
            continue

        rows.append(
            {
                "row_id": row_id,
                "traj_id": traj_id,
                "user_id": u,
                "orig_user_id": orig_user_id,
                "anonymity_set_id": anon_set_id,
                "trajectory": traj,
                "entropy": entropy,
            }
        )
    # Explicit columns, so that an empty selection still has them.
    df = pd.DataFrame(
        rows,
        columns=[
            "row_id",
            "traj_id",
            "user_id",
            "orig_user_id",
            "anonymity_set_id",
            "trajectory",
            "entropy",
        ],
    )

    # k% lowest-entropy (most identifying) trajectories per anonymity set
    df["to_perturb"] = 0
    for _, group in df.groupby("anonymity_set_id"):
        k = max(1, int(len(group) * k_percent / 100))
        lowest_entropy_idx = group.sort_values(by="entropy", ascending=True).index[:k]
        df.loc[lowest_entropy_idx, "to_perturb"] = 1

    return df


def mark_trajectories_randomly(
    trajectories,
    row_ids,
    traj_ids,
    orig_user_ids,
    user_ids,
    user_to_cluster,
    anonymity_set_passed,
    k_percent=10,
):
    """
    Randomly selects trajectories for perturbation, ignoring entropy or identifiability scores.

    Trajectories belonging to an anonymity set already in anonymity_set_passed are
    excluded entirely - once a set has passed the privacy goal on aggregate, none of
    its trajectories are considered for further perturbation.
    """

    rows = []

    cluster_to_users = defaultdict(list)
    for uid, cid in user_to_cluster.items():
        cluster_to_users[cid].append(uid)

    for traj, u, row_id, traj_id, orig_user_id in zip(
        trajectories, user_ids, row_ids, traj_ids, orig_user_ids
    ):
        anon_set_id = user_to_cluster[u]

        if anon_set_id in anonymity_set_passed:
            continue

        rows.append(
            {
                "row_id": row_id,
                "traj_id": traj_id,
                "user_id": u,
                "orig_user_id": orig_user_id,
                "anonymity_set_id": anon_set_id,
                "trajectory": traj,
            }
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "row_id",
            "traj_id",
            "user_id",
            "orig_user_id",
            "anonymity_set_id",
            "trajectory",
        ],
    )

    # k% random trajectories per anonymity set
    df["to_perturb"] = 0
    for _, group in df.groupby("anonymity_set_id"):
        k = max(1, int(len(group) * k_percent / 100))
        random_indices = group.sample(n=k, random_state=42).index
        df.loc[random_indices, "to_perturb"] = 1

    return df
