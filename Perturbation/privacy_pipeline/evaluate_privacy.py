import ast
import math
from collections import defaultdict

import numpy as np


def evaluate_privacy(
    scorer, df, criterion, user_to_cluster, entropy_threshold_frac=0.8
):
    """TULER entropy of every trajectory over its anonymity set, and pass/fail per set.

    A set passes if its mean (criterion="mean_entropy") or minimum ("min_entropy") entropy
    reaches entropy_threshold_frac * log(set size).
    """

    per_traj_entropy = []
    per_set_entropy = defaultdict(list)
    per_set_meta = {}

    df["trajectory"] = df["trajectory"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )

    df = df.copy()
    df["anon_set_id"] = df["user_id"].map(user_to_cluster)

    missing_users = df["anon_set_id"].isna()
    if missing_users.any():
        print(
            f"⚠️ Warning: {missing_users.sum()} trajectories have users not in anonymity sets"
        )
        df = df[~missing_users]

    for anon_set_id, group in df.groupby("anon_set_id"):
        anon_user_ids = group["user_id"].unique().tolist()

        if len(anon_user_ids) == 0:
            continue

        H_max = math.log(len(anon_user_ids))  # natural log
        H_threshold = entropy_threshold_frac * H_max

        per_set_meta[anon_set_id] = {
            "H_max": H_max,
            "H_threshold": H_threshold,
        }

        for _, row in group.iterrows():
            H = scorer.entropy([row["trajectory"]], anon_user_ids)[0]

            per_traj_entropy.append(
                {
                    "anon_set_id": anon_set_id,
                    "user_id": row["user_id"],
                    "row_id": row["row_id"],
                    "entropy": round(H, 4),
                    "passes": H >= H_threshold,
                }
            )

            per_set_entropy[anon_set_id].append(H)

    # ---- Aggregate per anonymity set ----
    per_set_stats = []

    for anon_set_id, entropies in per_set_entropy.items():
        if len(entropies) == 0:
            continue

        privacy_pass = True

        min_H = float(np.min(entropies))
        mean_H = float(np.mean(entropies))

        H_threshold = per_set_meta[anon_set_id]["H_threshold"]
        H_max = per_set_meta[anon_set_id]["H_max"]

        print(
            f"Anon Set {anon_set_id}: min_H={min_H:.4f}, mean_H={mean_H:.4f}, H_threshold={H_threshold:.4f}, H_max={H_max:.4f}"
        )
        if criterion == "min_entropy":
            H_to_check = min_H
            print(
                f"Using MIN entropy criterion: {H_to_check:.4f} < {H_threshold:.4f} => {'FAIL' if H_to_check < H_threshold else 'PASS'}"
            )
        elif criterion == "mean_entropy":
            H_to_check = mean_H
            print(
                f"Using MEAN entropy criterion: {H_to_check:.4f} < {H_threshold:.4f} => {'FAIL' if H_to_check < H_threshold else 'PASS'}"
            )
        else:
            raise ValueError(f"Unknown criterion: {criterion}")

        if (
            H_to_check < H_threshold
        ):  
            privacy_pass = False

        per_set_stats.append(
            {
                "anon_set_id": anon_set_id,
                "H_max": round(H_max, 4),
                "H_threshold": round(H_threshold, 4),
                "min_entropy": round(min_H, 4),
                "mean_entropy": round(mean_H, 4),
                "passes": privacy_pass,
            }
        )
    overall_privacy_pass = (
        all(s["passes"] for s in per_set_stats) if per_set_stats else True
    )

    return {
        "privacy_pass": overall_privacy_pass,
        "per_trajectory": per_traj_entropy,
        "per_anonymity_set": per_set_stats,
    }


def evaluate_test_privacy_all_users(
    scorer,
    df,
    user_to_cluster,
    all_user_ids,
):
    """Entropy of every (unperturbed) test trajectory over all users."""
    df = df.copy()
    df["trajectory"] = df["trajectory"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    df["anon_set_id"] = df["user_id"].map(user_to_cluster)

    per_traj_entropy = []
    for _, row in df.iterrows():
        H = scorer.entropy([row["trajectory"]], all_user_ids)[0]
        per_traj_entropy.append(
            {
                "row_id": row["row_id"],
                "traj_id": row.get("traj_id"),
                "user_id": row["user_id"],
                "orig_user_id": row.get("orig_user_id"),
                "anon_set_id": row["anon_set_id"],
                "entropy_all_users": round(H, 4),
            }
        )

    return per_traj_entropy
