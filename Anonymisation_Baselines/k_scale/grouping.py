# Anonymisation_Baselines/k_scale/grouping.py
"""
Mobility-profile similarity used to pick each user's k-scale anonymity group.

The k-scale paper/notebook (nds-group/k-scale, Source/k-scale.ipynb) does not
settle on a single distance metric for this step in its published code - it
explores roughly ten ad-hoc candidates (spatial overlap, Hellinger distance
over visited sites, raw coordinate differences, ...) without indicating which
one produced the paper's reported results, and the paper's own reproduction
notebook (Evaluation/eval_k-scale.ipynb) confirms the actual invocation used
isn't in the public code. This reimplementation groups users by their
activity-space signature - center of mass + radius of gyration, the standard
mobility features from Gonzalez et al. (2008) - which corresponds to the
notebook's best-defined candidate (distance_metric10, an "activity space
overlap" metric built from exactly those two quantities).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from Utility_Tests.utility.metrics import haversine


def compute_mobility_profiles(df):
    """
    df: columns user_id, lat, lon (one row per check-in).
    Returns a DataFrame indexed by user_id with columns com_lat, com_lon
    (center of mass) and rg_km (radius of gyration, in km).
    """
    profiles = []
    for user_id, group in df.groupby("user_id"):
        com_lat = group["lat"].mean()
        com_lon = group["lon"].mean()
        dists = haversine(
            (group["lat"].to_numpy(), group["lon"].to_numpy()), (com_lat, com_lon)
        )
        rg_km = float(np.sqrt(np.mean(dists**2)))
        profiles.append(
            {"user_id": user_id, "com_lat": com_lat, "com_lon": com_lon, "rg_km": rg_km}
        )
    return pd.DataFrame(profiles).set_index("user_id")


def _profile_distance_matrix(profiles):
    """
    Pairwise distance between users' mobility profiles: great-circle distance
    between their activity centers, plus the difference in how far they
    typically range from that center. Both terms are in km, so they combine
    on a common, physically meaningful scale.
    """
    lat = profiles["com_lat"].to_numpy()
    lon = profiles["com_lon"].to_numpy()
    rg = profiles["rg_km"].to_numpy()

    com_dist = haversine((lat[:, None], lon[:, None]), (lat[None, :], lon[None, :]))
    rg_dist = np.abs(rg[:, None] - rg[None, :])
    return com_dist + rg_dist


def build_anonymity_groups(df, k):
    """
    For every user, finds their k-1 nearest neighbours by mobility-profile
    distance. Returns {user_id: [user_id] + [k-1 nearest neighbour ids]}
    (own id always first).

    Groups are personal, not a global partition - this mirrors the k-scale
    notebook's compareDistancesNN, which merges each user against their own
    k nearest neighbours rather than partitioning the whole population into
    disjoint sets of k, so two users' groups can overlap.
    """
    if k < 2:
        raise ValueError(
            f"k-scale needs k >= 2 (got k={k}) - a group of 1 gives no anonymity."
        )

    profiles = compute_mobility_profiles(df)
    user_ids = profiles.index.to_numpy()

    if len(user_ids) < k:
        raise ValueError(
            f"k-scale needs at least k={k} users to form one anonymity group, "
            f"but the dataset only has {len(user_ids)}."
        )

    dist = _profile_distance_matrix(profiles)
    nn = NearestNeighbors(n_neighbors=k - 1, metric="precomputed")
    nn.fit(dist)
    # Querying the fitted set with no X excludes each point from its own
    # neighbour list automatically.
    _, neighbor_idx = nn.kneighbors()

    return {
        uid: [uid] + user_ids[neighbor_idx[i]].tolist()
        for i, uid in enumerate(user_ids)
    }
