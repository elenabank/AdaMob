import numpy as np

from Utility_Tests.utility.metrics import haversine
from Utils.geo_lookup import decode_geohash

# {id(index_to_key): (vocab_size, 2) array of (lat, lon)}, decoded once per vocabulary.
_vocab_latlon_cache = {}


def _vocab_latlon(index_to_key):
    key = id(index_to_key)
    cached = _vocab_latlon_cache.get(key)
    if cached is not None:
        return cached
    latlon = np.array([decode_geohash(g) for g in index_to_key], dtype=float)
    _vocab_latlon_cache[key] = latlon
    return latlon


def _context_indices_for_occurrences(traj, l):
    """Locations before and after every occurrence of l in traj."""
    n = len(traj)
    context = []
    for i, loc in enumerate(traj):
        if loc != l:
            continue
        if i > 0:
            context.append(traj[i - 1])
        if i < n - 1:
            context.append(traj[i + 1])
    return context


def smoothness_scores(candidates, context_indices, index_to_key):
    """Smoothness of each candidate: minus the summed distance (km) to the context locations.

    Higher (less negative) means the candidate fits better between its neighbors in the trajectory.
    """
    latlon = _vocab_latlon(index_to_key)
    cand_latlon = latlon[np.asarray(candidates)]
    scores = np.zeros(len(candidates))
    for ctx_idx in context_indices:
        ctx_point = latlon[ctx_idx]
        scores -= haversine((cand_latlon[:, 0], cand_latlon[:, 1]), ctx_point)
    return scores


def rank_candidates_by_smoothness(
    traj,
    l,
    candidates,
    index_to_key,
):
    """(candidate, smoothness) pairs for replacing l in traj, best first."""
    if not candidates:
        return []

    context_indices = _context_indices_for_occurrences(traj, l)
    scores = smoothness_scores(candidates, context_indices, index_to_key)

    # Stable sort: ties keep the candidates' original order.
    order = np.argsort(-scores, kind="stable")
    candidates_arr = np.asarray(candidates)
    return [(int(candidates_arr[i]), float(scores[i])) for i in order]
