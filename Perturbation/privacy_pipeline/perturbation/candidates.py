def all_anonymity_set_locations(anon_trajectories, padding_index=None):
    """All locations visited in the given trajectories, without padding."""
    locations = set()
    for traj in anon_trajectories:
        locations.update(traj)
    if padding_index is not None:
        locations.discard(padding_index)
    return locations


def anonymity_set_candidates(
    l,
    all_anon_locations,
):
    candidates = set(all_anon_locations)
    candidates.discard(l)
    return list(candidates)


def neighbor_candidates(geohash_neighbors, key_to_index=None):
    index_neighbors = [key_to_index[g] for g in geohash_neighbors if g in key_to_index]
    return index_neighbors


def neighbor_anonymity_set_candidates(
    anonymity_set_candidates,
    neighbor_candidates,
):
    candidates = set(anonymity_set_candidates) & set(neighbor_candidates)
    return list(candidates)


def apply_location_replacement(traj, l, q):
    return [q if p == l else p for p in traj]
