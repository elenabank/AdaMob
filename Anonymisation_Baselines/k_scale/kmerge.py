# Anonymisation_Baselines/k_scale/kmerge.py
"""
k-scale's core anonymization primitive: partitions a time-ordered stream of
check-ins from a k-user anonymity group into consecutive segments, each
containing at least one check-in from every one of the k users. Each segment
becomes a shared spatiotemporal bounding box - every check-in it covers is
generalized to that box, since within it the k users are indistinguishable.

Reimplements the spirit of `kmerge2` from the k-scale paper's public notebook
(nds-group/k-scale, Source/k-scale.ipynb): segment cost = time-span x
spatial-span, and the notebook picks, via dynamic programming, the partition
minimizing total cost over all valid segmentations. This version instead
partitions greedily - closing a segment the instant it becomes complete -
which gives up some generalization-cost optimality in exchange for O(n) time
instead of the DP's O(n^2). That trade matters here: this project's datasets
are not small (Shanghai alone has ~10M check-ins, and a k-scale group pools
one user's check-ins with k-1 similar users' check-ins), so an O(n^2) merge
per anonymity group is not practical - the same scalability trade-off
"k-scale" is fundamentally about.
"""

import numpy as np


def kmerge(lat, lon, ts, user_idx, k):
    """
    lat, lon, ts, user_idx: equal-length 1-D arrays, one entry per check-in
    pooled from a k-scale anonymity group. user_idx holds k distinct integer
    labels (one per group member, not necessarily 0..k-1 contiguous is fine
    as long as exactly k distinct values occur).

    Returns (order, segments):
      - order: the permutation that sorts the inputs by timestamp (apply it
        to any parallel array, e.g. row indices, to align with `segments`).
      - segments: list of (start, end, lat_min, lat_max, lon_min, lon_max,
        ts_min, ts_max) tuples; (start, end) are inclusive indices into the
        *sorted* arrays.
    """
    order = np.argsort(ts, kind="stable")
    lat, lon, ts, user_idx = lat[order], lon[order], ts[order], user_idx[order]
    n = len(ts)

    segments = []
    seg_start = 0
    seen = set()
    for i in range(n):
        seen.add(int(user_idx[i]))
        if len(seen) == k:
            segments.append((seg_start, i))
            seg_start = i + 1
            seen = set()

    if seg_start < n:
        # Leftover check-ins after the last complete segment (some group
        # member has no more check-ins left) - folded into the last complete
        # segment rather than left ungeneralized, since every check-in needs
        # an output box. If no segment ever completed (the group's members'
        # check-ins never jointly cover all k of them), the whole stream
        # becomes one (incomplete) segment.
        if segments:
            last_start, _ = segments[-1]
            segments[-1] = (last_start, n - 1)
        else:
            segments.append((0, n - 1))

    bounds = [
        (
            s,
            e,
            float(lat[s : e + 1].min()),
            float(lat[s : e + 1].max()),
            float(lon[s : e + 1].min()),
            float(lon[s : e + 1].max()),
            float(ts[s : e + 1].min()),
            float(ts[s : e + 1].max()),
        )
        for s, e in segments
    ]
    return order, bounds
