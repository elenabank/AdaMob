# Anonymisation_Baselines/k_scale/k_scale.py
"""
k-scale baseline: spatiotemporal generalization via k-anonymity grouping.

Reimplementation of the method from "k-scale: k-Anonymizing Millions of
Trajectories" (Mishra & Fiore, IEEE INFOCOM 2026, github.com/nds-group/k-scale).
The published code is a single exploratory notebook hardcoded to the authors'
private CDR/GPS datasets, with globals depending on cell-execution order and
at least one piece - the anonymity-grouping metric - left unspecified even in
the authors' own reproduction notebook. Rather than a literal port, this
module reimplements the two well-defined pieces cleanly:
  - grouping.py: each user is matched with their k-1 mobility-profile nearest
    neighbours (see that module's docstring for why, and what it stands in
    for).
  - kmerge.py: the time-ordered merge that generalizes a group's check-ins
    into shared spatiotemporal bounding boxes (greedy here rather than the
    original's DP - see that module's docstring for the scalability
    reasoning).

Interface matches the other Anonymisation_Baselines (geo_indistinguishability.run_gi):
takes a (user_id, lat, lon, timestamp)
DataFrame, returns one in the same shape (lat/lon become each check-in's
generalization box's centroid), plus the box bounds themselves as extra
columns so callers can inspect anonymization strength instead of only ever
seeing the final point. orig_user_id/traj_id are carried through unchanged
when the input has them, same as geo_indistinguishability/bpucal.
"""

import numpy as np
import pandas as pd

from .grouping import build_anonymity_groups
from .kmerge import kmerge

BASE_OUTPUT_COLUMNS = [
    "user_id",
    "lat",
    "lon",
    "timestamp",
    "box_lat_min",
    "box_lat_max",
    "box_lon_min",
    "box_lon_max",
    "box_ts_min",
    "box_ts_max",
]


def run_kscale(df, k=5):
    """
    df: columns user_id, lat, lon, timestamp (plus optional orig_user_id/
        traj_id, carried straight through when present).
    k: anonymity group size (each user + their k-1 mobility-similar
       neighbours, see grouping.build_anonymity_groups).

    Returns a DataFrame with one row per original check-in (see
    BASE_OUTPUT_COLUMNS, plus orig_user_id/traj_id when the input has them):
    lat/lon are the generalization box's centroid (kept as the point-level
    location so this baseline slots into the same postprocess_perturbed_data
    pipeline as GI/BPUCAL); the box_* columns retain the actual generalization
    region.
    """
    df = df.reset_index(drop=True).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # Integer seconds since epoch. Deliberately not `.astype("int64") //
    # 10**9`: that assumes nanosecond-resolution datetime64, but pandas'
    # default resolution for pd.to_datetime has changed across versions
    # (e.g. microseconds in pandas >= 2.x on some builds), which would
    # silently divide by the wrong factor and corrupt every timestamp.
    ts_epoch = (
        (df["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    ).to_numpy()

    print(f"[k-scale] {len(df)} check-ins, {df['user_id'].nunique()} users, k={k}")
    groups = build_anonymity_groups(df, k)
    print(f"[k-scale] built {len(groups)} personal anonymity groups (k={k} each)")

    # Pre-split once by user_id (O(N)), so building each group's point pool
    # below is a handful of array concatenations rather than an O(len(df))
    # filter per user - matters at this project's scale (Shanghai alone has
    # ~10M check-ins).
    by_user = {
        uid: {
            "row_idx": g.index.to_numpy(),
            "lat": g["lat"].to_numpy(),
            "lon": g["lon"].to_numpy(),
            "ts": ts_epoch[g.index.to_numpy()],
        }
        for uid, g in df.groupby("user_id")
    }

    out_row_idx, out_lat, out_lon, out_box = [], [], [], []
    n_groups = len(groups)

    for n, (user_id, member_ids) in enumerate(groups.items(), 1):
        # member_ids[0] is always user_id itself (see build_anonymity_groups).
        parts = [by_user[m] for m in member_ids]
        lat = np.concatenate([p["lat"] for p in parts])
        lon = np.concatenate([p["lon"] for p in parts])
        ts = np.concatenate([p["ts"] for p in parts])
        row_idx = np.concatenate([p["row_idx"] for p in parts])
        member_idx = np.concatenate(
            [np.full(len(p["lat"]), i) for i, p in enumerate(parts)]
        )

        order, segments = kmerge(lat, lon, ts, member_idx, k=len(member_ids))

        sorted_member_idx = member_idx[order]
        sorted_row_idx = row_idx[order]
        box = np.empty((len(order), 6))
        for s, e, lat_min, lat_max, lon_min, lon_max, ts_min, ts_max in segments:
            box[s : e + 1] = (lat_min, lat_max, lon_min, lon_max, ts_min, ts_max)

        own_mask = sorted_member_idx == 0
        out_row_idx.append(sorted_row_idx[own_mask])
        out_box.append(box[own_mask])
        out_lat.append((box[own_mask, 0] + box[own_mask, 1]) / 2)
        out_lon.append((box[own_mask, 2] + box[own_mask, 3]) / 2)

        if n % 500 == 0 or n == n_groups:
            print(f"[k-scale] generalized {n}/{n_groups} users")

    row_idx = np.concatenate(out_row_idx)
    box = np.concatenate(out_box)
    lat = np.concatenate(out_lat)
    lon = np.concatenate(out_lon)

    # orig_user_id/traj_id (when present, e.g. Data/<dataset>/raw/train_orig_latlon.csv)
    # describe the original check-in itself, which k-scale doesn't change -
    # only its lat/lon are generalized - so they're carried straight through,
    # same as geo_indistinguishability/bpucal (see bpucal.py's passthrough_cols).
    passthrough_cols = [c for c in ("orig_user_id", "traj_id") if c in df.columns]
    result = df.loc[row_idx, ["user_id", "timestamp", *passthrough_cols]].reset_index(
        drop=True
    )
    result["lat"] = lat
    result["lon"] = lon
    result["box_lat_min"] = box[:, 0]
    result["box_lat_max"] = box[:, 1]
    result["box_lon_min"] = box[:, 2]
    result["box_lon_max"] = box[:, 3]
    result["box_ts_min"] = pd.to_datetime(box[:, 4], unit="s")
    result["box_ts_max"] = pd.to_datetime(box[:, 5], unit="s")

    print(
        f"[k-scale] done: {len(result)} generalized check-ins (from {len(df)} original)"
    )
    output_columns = [*passthrough_cols, *BASE_OUTPUT_COLUMNS]
    return result[output_columns]
