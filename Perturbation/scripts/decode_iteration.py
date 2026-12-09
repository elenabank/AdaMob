"""Decode one iteration's train_perturbed.csv (vocab indices) into geohashes, timestamps and lat/lon.

Used for the per-iteration results (e.g. utility over iterations).

    python -m Perturbation.scripts.decode_iteration --data-dir Data/Foursquare_NYC \
        --experiment adamob_baseline --iteration 5

Writes train_perturbed_decoded.csv and train_perturbed_decoded_latlon.csv into
results/perturbation/<experiment>/iter_<N>/.
"""

import argparse
import ast
import pickle
from pathlib import Path

import geohash2
import pandas as pd

_decode_cache = {}


def decode_geohash(gh, ndigits=5):
    """(lat, lon) cell center of a geohash, rounded to 5 decimals (as Utils.geo_lookup.decode_geohash)."""
    cached = _decode_cache.get(gh)
    if cached is not None:
        return cached
    lat, lon, _, _ = geohash2.decode_exactly(gh)
    result = (round(lat, ndigits), round(lon, ndigits))
    _decode_cache[gh] = result
    return result


def reattach_timestamps(new_traj_geohashes, old_traj_with_timestamps):
    """Pair the perturbed geohashes with the original timestamps (same length)."""
    if len(new_traj_geohashes) != len(old_traj_with_timestamps):
        print(
            "Warning: perturbed trajectory length does not match original - skipping timestamp reattachment for this row."
        )
        return None
    return [
        (new_gh, ts)
        for new_gh, (_, ts) in zip(new_traj_geohashes, old_traj_with_timestamps)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Decode one perturbation iteration's train_perturbed.csv into real geohashes/timestamps/lat-lon"
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to a dataset's Data/<dataset> folder (contains raw/, mappings/, results/)",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment folder name under <data-dir>/results/perturbation/",
    )
    parser.add_argument(
        "--iteration",
        required=True,
        type=int,
        help="1-indexed iteration number to decode, e.g. 5",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    iter_dir = (
        data_dir
        / "results"
        / "perturbation"
        / args.experiment
        / f"iter_{args.iteration}"
    )
    perturbed_path = iter_dir / "train_perturbed.csv"
    if not perturbed_path.exists():
        raise FileNotFoundError(
            f"No train_perturbed.csv found for iteration {args.iteration} under {iter_dir}"
        )

    index_to_key_path = data_dir / "mappings" / "wv_index_to_key_orig.pkl"
    with open(index_to_key_path, "rb") as f:
        index_to_key = pickle.load(f)

    print(
        "Reading original (pre-perturbation) train.csv for timestamps/orig_user_id/traj_id..."
    )
    train_df = pd.read_csv(data_dir / "raw" / "train.csv")
    train_df["trajectory"] = train_df["trajectory"].apply(ast.literal_eval)
    has_orig_ids = "orig_user_id" in train_df.columns and "traj_id" in train_df.columns
    if not has_orig_ids:
        print(
            "Note: raw/train.csv has no orig_user_id/traj_id columns for this dataset - "
            "those columns will be left out of the decoded output."
        )
    orig_traj_by_row_id = dict(zip(train_df["row_id"], train_df["trajectory"]))
    orig_user_id_by_row_id = (
        dict(zip(train_df["row_id"], train_df["orig_user_id"])) if has_orig_ids else {}
    )
    traj_id_by_row_id = (
        dict(zip(train_df["row_id"], train_df["traj_id"])) if has_orig_ids else {}
    )

    print(
        f"Reading iteration {args.iteration}'s train_perturbed.csv (vocab indices)..."
    )
    iter_df = pd.read_csv(perturbed_path)
    iter_df["trajectory"] = iter_df["trajectory"].apply(ast.literal_eval)

    print("Decoding vocab indices back to geohashes and reattaching timestamps...")
    decoded_trajectories = []
    for row_id, indices in zip(iter_df["row_id"], iter_df["trajectory"]):
        geohashes = [index_to_key[i] for i in indices]
        decoded_trajectories.append(
            reattach_timestamps(geohashes, orig_traj_by_row_id[row_id])
        )

    decoded_df = iter_df.copy()
    decoded_df["trajectory"] = decoded_trajectories
    if has_orig_ids:
        decoded_df["orig_user_id"] = decoded_df["row_id"].map(orig_user_id_by_row_id)
        decoded_df["traj_id"] = decoded_df["row_id"].map(traj_id_by_row_id)

    print("Converting to lat/lon (one row per point)...")
    latlon_records = []
    for _, row in decoded_df.iterrows():
        if row["trajectory"] is None:
            continue
        for geohash, timestamp in row["trajectory"]:
            lat, lon = decode_geohash(geohash)
            latlon_records.append(
                {
                    "row_id": row["row_id"],
                    "orig_user_id": row.get("orig_user_id"),
                    "traj_id": row.get("traj_id"),
                    "user_id": row["user_id"],
                    "lat": lat,
                    "lon": lon,
                    "geohash": geohash,
                    "timestamp": timestamp,
                }
            )
    decoded_latlon_df = pd.DataFrame(latlon_records)

    out_path = iter_dir / "train_perturbed_decoded.csv"
    out_latlon_path = iter_dir / "train_perturbed_decoded_latlon.csv"
    decoded_df.to_csv(out_path, index=False)
    decoded_latlon_df.to_csv(out_latlon_path, index=False)

    print(f"Saved decoded iteration {args.iteration}:")
    print(f"  {out_path}")
    print(f"  {out_latlon_path}")


if __name__ == "__main__":
    main()
