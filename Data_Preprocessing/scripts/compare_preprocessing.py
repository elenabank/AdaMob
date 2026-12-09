"""Compare the preprocessing outputs of two Data/<Dataset> folders (e.g. a fresh run vs. the shipped files).

    python -m Data_Preprocessing.scripts.compare_preprocessing <reference_dir> <new_dir>

Word2Vec embeddings are not compared, they differ between runs. train/test.csv are compared by
traj_id, since the row order within a user may differ.
"""

import pickle
import sys
from pathlib import Path

import pandas as pd

CSV_FILES = [
    ("raw/foursquare_nyc_incl_geohashes.csv", ["user_id", "traj_id", "timestamp"]),
    ("raw/train.csv", ["traj_id"]),
    ("raw/test.csv", ["traj_id"]),
    ("raw/train_orig_latlon.csv", ["traj_id", "timestamp"]),
    ("raw/test_orig_latlon.csv", ["traj_id", "timestamp"]),
    ("mappings/geohash_neighbors.csv", ["geohash"]),
]
PICKLE_FILES = ["mappings/user_to_idx.pkl"]


def compare_csv(ref_path: Path, new_path: Path, keys: list[str]) -> str:
    ref, new = pd.read_csv(ref_path), pd.read_csv(new_path)
    if "row_id" in ref.columns:
        ref, new = ref.drop(columns="row_id"), new.drop(columns="row_id", errors="ignore")
    ref = ref.sort_values(keys, kind="stable").reset_index(drop=True)
    new = new.sort_values(keys, kind="stable").reset_index(drop=True)
    if ref.equals(new):
        return "identical"
    if list(ref.columns) != list(new.columns):
        return f"different columns: {list(ref.columns)} vs {list(new.columns)}"
    merged = ref.merge(new, on=keys, how="outer", indicator=True, suffixes=("_ref", "_new"))
    only_ref = (merged["_merge"] == "left_only").sum()
    only_new = (merged["_merge"] == "right_only").sum()
    both = merged[merged["_merge"] == "both"]
    diffs = {}
    for col in ref.columns.difference(keys):
        a, b = both[f"{col}_ref"], both[f"{col}_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            n = ((a - b).abs() > 1e-9).sum()
        else:
            n = (a.astype(str) != b.astype(str)).sum()
        if n:
            diffs[col] = int(n)
    return f"{len(ref)} vs {len(new)} rows, only in reference: {only_ref}, only in new: {only_new}, differing values: {diffs or 'none'}"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
    for name, keys in CSV_FILES:
        if not (ref_dir / name).exists() or not (new_dir / name).exists():
            print(f"{name}: missing in one folder, skipped")
            continue
        print(f"{name}: {compare_csv(ref_dir / name, new_dir / name, keys)}")
    for name in PICKLE_FILES:
        if not (ref_dir / name).exists() or not (new_dir / name).exists():
            print(f"{name}: missing in one folder, skipped")
            continue
        with open(ref_dir / name, "rb") as f_ref, open(new_dir / name, "rb") as f_new:
            same = pickle.load(f_ref) == pickle.load(f_new)
        print(f"{name}: {'identical' if same else 'different'}")


if __name__ == "__main__":
    main()
