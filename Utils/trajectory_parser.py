import ast
from pathlib import Path

import pandas as pd

from Utils.geo_lookup import encode_geohash


def parse_trajectory(traj_str):
    return ast.literal_eval(traj_str)


def convert_key_to_index(traj, key_to_index):
    return [key_to_index[t] for t in traj if t in key_to_index]


def convert_index_to_key(traj, index_to_key):
    return [index_to_key[i] for i in traj]


def reattach_timestamps(new_traj, old_traj):
    """new_traj: [loc, ...], old_traj: [(loc, timestamp), ...] -> [(new loc, timestamp), ...]"""
    if len(new_traj) != len(old_traj):
        print(
            "Warning: new trajectory length does not match old trajectory length. Cannot reattach timestamps."
        )
        return None

    return [(new_loc, ts) for new_loc, (_, ts) in zip(new_traj, old_traj)]


def finalize_perturbed_df(df, train_df, index_to_key):
    """
    Convert perturbed trajectories from vocab indices back to geohashes and reattach
    the original timestamps, orig_user_id and traj_id from train_df (matched on row_id).
    """
    df = df.copy()
    df["trajectory"] = df["trajectory"].apply(
        lambda traj: convert_index_to_key(traj, index_to_key=index_to_key)
    )
    passthrough_cols = [
        c
        for c in ("orig_user_id", "traj_id")
        if c in train_df.columns and c not in df.columns
    ]
    df = df.merge(
        train_df[["row_id", "trajectory"] + passthrough_cols], on="row_id", how="left"
    )
    df["trajectory"] = [
        reattach_timestamps(new_traj, old_traj)
        for new_traj, old_traj in zip(df["trajectory_x"], df["trajectory_y"])
    ]
    return df.drop(columns=["trajectory_x", "trajectory_y", "row_id"])


def remove_timestamps_traj(traj):
    return [loc for loc, _ in traj]


def remove_timestamps_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with timestamps removed from trajectories."""
    out = df.copy()
    out["trajectory"] = out["trajectory"].apply(remove_timestamps_traj)
    return out


def compute_geohashes(df, precision=7):
    """Recompute the geohash column from (perturbed) lat/lon."""
    df["geohash"] = df.apply(
        lambda row: encode_geohash(row["lat"], row["lon"], precision=precision), axis=1
    )
    return df


def build_daily_geohash_trajectories(df):
    """Group points back into one row per trajectory: by traj_id if present, else by (user_id, date)."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "timestamp"])

    has_traj_id = "traj_id" in df.columns
    if has_traj_id:
        group_keys = ["user_id", "traj_id"]
    else:
        df["date"] = df["timestamp"].dt.date
        group_keys = ["user_id", "date"]

    daily_traj = (
        df.groupby(group_keys)
        .apply(lambda g: list(zip(g["geohash"], g["timestamp"].astype(str))))
        .rename("trajectory")
        .reset_index()
    )

    keep_cols = (
        group_keys + ["trajectory"] if has_traj_id else ["user_id", "trajectory"]
    )

    if has_traj_id and "orig_user_id" in df.columns:
        orig_id_by_user = df.drop_duplicates("user_id").set_index("user_id")[
            "orig_user_id"
        ]
        daily_traj["orig_user_id"] = daily_traj["user_id"].map(orig_id_by_user)
        keep_cols = ["orig_user_id"] + keep_cols

    return daily_traj[keep_cols]


def parse_data_for_training(train_path, artifacts):

    key_to_index = artifacts["key_to_index"]

    train_df = pd.read_csv(train_path)

    # Parse trajectories
    train_df["trajectory"] = train_df["trajectory"].apply(
        lambda x: parse_trajectory(x) if isinstance(x, str) else x
    )
    train_df_no_timestamp = train_df.copy()

    # Remove timestamps from trajectories, keep only geohashes
    train_df_no_timestamp["trajectory"] = train_df_no_timestamp["trajectory"].apply(
        lambda traj: remove_timestamps_traj(traj)
    )
    # Convert geohash keys to indices using the key_to_index mapping from the embeddings
    train_df_no_timestamp["trajectory"] = train_df_no_timestamp["trajectory"].apply(
        lambda traj: convert_key_to_index(traj, key_to_index)
    )
    # Add row_id for merging later
    for df in [train_df, train_df_no_timestamp]:
        df["row_id"] = range(len(df))

    return train_df, train_df_no_timestamp


def parse_train_and_test_data_for_training(train_path, test_path, artifacts):

    key_to_index = artifacts["key_to_index"]

    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Parse trajectories
    train_df["trajectory"] = train_df["trajectory"].apply(
        lambda x: parse_trajectory(x) if isinstance(x, str) else x
    )
    test_df["trajectory"] = test_df["trajectory"].apply(
        lambda x: parse_trajectory(x) if isinstance(x, str) else x
    )
    train_df_no_timestamp = train_df.copy()
    test_df_no_timestamp = test_df.copy()

    # Remove timestamps from trajectories, keep only geohashes
    train_df_no_timestamp["trajectory"] = train_df_no_timestamp["trajectory"].apply(
        lambda traj: remove_timestamps_traj(traj)
    )
    test_df_no_timestamp["trajectory"] = test_df_no_timestamp["trajectory"].apply(
        lambda traj: remove_timestamps_traj(traj)
    )
    # Convert geohash keys to indices using the key_to_index mapping from the embeddings
    test_df_no_timestamp["trajectory"] = test_df_no_timestamp["trajectory"].apply(
        lambda traj: convert_key_to_index(traj, key_to_index)
    )
    train_df_no_timestamp["trajectory"] = train_df_no_timestamp["trajectory"].apply(
        lambda traj: convert_key_to_index(traj, key_to_index=artifacts["key_to_index"])
    )
    # Add row_id for merging later
    for df in [train_df, test_df, train_df_no_timestamp, test_df_no_timestamp]:
        df["row_id"] = range(len(df))

    return train_df, test_df, train_df_no_timestamp, test_df_no_timestamp


def load_test_data(raw_dir: Path) -> pd.DataFrame:
    """Load and parse the test split (with and without timestamps)."""
    test_df = pd.read_csv(raw_dir / "test.csv")
    test_df["trajectory"] = test_df["trajectory"].apply(
        lambda x: parse_trajectory(x) if isinstance(x, str) else x
    )
    return test_df


def load_data(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train points with lat/lon, test trajectories, test trajectories without timestamps)."""
    train_df = pd.read_csv(raw_dir / "train_orig_latlon.csv")
    test_df = load_test_data(raw_dir)
    test_df_no_time = remove_timestamps_df(test_df)
    return train_df, test_df, test_df_no_time
