import pickle
from pathlib import Path

import pandas as pd
import pygeohash as pgh

from Utils.geohash_neighbors import geohash_neighbors

# ---------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------

def print_dataset_statistics(df, dataset_name, section_name, user_col="user_id", timestamp_col="timestamp", latitude_col="latitude", longitude_col="longitude"):
    """Print and return summary statistics of a check-in table."""
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df["date"] = df[timestamp_col].dt.floor("D")
    df["location"] = df[latitude_col].astype(str) + "_" + df[longitude_col].astype(str)

    lines = []
    lines.append("=" * 80)
    lines.append(f"Dataset: {dataset_name}")
    lines.append(f"Section: {section_name}")
    lines.append("=" * 80)

    lines.append(f"Number of records: {len(df)}")
    lines.append(f"Number of unique users: {df[user_col].nunique()}")
    lines.append(f"Number of unique locations: {df['location'].nunique()}")

    lines.append("\nNumber of records per user:")
    lines.append(str(df.groupby(user_col)[timestamp_col].count().describe()))

    lines.append("\nNumber of days of data per user:")
    lines.append(str(df.groupby(user_col)["date"].nunique().describe()))

    lines.append("\nNumber of unique locations per user:")
    lines.append(str(df.groupby(user_col)["location"].nunique().describe()))

    lines.append("\nNumber of records per user per day:")
    lines.append(str(df.groupby([user_col, "date"])[timestamp_col].count().describe()))

    text = "\n".join(lines)
    print(text)
    return text
# ---------------------------------------------------------------------
# User filtering
# ---------------------------------------------------------------------

def get_valid_users(
    df,
    min_days,
    min_records_per_day,
    user_col="user_id",
    timestamp_col="timestamp",
):
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])

    user_day_counts = (
        df.groupby([
            user_col,
            df[timestamp_col].dt.floor("D")
        ])
        .size()
        .rename("n_records")
        .reset_index()
    )

    valid_days = user_day_counts[
        user_day_counts["n_records"] >= min_records_per_day
    ]

    valid_users = (
        valid_days
        .groupby(user_col)
        .size()
        .loc[lambda s: s >= min_days]
        .index
    )

    return valid_users


def filter_valid_users(
    df,
    min_days,
    min_records_per_day,
    user_col="user_id",
    timestamp_col="timestamp",
):
    valid_users = get_valid_users(
        df,
        min_days=min_days,
        min_records_per_day=min_records_per_day,
        user_col=user_col,
        timestamp_col=timestamp_col,
    )

    return df[df[user_col].isin(valid_users)].copy()


# ---------------------------------------------------------------------
# Temporal and Spatial discretization
# ---------------------------------------------------------------------

def temporal_discretize(
    df,
    time_interval,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
):
    """
    One record per user and time interval.

    If several locations exist in the same interval,
    keep the most visited location and preserve all columns.
    """

    df = df.copy()

    df[timestamp_col] = (
        pd.to_datetime(df[timestamp_col])
        .dt.floor(f"{time_interval}min")
    )

    df["_location"] = (
        df[latitude_col].astype(str)
        + "_"
        + df[longitude_col].astype(str)
    )

    location_counts = (
        df.groupby([user_col, timestamp_col, "_location"])
        .size()
        .reset_index(name="_n_visits")
    )

    most_visited_locations = location_counts.loc[
        location_counts
        .groupby([user_col, timestamp_col])["_n_visits"]
        .idxmax()
    ][[user_col, timestamp_col, "_location"]]

    # Keep one representative row for each selected location
    result = (
        most_visited_locations
        .merge(
            df,
            on=[user_col, timestamp_col, "_location"],
            how="left"
        )
        .drop_duplicates(
            subset=[user_col, timestamp_col]
        )
        .drop(columns=["_location"])
        .sort_values([user_col, timestamp_col])
        .reset_index(drop=True)
    )

    return result

def spatial_discretize_geohash(df, geohash_precision=7, latitude_col="latitude", longitude_col="longitude"):
    df = df.copy()
    geohashes = df.apply(lambda row: pgh.encode(row[latitude_col], row[longitude_col], precision=geohash_precision), axis=1)
    centroids = geohashes.apply(lambda gh: pgh.decode(gh))
    df[latitude_col] = centroids.apply(lambda x: float(x[0]))
    df[longitude_col] = centroids.apply(lambda x: float(x[1]))
    return df


def add_geohash_column(df, geohash_precision=7, latitude_col="latitude", longitude_col="longitude", geohash_col="geohash"):
    """Add a geohash string column encoding each row's lat/lon, without altering lat/lon."""
    df = df.copy()
    df[geohash_col] = df.apply(
        lambda row: pgh.encode(row[latitude_col], row[longitude_col], precision=geohash_precision),
        axis=1,
    )
    return df



# ---------------------------------------------------------------------
# Home/work inference and completion
# ---------------------------------------------------------------------

def infer_home_work_locations(
    df,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
    work_begin=10,
    work_end=17,
    workpause_begin=12,
    workpause_end=14,
    night_begin=23,
    night_end=5,
):
    """
    Home = most visited location during night period.
    Work = most visited location during work period excluding lunch pause.
    """

    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])

    df["hour"] = df[timestamp_col].dt.hour
    df["location"] = (
        df[latitude_col].astype(str)
        + "_"
        + df[longitude_col].astype(str)
    )

    home_mask = (
        (df["hour"] >= night_begin)
        | (df["hour"] < night_end)
    )

    work_mask = (
        (df["hour"] >= work_begin)
        & (df["hour"] < work_end)
        & ~(
            (df["hour"] >= workpause_begin)
            & (df["hour"] < workpause_end)
        )
    )

    home_locations = (
        df.loc[home_mask]
        .groupby([user_col, "location"])
        .size()
        .rename("home_visits")
        .reset_index()
        .sort_values([user_col, "home_visits"], ascending=[True, False])
        .drop_duplicates(user_col)
        .rename(columns={"location": "home_location"})
        [[user_col, "home_location", "home_visits"]]
    )

    work_locations = (
        df.loc[work_mask]
        .groupby([user_col, "location"])
        .size()
        .rename("work_visits")
        .reset_index()
        .sort_values([user_col, "work_visits"], ascending=[True, False])
        .drop_duplicates(user_col)
        .rename(columns={"location": "work_location"})
        [[user_col, "work_location", "work_visits"]]
    )

    return home_locations.merge(work_locations, on=user_col, how="outer")


def complete_home_work_periods(
    df,
    home_work,
    time_interval=30,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
    work_begin=10,
    work_end=17,
    workpause_begin=12,
    workpause_end=14,
    night_begin=23,
    night_end=5,
):
    """
    Complete missing timestamps during home/work periods only.
    Existing timestamps are never overwritten.
    """

    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df["date"] = df[timestamp_col].dt.floor("D")

    home_work = home_work.set_index(user_col)

    completed_rows = []

    for user_id, user_df in df.groupby(user_col):
        if user_id not in home_work.index:
            continue

        home_location = home_work.loc[user_id].get("home_location")
        work_location = home_work.loc[user_id].get("work_location")

        existing_timestamps = set(user_df[timestamp_col])
        user_dates = user_df["date"].unique()

        for date in user_dates:
            full_day_times = pd.date_range(
                start=date,
                end=date + pd.Timedelta(days=1) - pd.Timedelta(minutes=time_interval),
                freq=f"{time_interval}min",
            )

            for ts in full_day_times:
                if ts in existing_timestamps:
                    continue

                hour = ts.hour

                is_home_period = (
                    (hour >= night_begin)
                    | (hour < night_end)
                )

                is_work_period = (
                    (hour >= work_begin)
                    & (hour < work_end)
                    & ~(
                        (hour >= workpause_begin)
                        & (hour < workpause_end)
                    )
                )

                if is_home_period and pd.notna(home_location):
                    lat, lon = home_location.split("_")

                    completed_rows.append({
                        user_col: user_id,
                        timestamp_col: ts,
                        latitude_col: float(lat),
                        longitude_col: float(lon),
                    })

                elif is_work_period and pd.notna(work_location):
                    lat, lon = work_location.split("_")

                    completed_rows.append({
                        user_col: user_id,
                        timestamp_col: ts,
                        latitude_col: float(lat),
                        longitude_col: float(lon),
                    })

    completed_df = pd.DataFrame(completed_rows)

    result = pd.concat(
        [df.drop(columns=["date"]), completed_df],
        ignore_index=True,
    )

    result = (
        result
        .sort_values([user_col, timestamp_col])
        .reset_index(drop=True)
    )

    return result


def discretize_home_work_location_dict(home_work_location_dict, geohash_precision=7):
    def discretize_location(location):
        if location is None or pd.isna(location):
            return None
        lat, lon = map(float, str(location).split("_"))
        geohash_cell = pgh.encode(lat, lon, precision=geohash_precision)
        centroid_lat, centroid_lon = pgh.decode(geohash_cell)
        return f"{float(centroid_lat)}_{float(centroid_lon)}"
    discretized_dict = {}
    for user_id, locations in home_work_location_dict.items():
        discretized_dict[user_id] = {"home_location": discretize_location(locations.get("home_location")), "work_location": discretize_location(locations.get("work_location"))}
    return discretized_dict

# ---------------------------------------------------------------------
# Final trajectory selection
# ---------------------------------------------------------------------

def select_best_days(
    df,
    max_days_per_user=100,
    min_records_per_day=7,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
    traj_col="traj_id",
):
    """
    Keep only valid days, then cap each user to their best days.

    Valid days = days with at least `min_records_per_day` records.
    Best days = valid days with the largest number of records.
    """

    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df["date"] = df[timestamp_col].dt.floor("D")

    day_counts = (
        df.groupby([user_col, "date"])
        .size()
        .rename("n_records")
        .reset_index()
    )

    valid_days = day_counts[
        day_counts["n_records"] >= min_records_per_day
    ]

    best_days = (
        valid_days
        .sort_values(
            [user_col, "n_records", "date"],
            ascending=[True, False, True],
        )
        .groupby(user_col)
        .head(max_days_per_user)
        [[user_col, "date"]]
    )

    df = df.merge(best_days, on=[user_col, "date"], how="inner")

    df[traj_col] = (
        df[user_col].astype(str)
        + "_"
        + df["date"].dt.strftime("%Y-%m-%d")
    )

    df = df[
        [
            user_col,
            traj_col,
            timestamp_col,
            latitude_col,
            longitude_col,
        ]
    ]

    return (
        df.sort_values([user_col, timestamp_col])
        .reset_index(drop=True)
    )

# ---------------------------------------------------------------------
# Trajectory construction from an existing traj_id column
# ---------------------------------------------------------------------

def build_trajectories_from_traj_id(input_path, final_data_dir):
    """One row per (user_id, traj_id) trajectory, as a list of (geohash, timestamp) in time order.

    Also writes mappings/user_to_idx.pkl (original user id -> dense index used by the models)
    and mappings/geohash_neighbors.csv.
    """
    df = pd.read_csv(input_path)
    df["interval_start"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "interval_start"])
    print(
        f"{df['user_id'].nunique()} users, {df['traj_id'].nunique()} trajectories, "
        f"{len(df)} rows, {df['geohash'].nunique()} unique geohashes"
    )

    unique_users = sorted(df["user_id"].unique())
    user_to_idx = {u: i for i, u in enumerate(unique_users)}
    mappings_dir = Path(final_data_dir) / "mappings"
    mappings_dir.mkdir(parents=True, exist_ok=True)
    with open(mappings_dir / "user_to_idx.pkl", "wb") as f:
        pickle.dump(user_to_idx, f)

    neighbors_df = pd.DataFrame(
        [{"geohash": g, "neighbors": ",".join(sorted(geohash_neighbors(g)))} for g in df["geohash"].unique()]
    )
    neighbors_df.to_csv(mappings_dir / "geohash_neighbors.csv", index=False)

    grouped = df.groupby(["user_id", "traj_id"], sort=False).apply(
        lambda g: list(zip(g["geohash"], g["interval_start"].astype(str)))
    )
    orig_user_ids, traj_ids = zip(*grouped.index.tolist())
    return pd.DataFrame(
        {
            "orig_user_id": orig_user_ids,
            "user_id": [user_to_idx[u] for u in orig_user_ids],
            "traj_id": traj_ids,
            "trajectory": grouped.tolist(),
        }
    )
