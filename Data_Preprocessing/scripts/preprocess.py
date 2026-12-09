"""Preprocess Foursquare NYC or Shanghai CDR into everything the pipeline reads from Data/<Dataset>/.

Stage 1: raw check-ins -> one row per (user_id, traj_id, timestamp), plus a copy with a geohash column.
Stage 2: trajectories, Word2Vec embeddings, stratified train/test split and mapping files.

    python -m Data_Preprocessing.scripts.preprocess --dataset Foursquare_NYC
    python -m Data_Preprocessing.scripts.preprocess --dataset Shanghai --raw <dir with .xlsx files>
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from Data_Preprocessing.scripts.preprocessing_utils import (
    add_geohash_column,
    build_trajectories_from_traj_id,
    complete_home_work_periods,
    discretize_home_work_location_dict,
    filter_valid_users,
    infer_home_work_locations,
    print_dataset_statistics,
    select_best_days,
    spatial_discretize_geohash,
    temporal_discretize,
)
from Utils.embeddings import run as train_embeddings

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent.parent

TIME_INTERVAL = 30  # minutes
GEOHASH_PRECISION = 7
MIN_DAYS = 7
MIN_RECORDS_PER_DAY = 7
MAX_DAYS_PER_USER = 100
HOME_WORK_HOURS = {
    "work_begin": 10,
    "work_end": 17,
    "workpause_begin": 12,
    "workpause_end": 14,
    "night_begin": 23,
    "night_end": 5,
}

TEST_SIZE = 0.2
RANDOM_STATE = 42
EMBEDDING_NAME = "orig"
TRAJ_COLUMNS = ["row_id", "user_id", "orig_user_id", "traj_id", "trajectory"]

# Original TSMC2014 file: tab-separated, no header.
NYC_COLUMNS = [
    "userId",
    "venueId",
    "venueCategoryId",
    "venueCategory",
    "latitude",
    "longitude",
    "timezoneOffset",
    "utcTimestamp",
]
SHANGHAI_REQUIRED_COLUMNS = {"user id", "latitude", "longitude", "start time", "end time"}

# --dataset -> (default raw input under Data/<Dataset>/raw/, output file stem)
DATASETS = {
    "Foursquare_NYC": ("dataset_TSMC2014_NYC.txt", "foursquare_nyc"),
    "Shanghai": ("shanghai_cdr", "shanghai"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument(
        "--raw",
        type=Path,
        help="raw input (NYC: the TSMC2014 .txt file, Shanghai: a directory of .xlsx files). "
        "Default: Data/<Dataset>/raw/<dataset_TSMC2014_NYC.txt | shanghai_cdr>",
    )
    parser.add_argument("--data-root", type=Path, default=REPOSITORY_ROOT / "Data")
    return parser.parse_args()


def require_columns(actual: Iterable[str], required: set[str], source: Path) -> None:
    missing = sorted(required.difference(actual))
    if missing:
        raise ValueError(f"{source} is missing column(s): {', '.join(missing)}")


# ---------------------------------------------------------------------
# Stage 1: raw source data -> trajectory table
# ---------------------------------------------------------------------


def read_nyc(raw_path: Path) -> pd.DataFrame:
    if not raw_path.is_file():
        raise FileNotFoundError(f"Foursquare NYC file not found: {raw_path}")
    print(f"Reading Foursquare NYC: {raw_path}")
    return pd.read_csv(raw_path, sep="\t", header=None, names=NYC_COLUMNS, encoding="latin-1")


def derive_nyc_poi_home_work(raw_df: pd.DataFrame) -> dict:
    """Each user's most frequent 'Home (private)' and 'Office' venue."""
    df = raw_df.copy()
    df["location"] = df["latitude"].astype(str) + "_" + df["longitude"].astype(str)

    def most_frequent(category: str, output_column: str) -> pd.DataFrame:
        return (
            df[df["venueCategory"] == category]
            .groupby(["userId", "location"])
            .size()
            .reset_index(name="count")
            .sort_values(["userId", "count"], ascending=[True, False])
            .drop_duplicates("userId")
            .rename(columns={"location": output_column})[["userId", output_column]]
        )

    home = most_frequent("Home (private)", "home_location")
    work = most_frequent("Office", "work_location")
    combined = home.merge(work, on="userId", how="outer").set_index("userId")
    combined = combined.where(pd.notna(combined), None)
    return combined.to_dict(orient="index")


def normalize_nyc(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns and convert UTC timestamps to local time."""
    df = raw_df.rename(
        columns={
            "userId": "user_id",
            "venueId": "venue_id",
            "venueCategory": "venue_category",
            "utcTimestamp": "timestamp",
        }
    ).copy()
    utc_timestamp = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    df["timestamp"] = (utc_timestamp + pd.to_timedelta(df["timezoneOffset"], unit="min")).dt.tz_localize(None)
    return df[["user_id", "timestamp", "latitude", "longitude", "venue_id", "venue_category"]]


def nyc_home_work(df: pd.DataFrame, poi_home_work: dict) -> pd.DataFrame:
    """Home/work from POI labels; a missing one falls back to the most visited location in its time window.

    Only users with at least one POI label get home/work locations, the others are not completed.
    """
    discretized = discretize_home_work_location_dict(poi_home_work, geohash_precision=GEOHASH_PRECISION)
    home_work = pd.DataFrame.from_dict(discretized, orient="index").rename_axis("user_id").reset_index()
    temporal = infer_home_work_locations(df, **HOME_WORK_HOURS)
    home_work = home_work.merge(temporal, on="user_id", how="left", suffixes=("", "_temporal"))
    for location in ("home_location", "work_location"):
        home_work[location] = home_work[location].fillna(home_work[f"{location}_temporal"])
    return home_work[["user_id", "home_location", "work_location"]]


def complete_and_select(df: pd.DataFrame, home_work: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    completed = complete_home_work_periods(df, home_work, time_interval=TIME_INTERVAL, **HOME_WORK_HOURS)
    final = select_best_days(
        completed,
        max_days_per_user=MAX_DAYS_PER_USER,
        min_records_per_day=MIN_RECORDS_PER_DAY,
    )
    return completed, final


def preprocess_nyc(raw_path: Path) -> tuple[pd.DataFrame, list]:
    raw_df = read_nyc(raw_path)
    poi_home_work = derive_nyc_poi_home_work(raw_df)
    normalized = normalize_nyc(raw_df)
    df = temporal_discretize(normalized, TIME_INTERVAL)
    df = spatial_discretize_geohash(df, geohash_precision=GEOHASH_PRECISION)
    # Valid users are counted on observed records, before home/work completion.
    df = filter_valid_users(df, MIN_DAYS, MIN_RECORDS_PER_DAY)
    completed_df, final_df = complete_and_select(df, nyc_home_work(df, poi_home_work))
    return final_df, [("Raw", normalized), ("After home/work completion", completed_df), ("Final", final_df)]


def process_shanghai_stationary(raw_df: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Expand each stay (start/end time) into one record per time interval."""
    require_columns(raw_df.columns, SHANGHAI_REQUIRED_COLUMNS, source)
    df = raw_df.dropna(subset=list(SHANGHAI_REQUIRED_COLUMNS)).copy()
    df = df.rename(columns={"user id": "user_id"})
    df["user_id"] = df["user_id"].astype(str)
    df["latitude"] = df["latitude"].astype("float64")
    df["longitude"] = df["longitude"].astype("float64")
    df["start time"] = pd.to_datetime(df["start time"])
    df["end time"] = pd.to_datetime(df["end time"])
    invalid = df["end time"] < df["start time"]
    if invalid.any():
        raise ValueError(f"{source}: {invalid.sum()} row(s) end before they start.")
    df["timestamp"] = df.apply(
        lambda row: pd.date_range(start=row["start time"], end=row["end time"], freq=f"{TIME_INTERVAL}min"),
        axis=1,
    )
    return df.explode("timestamp")[["user_id", "timestamp", "latitude", "longitude"]].drop_duplicates()


def preprocess_shanghai(raw_dir: Path) -> tuple[pd.DataFrame, list]:
    if not raw_dir.is_dir():
        raise NotADirectoryError(f"Shanghai raw directory not found: {raw_dir}")
    excel_files = sorted(raw_dir.glob("*.xlsx"))
    if not excel_files:
        raise FileNotFoundError(f"No .xlsx files found in: {raw_dir}")
    parts = []
    for excel_path in excel_files:
        print(f"Reading Shanghai workbook: {excel_path.name}")
        parts.append(process_shanghai_stationary(pd.read_excel(excel_path, engine="openpyxl"), excel_path))
    normalized = (
        pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    )
    df = temporal_discretize(normalized, TIME_INTERVAL)
    df = filter_valid_users(df, MIN_DAYS, MIN_RECORDS_PER_DAY)
    completed_df, final_df = complete_and_select(df, infer_home_work_locations(df, **HOME_WORK_HOURS))
    return final_df, [("Raw", normalized), ("After home/work completion", completed_df), ("Final", final_df)]


def write_stage1(final_df: pd.DataFrame, statistics: list, stem: str, data_dir: Path) -> Path:
    """Write the trajectory table, its geohash version and statistics. Returns the geohash CSV path."""
    raw_dir = data_dir / "raw"
    stats_dir = data_dir / "results" / "preprocessing"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(raw_dir / f"{stem}.csv", index=False)
    incl_geohashes_path = raw_dir / f"{stem}_incl_geohashes.csv"
    add_geohash_column(final_df, geohash_precision=GEOHASH_PRECISION).to_csv(incl_geohashes_path, index=False)

    reports = [print_dataset_statistics(frame, stem, section) for section, frame in statistics]
    (stats_dir / "statistics.txt").write_text("\n\n".join(reports) + "\n", encoding="utf-8")
    print(f"Trajectory table saved to: {incl_geohashes_path}")
    return incl_geohashes_path


# ---------------------------------------------------------------------
# Stage 2: trajectory table -> train/test + embeddings + mappings
# ---------------------------------------------------------------------


def split_train_test(traj_df: pd.DataFrame):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sss.split(traj_df, traj_df["user_id"]))
    # Stable sort: the shipped files used numpy's unstable quicksort, whose order within a user depends on the CPU.
    train_df = traj_df.iloc[train_idx].sort_values("user_id", kind="stable").reset_index(drop=True)
    test_df = traj_df.iloc[test_idx].sort_values("user_id", kind="stable").reset_index(drop=True)
    train_df["row_id"] = range(len(train_df))
    test_df["row_id"] = range(len(test_df))
    return train_df, test_df


def build_latlon_df(traj_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """One row per point of a split, with the lat/lon from the trajectory table."""
    exploded = traj_df[["orig_user_id", "user_id", "traj_id", "trajectory"]].explode("trajectory")
    exploded[["geohash", "timestamp"]] = pd.DataFrame(exploded["trajectory"].tolist(), index=exploded.index)
    exploded = exploded.drop(columns=["trajectory"])

    latlon_lookup = raw_df.rename(columns={"user_id": "orig_user_id"}).set_index(["orig_user_id", "timestamp"])[
        ["latitude", "longitude"]
    ]
    merged = exploded.join(latlon_lookup, on=["orig_user_id", "timestamp"])
    missing = merged["latitude"].isna().sum()
    if missing:
        raise ValueError(f"{missing} points couldn't be matched back to their lat/lon")

    merged = merged.rename(columns={"latitude": "lat", "longitude": "lon"})
    return merged[["orig_user_id", "traj_id", "user_id", "lat", "lon", "geohash", "timestamp"]]


def run_trajectory_pipeline(data_dir: Path, incl_geohashes_path: Path) -> None:
    raw_dir = data_dir / "raw"
    mappings_dir = data_dir / "mappings"
    mappings_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(incl_geohashes_path)

    print("[1/4] Building trajectories")
    traj_df = build_trajectories_from_traj_id(incl_geohashes_path, data_dir)

    print(f"[2/4] Training Word2Vec embeddings ({EMBEDDING_NAME})")
    embed_df = pd.DataFrame({"trajectory": traj_df["trajectory"].apply(lambda traj: [loc for loc, _ in traj])})
    train_embeddings(embed_df, str(data_dir), EMBEDDING_NAME)

    print(f"[3/4] Train/test split (test_size={TEST_SIZE}, stratified by user)")
    train_df, test_df = split_train_test(traj_df)
    print(f"  -> train: {len(train_df)}, test: {len(test_df)}")
    train_df[TRAJ_COLUMNS].to_csv(raw_dir / "train.csv", index=False)
    test_df[TRAJ_COLUMNS].to_csv(raw_dir / "test.csv", index=False)

    print("[4/4] Writing lat/lon files")
    build_latlon_df(train_df, raw_df).to_csv(raw_dir / "train_orig_latlon.csv", index=False)
    build_latlon_df(test_df, raw_df).to_csv(raw_dir / "test_orig_latlon.csv", index=False)
    print(f"Done: {data_dir}")


def main() -> None:
    args = parse_args()
    default_raw, stem = DATASETS[args.dataset]
    data_dir = args.data_root / args.dataset
    raw_path = (args.raw or data_dir / "raw" / default_raw).expanduser()

    if args.dataset == "Foursquare_NYC":
        final_df, statistics = preprocess_nyc(raw_path)
    else:
        final_df, statistics = preprocess_shanghai(raw_path)

    incl_geohashes_path = write_stage1(final_df, statistics, stem, data_dir)
    run_trajectory_pipeline(data_dir, incl_geohashes_path)


if __name__ == "__main__":
    main()
