import json
from pathlib import Path

import numpy as np

from Utility_Tests.utility.distribution_comparison import (
    compare_multiple_metrics,
    save_comparison_results,
)
from Utility_Tests.utility.markov_predictor import compare_original_and_perturbed_markov
from Utility_Tests.utility.mobility_statistics import compute_all_mobility_statistics


def make_json_serializable(value):
    if isinstance(value, dict):
        return {key: make_json_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_serializable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def validate_dataset(
    df,
    dataset_name,
    user_col="user_id",
    traj_col="traj_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
):
    required_columns = [user_col, traj_col, timestamp_col, latitude_col, longitude_col]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing_columns}"
        )


def save_mobility_statistics(original_metrics_df, anonymized_metrics_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_metrics_df.to_csv(
        output_dir / "original_per_user_mobility_statistics.csv", index=False
    )
    anonymized_metrics_df.to_csv(
        output_dir / "anonymized_per_user_mobility_statistics.csv", index=False
    )


def build_global_summary(statistics_summary_df, markov_summary_df):
    statistics_summary = statistics_summary_df.copy()
    statistics_summary["utility_component"] = "mobility_statistics"
    statistics_summary["evaluation_type"] = "distribution_preservation"
    markov_summary = markov_summary_df.copy()
    markov_summary["utility_component"] = "next_location_prediction"
    markov_summary["evaluation_type"] = "downstream_utility"
    return statistics_summary, markov_summary


def evaluate_utility(
    original_dataset_df,
    anonymized_dataset_df,
    original_test_df,
    output_dir,
    geohash_precision=7,
    markov_order=2,
    k_values=(1, 5, 10),
    n_bins=50,
    user_col="user_id",
    traj_col="traj_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
):
    output_dir = Path(output_dir)
    statistics_dir = output_dir / "mobility_statistics"
    markov_dir = output_dir / "markov_prediction"
    output_dir.mkdir(parents=True, exist_ok=True)
    statistics_dir.mkdir(parents=True, exist_ok=True)
    markov_dir.mkdir(parents=True, exist_ok=True)

    validate_dataset(
        original_dataset_df,
        "original_dataset_df",
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    validate_dataset(
        anonymized_dataset_df,
        "anonymized_dataset_df",
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    validate_dataset(
        original_test_df,
        "original_test_df",
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    original_train_df = original_dataset_df.copy()
    anonymized_train_df = anonymized_dataset_df.copy()

    print("Computing mobility statistics for the original dataset...")
    original_metrics_df = compute_all_mobility_statistics(
        original_dataset_df,
        user_col=user_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )

    print("Computing mobility statistics for the anonymized dataset...")
    anonymized_metrics_df = compute_all_mobility_statistics(
        anonymized_dataset_df,
        user_col=user_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )

    save_mobility_statistics(original_metrics_df, anonymized_metrics_df, statistics_dir)

    metric_columns = [
        "stationarity",
        "repetitiveness",
        "unique_locations",
        "radius_of_gyration_km",
    ]

    print("Comparing mobility-statistic distributions...")
    statistics_results = compare_multiple_metrics(
        original_metrics_df,
        anonymized_metrics_df,
        metric_columns=metric_columns,
        user_col=user_col,
        n_bins=n_bins,
    )

    statistics_summary_df = save_comparison_results(statistics_results, statistics_dir)

    print("Training and evaluating second-order Markov predictors...")
    (
        markov_summary_df,
        markov_per_trajectory_df,
        original_markov_model,
        anonymized_markov_model,
    ) = compare_original_and_perturbed_markov(
        original_train_df,
        anonymized_train_df,
        original_test_df,
        geohash_precision=geohash_precision,
        order=markov_order,
        k_values=k_values,
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )

    markov_summary_df.to_csv(markov_dir / "markov_utility_summary.csv", index=False)
    markov_per_trajectory_df.to_csv(
        markov_dir / "markov_per_trajectory_results.csv", index=False
    )

    statistics_summary_df, markov_summary_df = build_global_summary(
        statistics_summary_df, markov_summary_df
    )

    statistics_summary_df.to_csv(
        output_dir / "statistical_utility_summary.csv", index=False
    )
    markov_summary_df.to_csv(output_dir / "downstream_utility_summary.csv", index=False)

    overall_summary = {}
    overall_summary["configuration"] = {}
    overall_summary["configuration"]["geohash_precision"] = geohash_precision
    overall_summary["configuration"]["markov_order"] = markov_order
    overall_summary["configuration"]["k_values"] = list(k_values)
    overall_summary["configuration"]["hellinger_n_bins"] = n_bins
    overall_summary["dataset_sizes"] = {}
    overall_summary["dataset_sizes"]["original_dataset_records"] = len(
        original_dataset_df
    )
    overall_summary["dataset_sizes"]["anonymized_dataset_records"] = len(
        anonymized_dataset_df
    )
    overall_summary["dataset_sizes"]["original_train_records"] = len(original_train_df)
    overall_summary["dataset_sizes"]["anonymized_train_records"] = len(
        anonymized_train_df
    )
    overall_summary["dataset_sizes"]["original_test_records"] = len(original_test_df)
    overall_summary["dataset_sizes"]["original_dataset_users"] = original_dataset_df[
        user_col
    ].nunique()
    overall_summary["dataset_sizes"]["anonymized_dataset_users"] = (
        anonymized_dataset_df[user_col].nunique()
    )
    overall_summary["mobility_statistics"] = statistics_summary_df.to_dict(
        orient="records"
    )
    overall_summary["markov_prediction"] = markov_summary_df.to_dict(orient="records")

    with open(output_dir / "utility_summary.json", "w", encoding="utf-8") as file:
        json.dump(make_json_serializable(overall_summary), file, indent=4)

    print("Utility evaluation completed.")
    print(f"Results saved to: {output_dir}")

    results = {}
    results["original_metrics"] = original_metrics_df
    results["anonymized_metrics"] = anonymized_metrics_df
    results["statistics_results"] = statistics_results
    results["statistics_summary"] = statistics_summary_df
    results["markov_summary"] = markov_summary_df
    results["markov_per_trajectory"] = markov_per_trajectory_df
    results["original_markov_model"] = original_markov_model
    results["anonymized_markov_model"] = anonymized_markov_model

    return results
