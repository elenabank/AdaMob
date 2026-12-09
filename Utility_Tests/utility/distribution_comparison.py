from pathlib import Path

import numpy as np
import pandas as pd


def hellinger_distance_from_probabilities(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def compute_shared_bins(original_values, anonymized_values, n_bins=50):
    original_values = np.asarray(original_values, dtype=float)
    anonymized_values = np.asarray(anonymized_values, dtype=float)
    combined_values = np.concatenate([original_values, anonymized_values])
    combined_values = combined_values[np.isfinite(combined_values)]

    if combined_values.size == 0:
        raise ValueError("No finite values are available to compute histogram bins.")

    min_value = combined_values.min()
    max_value = combined_values.max()

    if min_value == max_value:
        min_value -= 0.5
        max_value += 0.5

    return np.linspace(min_value, max_value, n_bins + 1)


def compute_histogram_probabilities(values, bins):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, bins=bins)
    total = counts.sum()
    return counts / total if total > 0 else np.zeros(len(bins) - 1, dtype=float)


def hellinger_distance(original_values, anonymized_values, n_bins=50):
    bins = compute_shared_bins(original_values, anonymized_values, n_bins=n_bins)
    original_probabilities = compute_histogram_probabilities(original_values, bins)
    anonymized_probabilities = compute_histogram_probabilities(anonymized_values, bins)
    return hellinger_distance_from_probabilities(
        original_probabilities, anonymized_probabilities
    )


RELATIVE_GAP_EPSILON = 1e-6


def compute_per_user_gap(
    original_metric_df, anonymized_metric_df, metric_col, user_col="user_id"
):
    original_df = original_metric_df[[user_col, metric_col]].dropna().copy()
    anonymized_df = anonymized_metric_df[[user_col, metric_col]].dropna().copy()
    original_df = original_df.rename(columns={metric_col: "original_value"})
    anonymized_df = anonymized_df.rename(columns={metric_col: "anonymized_value"})
    gap_df = original_df.merge(anonymized_df, on=user_col, how="inner")
    gap_df["signed_gap"] = gap_df["anonymized_value"] - gap_df["original_value"]
    gap_df["absolute_gap"] = gap_df["signed_gap"].abs()
    # Treat near-zero originals as zero so tiny values don't blow up the relative gap.
    gap_df["relative_gap"] = np.where(
        gap_df["original_value"].abs() > RELATIVE_GAP_EPSILON,
        gap_df["absolute_gap"] / gap_df["original_value"].abs(),
        np.nan,
    )
    return gap_df


def summarize_per_user_gap(gap_df):
    summary = {}
    summary["n_common_users"] = len(gap_df)
    summary["mean_original"] = float(gap_df["original_value"].mean())
    summary["mean_anonymized"] = float(gap_df["anonymized_value"].mean())
    summary["median_original"] = float(gap_df["original_value"].median())
    summary["median_anonymized"] = float(gap_df["anonymized_value"].median())
    summary["mean_signed_gap"] = float(gap_df["signed_gap"].mean())
    summary["mean_absolute_gap"] = float(gap_df["absolute_gap"].mean())
    summary["median_absolute_gap"] = float(gap_df["absolute_gap"].median())
    summary["std_absolute_gap"] = float(gap_df["absolute_gap"].std())
    summary["mean_relative_gap"] = float(gap_df["relative_gap"].mean())
    summary["median_relative_gap"] = float(gap_df["relative_gap"].median())
    return summary


def compare_metric_distributions(
    original_metrics_df,
    anonymized_metrics_df,
    metric_col,
    user_col="user_id",
    n_bins=50,
):
    original_values = original_metrics_df[metric_col].dropna().to_numpy()
    anonymized_values = anonymized_metrics_df[metric_col].dropna().to_numpy()
    distance = hellinger_distance(original_values, anonymized_values, n_bins=n_bins)
    gap_df = compute_per_user_gap(
        original_metrics_df,
        anonymized_metrics_df,
        metric_col=metric_col,
        user_col=user_col,
    )
    result = {}
    result["metric"] = metric_col
    result["hellinger_distance"] = distance
    result["original_n_users"] = int(
        original_metrics_df.loc[
            original_metrics_df[metric_col].notna(), user_col
        ].nunique()
    )
    result["anonymized_n_users"] = int(
        anonymized_metrics_df.loc[
            anonymized_metrics_df[metric_col].notna(), user_col
        ].nunique()
    )
    result["gap_summary"] = summarize_per_user_gap(gap_df)
    result["per_user_gap"] = gap_df
    return result


def compare_multiple_metrics(
    original_metrics_df,
    anonymized_metrics_df,
    metric_columns,
    user_col="user_id",
    n_bins=50,
):
    results = {}

    for metric_col in metric_columns:
        results[metric_col] = compare_metric_distributions(
            original_metrics_df,
            anonymized_metrics_df,
            metric_col=metric_col,
            user_col=user_col,
            n_bins=n_bins,
        )

    return results


def results_to_summary_dataframe(results):
    rows = []

    for metric_name, metric_result in results.items():
        gap_summary = metric_result["gap_summary"]
        row = {}
        row["metric"] = metric_name
        row["hellinger_distance"] = metric_result["hellinger_distance"]
        row["original_n_users"] = metric_result["original_n_users"]
        row["anonymized_n_users"] = metric_result["anonymized_n_users"]
        row["n_common_users"] = gap_summary["n_common_users"]
        row["mean_original"] = gap_summary["mean_original"]
        row["mean_anonymized"] = gap_summary["mean_anonymized"]
        row["median_original"] = gap_summary["median_original"]
        row["median_anonymized"] = gap_summary["median_anonymized"]
        row["mean_signed_gap"] = gap_summary["mean_signed_gap"]
        row["mean_absolute_gap"] = gap_summary["mean_absolute_gap"]
        row["median_absolute_gap"] = gap_summary["median_absolute_gap"]
        row["std_absolute_gap"] = gap_summary["std_absolute_gap"]
        row["mean_relative_gap"] = gap_summary["mean_relative_gap"]
        row["median_relative_gap"] = gap_summary["median_relative_gap"]
        rows.append(row)

    return pd.DataFrame(rows)


def save_comparison_results(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df = results_to_summary_dataframe(results)
    summary_df.to_csv(output_dir / "mobility_utility_summary.csv", index=False)

    for metric_name, metric_result in results.items():
        metric_result["per_user_gap"].to_csv(
            output_dir / f"{metric_name}_per_user_gap.csv", index=False
        )

    return summary_df
