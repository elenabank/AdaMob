"""
A second-order Markov next-location predictor, used as a utility baseline to
compare how well original vs. perturbed trajectories preserve predictability
(compare_original_and_perturbed_markov trains one SecondOrderMarkovPredictor
per dataset and reports top-k accuracy on the held-out test set).
"""

from collections import Counter, defaultdict

import geohash2
import numpy as np
import pandas as pd


def add_geohash_locations(
    df,
    geohash_precision=7,
    latitude_col="latitude",
    longitude_col="longitude",
    location_col="location",
):
    df = df.copy()
    df[latitude_col] = pd.to_numeric(df[latitude_col], errors="coerce")
    df[longitude_col] = pd.to_numeric(df[longitude_col], errors="coerce")
    df = df.dropna(subset=[latitude_col, longitude_col])
    df[location_col] = [
        geohash2.encode(lat, lon, precision=geohash_precision)
        for lat, lon in zip(df[latitude_col], df[longitude_col])
    ]
    return df


def build_trajectory_sequences(
    df,
    geohash_precision=7,
    user_col="user_id",
    traj_col="traj_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
    location_col="location",
):
    df = add_geohash_locations(
        df,
        geohash_precision=geohash_precision,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
        location_col=location_col,
    )
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values([user_col, traj_col, timestamp_col])
    trajectories = (
        df.groupby([user_col, traj_col])[location_col]
        .apply(list)
        .reset_index(name="sequence")
    )
    return trajectories


def compare_original_and_perturbed_markov(
    original_train_df,
    perturbed_train_df,
    test_df,
    geohash_precision=7,
    order=2,
    k_values=(1, 5, 10),
    user_col="user_id",
    traj_col="traj_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
):
    original_model = SecondOrderMarkovPredictor(order=order)
    perturbed_model = SecondOrderMarkovPredictor(order=order)

    original_model.fit_dataframe(
        original_train_df,
        geohash_precision=geohash_precision,
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    perturbed_model.fit_dataframe(
        perturbed_train_df,
        geohash_precision=geohash_precision,
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )

    original_results, original_per_trajectory = original_model.evaluate_dataframe(
        test_df,
        geohash_precision=geohash_precision,
        k_values=k_values,
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    perturbed_results, perturbed_per_trajectory = perturbed_model.evaluate_dataframe(
        test_df,
        geohash_precision=geohash_precision,
        k_values=k_values,
        user_col=user_col,
        traj_col=traj_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )

    summary_rows = []

    for k in k_values:
        metric = f"top_{k}_accuracy"
        original_accuracy = original_results[metric]
        perturbed_accuracy = perturbed_results[metric]
        absolute_gap = perturbed_accuracy - original_accuracy
        absolute_drop = original_accuracy - perturbed_accuracy
        relative_drop = (
            absolute_drop / original_accuracy if original_accuracy > 0 else np.nan
        )
        summary_rows.append(
            {
                "metric": metric,
                "original_train_accuracy": original_accuracy,
                "perturbed_train_accuracy": perturbed_accuracy,
                "signed_gap": absolute_gap,
                "absolute_drop": absolute_drop,
                "relative_drop": relative_drop,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    per_trajectory_df = original_per_trajectory.merge(
        perturbed_per_trajectory,
        on=[user_col, traj_col],
        how="inner",
        suffixes=("_original_train", "_perturbed_train"),
    )

    for k in k_values:
        original_col = f"top_{k}_accuracy_original_train"
        perturbed_col = f"top_{k}_accuracy_perturbed_train"
        per_trajectory_df[f"top_{k}_signed_gap"] = (
            per_trajectory_df[perturbed_col] - per_trajectory_df[original_col]
        )
        per_trajectory_df[f"top_{k}_absolute_drop"] = (
            per_trajectory_df[original_col] - per_trajectory_df[perturbed_col]
        )

    return summary_df, per_trajectory_df, original_model, perturbed_model


class SecondOrderMarkovPredictor:
    def __init__(self, order=2):
        self.order = order
        self.transitions = defaultdict(Counter)
        self.unigram_counts = Counter()
        self.vocabulary = set()
        self.is_fitted = False
        self._unigram_ranked_cache = None
        self._context_rank_cache = {}

    def fit_sequences(self, sequences):
        self.transitions = defaultdict(Counter)
        self.unigram_counts = Counter()
        self.vocabulary = set()
        self._unigram_ranked_cache = None
        self._context_rank_cache = {}

        for sequence in sequences:
            sequence = list(sequence)
            self.vocabulary.update(sequence)
            self.unigram_counts.update(sequence)

            for index in range(len(sequence) - self.order):
                context = tuple(sequence[index : index + self.order])
                next_location = sequence[index + self.order]
                self.transitions[context][next_location] += 1

        self.is_fitted = True
        return self

    def fit_dataframe(
        self,
        df,
        geohash_precision=7,
        user_col="user_id",
        traj_col="traj_id",
        timestamp_col="timestamp",
        latitude_col="latitude",
        longitude_col="longitude",
        location_col="location",
    ):
        trajectories = build_trajectory_sequences(
            df,
            geohash_precision=geohash_precision,
            user_col=user_col,
            traj_col=traj_col,
            timestamp_col=timestamp_col,
            latitude_col=latitude_col,
            longitude_col=longitude_col,
            location_col=location_col,
        )
        self.fit_sequences(trajectories["sequence"])
        return self

    def _rank_candidates(self, context):
        context = tuple(context)

        cached = self._context_rank_cache.get(context)
        if cached is not None:
            return cached

        if context in self.transitions and len(self.transitions[context]) > 0:
            ranked = [
                location for location, count in self.transitions[context].most_common()
            ]
        else:
            if self._unigram_ranked_cache is None:
                self._unigram_ranked_cache = [
                    location for location, count in self.unigram_counts.most_common()
                ]
            ranked = self._unigram_ranked_cache

        self._context_rank_cache[context] = ranked
        return ranked

    def evaluate_sequence(self, sequence, k_values=(1, 5, 10)):
        sequence = list(sequence)
        hits = {k: 0 for k in k_values}
        total_predictions = max(0, len(sequence) - self.order)

        if total_predictions == 0:
            result = {f"top_{k}_accuracy": np.nan for k in k_values}
            result["n_predictions"] = 0
            return result

        for index in range(total_predictions):
            context = sequence[index : index + self.order]
            true_next_location = sequence[index + self.order]
            ranked_locations = self._rank_candidates(context)

            for k in k_values:
                if true_next_location in ranked_locations[:k]:
                    hits[k] += 1

        result = {f"top_{k}_accuracy": hits[k] / total_predictions for k in k_values}
        result["n_predictions"] = total_predictions
        return result

    def evaluate_dataframe(
        self,
        df,
        geohash_precision=7,
        k_values=(1, 5, 10),
        user_col="user_id",
        traj_col="traj_id",
        timestamp_col="timestamp",
        latitude_col="latitude",
        longitude_col="longitude",
        location_col="location",
    ):
        if not self.is_fitted:
            raise RuntimeError("The model must be fitted before evaluation.")

        trajectories = build_trajectory_sequences(
            df,
            geohash_precision=geohash_precision,
            user_col=user_col,
            traj_col=traj_col,
            timestamp_col=timestamp_col,
            latitude_col=latitude_col,
            longitude_col=longitude_col,
            location_col=location_col,
        )
        trajectory_results = []

        for _, row in trajectories.iterrows():
            metrics = self.evaluate_sequence(row["sequence"], k_values=k_values)
            metrics[user_col] = row[user_col]
            metrics[traj_col] = row[traj_col]
            metrics["sequence_length"] = len(row["sequence"])
            trajectory_results.append(metrics)

        per_trajectory_df = pd.DataFrame(trajectory_results)
        valid_results = per_trajectory_df[per_trajectory_df["n_predictions"] > 0].copy()
        global_results = {}

        for k in k_values:
            accuracy_col = f"top_{k}_accuracy"
            weighted_hits = (
                valid_results[accuracy_col] * valid_results["n_predictions"]
            ).sum()
            total_predictions = valid_results["n_predictions"].sum()
            global_results[accuracy_col] = (
                float(weighted_hits / total_predictions)
                if total_predictions > 0
                else np.nan
            )

        global_results["n_test_trajectories"] = len(valid_results)
        global_results["n_test_predictions"] = int(valid_results["n_predictions"].sum())
        global_results["n_test_users"] = int(valid_results[user_col].nunique())

        return global_results, per_trajectory_df
