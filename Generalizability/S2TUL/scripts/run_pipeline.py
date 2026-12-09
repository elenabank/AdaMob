import pandas as pd
import torch

from Generalizability.S2TUL.privacy_pipeline.pipeline import run
from Utils.trajectory_parser import parse_data_for_training

CONFIG = {
    "debug": False,  # If True, runs a quick test with only a few rows. Set to False for full run.
    "hidden_dim": 128,
    "dropout": 0.3,
    "lr": 1e-3,
    "num_epochs": 20,
    "batch_size": 64,
}


import random


def estimate_edge_density(trajectories, num_samples=10000):
    trajectory_sets = [set(t) for t in trajectories]
    n = len(trajectories)

    overlap_counts = []

    for _ in range(num_samples):
        i = random.randint(0, n - 1)
        j = random.randint(0, n - 1)
        if i == j:
            continue
        overlap = len(trajectory_sets[i] & trajectory_sets[j])
        overlap_counts.append(overlap)

    connected = sum(1 for o in overlap_counts if o > 0)
    edge_rate = connected / num_samples
    estimated_edges = edge_rate * (n * (n - 1) / 2)

    print(f"Samples: {num_samples} random pairs")
    print(f"  Edge rate (overlap > 0): {edge_rate:.1%}")
    print(f"  Estimated total edges: {estimated_edges:.2e}")
    print(f"  Graph density: {edge_rate:.1%}")
    print(
        f"  Mean overlap (all pairs): {sum(overlap_counts) / len(overlap_counts):.2f}"
    )
    print(
        f"  Mean overlap (connected only): {sum(o for o in overlap_counts if o > 0) / max(connected, 1):.2f}"
    )
    print(f"  Max overlap in sample: {max(overlap_counts)}")


def run_s2tul(
    dataset,
    raw_data_dir,
    perturbed_data_dir,
    output_dir,
    test_df,
    artifacts,
    user_ids=None,
    num_epochs=None,
):
    """Train S2TUL on train_<dataset>.csv; num_epochs overrides CONFIG (e.g. for quick tests)."""
    config = CONFIG if num_epochs is None else {**CONFIG, "num_epochs": num_epochs}
    print(f" Running S2TUL on {dataset} ({config['num_epochs']} epochs)")

    if dataset == "orig":
        train_path = f"{raw_data_dir}/train.csv"
    else:
        train_path = f"{perturbed_data_dir}/train_{dataset}.csv"

    print(f"Train_path: {train_path}")
    _, train_df_no_timestamp = parse_data_for_training(train_path, artifacts)

    if user_ids is not None:
        train_df_no_timestamp = train_df_no_timestamp[
            train_df_no_timestamp["user_id"].isin(user_ids)
        ].reset_index(drop=True)

    print(f"Num trajectories: {len(train_df_no_timestamp)}")
    print(
        f"Avg trajectory length: {sum(len(t) for t in train_df_no_timestamp['trajectory']) / len(train_df_no_timestamp):.1f}"
    )
    print(
        f"Num unique locations: {len(set(loc for traj in train_df_no_timestamp['trajectory'] for loc in traj))}"
    )

    estimate_edge_density(train_df_no_timestamp["trajectory"], num_samples=10000)

    train_df_no_timestamp["len"] = train_df_no_timestamp["trajectory"].apply(len)
    print("Num empty:", (train_df_no_timestamp["len"] == 0).sum())
    result = run(train_df_no_timestamp, test_df, config, artifacts)

    torch.save(result["model"], output_dir / "model.pt")

    pd.DataFrame(result["epoch_results"]).to_csv(
        output_dir / "epoch_results.csv", index=False
    )
    metrics = result["metrics"]
    pd.DataFrame(
        [
            {
                "model": "s2tul",
                "acc@1": metrics["acc@1"],
                "acc@3": metrics["acc@3"],
                "acc@5": metrics["acc@5"],
                "acc@10": metrics["acc@10"],
                "acc@20": metrics["acc@20"],
                "entropy_mean": metrics["entropy_mean"],
                "entropy_std": metrics["entropy_std"],
            }
        ]
    ).to_csv(output_dir / "summary.csv", index=False)

    print(f"Saved results in {output_dir}")
