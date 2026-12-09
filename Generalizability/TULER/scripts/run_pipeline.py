import pandas as pd
import torch

from Generalizability.TULER.privacy_pipeline.pipeline import run
from Utils.trajectory_parser import parse_data_for_training

CONFIG = {
    "debug": False,  # If True, runs a quick test with only a few rows. Set to False for full run.
    "hidden_dim": 256,
    "dropout": 0.5,
    "lr": 2e-3,
    "num_epochs": 20,
    "batch_size": 32,
}


def run_tuler(
    dataset,
    raw_data_dir,
    perturbed_data_dir,
    output_dir,
    test_df,
    artifacts,
    user_ids=None,
    num_epochs=None,
):
    """Train TULER on train_<dataset>.csv; num_epochs overrides CONFIG (e.g. for quick tests)."""
    config = CONFIG if num_epochs is None else {**CONFIG, "num_epochs": num_epochs}
    print(f" Running TULER on {dataset} ({config['num_epochs']} epochs)")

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

    result = run(train_df_no_timestamp, test_df, config, artifacts)

    torch.save(result["model"], output_dir / "model.pt")

    pd.DataFrame(result["epoch_results"]).to_csv(
        output_dir / "epoch_results.csv", index=False
    )

    result["train_predictions"].to_csv(
        output_dir / "train_per_trajectory_predictions.csv", index=False
    )

    metrics = result["metrics"]
    pd.DataFrame(
        [
            {
                "model": "tuler",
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
