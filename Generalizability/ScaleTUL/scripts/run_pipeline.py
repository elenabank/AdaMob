import torch
import pandas as pd
from Utils.trajectory_parser import parse_data_for_training
from Generalizability.ScaleTUL.privacy_pipeline.pipeline import run

# Defaults = the original ScaleTUL defaults (main.py argparse) unless noted.
CONFIG = {
    "debug": False,               # If True, runs a quick test with only a few rows. Set to False for full run.
    "num_epochs": 100,            # 100 max epochs per stage (both stages use early stopping)
    "batch_size": 512,
    "lr": 1e-3,                   # stage 1; stage 2 uses lr / 2 (as in the original)
    "temperature": 0.1,           # SupCon temperature; also used for softmax(similarity / T) in our metrics
    "embed_size": 512,
    "mask_ratio": 0.9,            # share of points removed for the contrastive second view
    "seed": 1, #2024,             # changed the seed from the original ScaleTUL, since 2024 was a bad initialsiation on Foursquare and training collapsed
    "stage1_patience": 6,         # early stopping on validation contrastive loss
    "stage2_patience": 5,         # early stopping on validation acc@1
    # --- our additions ---
    "embedding_mode": "learned",  # "learned" (original) or "pretrained" (our frozen word2vec embeddings)
    "val_fraction": 0.2,          # per-user validation share of the training trajectories; 0 = no validation
    "augment": True,              # original weekly / two-weekly merging of training trajectories, without exact copies
    "num_workers": 4,
    "prob_threshold": 1e-3,       # sparse storage in train_per_trajectory_predictions.csv
}

# Output folder / summary name, so learned and pretrained runs don't overwrite each other.
MODEL_NAME = "scaletul" if CONFIG["embedding_mode"] == "learned" else "scaletul_pretrained"


def run_scaletul(dataset, raw_data_dir, perturbed_data_dir, output_dir, test_df, artifacts, user_ids=None):
    """
    Same signature as run_tuler. Differences:
    - ScaleTUL needs the timestamps, so the train data is taken from the FIRST
      return value of parse_data_for_training (with timestamps).
    - The run_all_models_* scripts pass a test_df without timestamps. To keep
      their interface unchanged, the timestamped test.csv is loaded here and
      restricted to exactly the rows of the passed test_df (via row_id, which
      parse_data_for_training assigns and the callers' filtering keeps).
    """

    print(f" Running ScaleTUL ({CONFIG['embedding_mode']} embeddings) on {dataset}")

    if dataset == "orig":
        train_path = f"{raw_data_dir}/train.csv"
    else:
        train_path = f"{perturbed_data_dir}/train_{dataset}.csv"

    print(f"Train_path: {train_path}")
    train_df, _ = parse_data_for_training(train_path, artifacts)

    if user_ids is not None:
        train_df = train_df[train_df["user_id"].isin(user_ids)].reset_index(drop=True)

    test_df_ts, _ = parse_data_for_training(f"{raw_data_dir}/test.csv", artifacts)
    if "row_id" in test_df.columns:
        test_df_ts = test_df_ts[test_df_ts["row_id"].isin(test_df["row_id"])].reset_index(drop=True)
    elif user_ids is not None:
        test_df_ts = test_df_ts[test_df_ts["user_id"].isin(user_ids)].reset_index(drop=True)

    result = run(train_df, test_df_ts, CONFIG, artifacts)

    torch.save(result["model"], output_dir / "model.pt")

    pd.DataFrame(result["epoch_results"]).to_csv(
        output_dir / "epoch_results.csv", index=False
    )

    result["train_predictions"].to_csv(
        output_dir / "train_per_trajectory_predictions.csv", index=False
    )

    # Same columns as the other models so the combined summary lines up.
    metrics = result["metrics"]
    pd.DataFrame([{
        "model": MODEL_NAME,
        "acc@1": metrics["acc@1"],
        "acc@3": metrics["acc@3"],
        "acc@5": metrics["acc@5"],
        "acc@10": metrics["acc@10"],
        "acc@20": metrics["acc@20"],
        "entropy_mean": metrics["entropy_mean"],
        "entropy_std": metrics["entropy_std"],
    }]).to_csv(output_dir / "summary.csv", index=False)

    # Validation metrics of the selected stage-2 epoch (empty if val_fraction=0).
    if result["val_metrics"]:
        pd.DataFrame([{"model": MODEL_NAME, **result["val_metrics"]}]).to_csv(
            output_dir / "val_summary.csv", index=False
        )

    print(f"Saved results in {output_dir}")
