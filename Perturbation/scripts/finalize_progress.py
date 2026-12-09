"""Build the final output of an experiment from the iterations completed so far (e.g. after an interruption).

    python -m Perturbation.scripts.finalize_progress --dataset Foursquare_NYC --experiment adamob_baseline
"""

import torch

from Perturbation.privacy_pipeline.finalize import finalize_experiment
from Utils.artifacts import load_artifacts_for_dataset
from Utils.cli import parse_args, setup_dirs
from Utils.trajectory_parser import (
    parse_train_and_test_data_for_training,
)

args = parse_args("Finalize whatever progress exists so far for an experiment")
if not args.experiment:
    raise ValueError("--experiment is required, e.g. --experiment Baseline_Entropy")

dirs = setup_dirs(args.dataset)
DATA_DIR = dirs["data_dir"]
RAW_DATA_DIR = DATA_DIR / "raw"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
MAPPINGS_DIR = DATA_DIR / "mappings"
FINAL_DIR = DATA_DIR / "perturbed"
output_dir = DATA_DIR / f"results/perturbation/{args.experiment}/"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
artifacts = load_artifacts_for_dataset(
    "orig", EMBEDDINGS_DIR, MAPPINGS_DIR, device=device
)

print("Parsing train and test data ....")
train_df, test_df, train_df_no_timestamp, test_df_no_timestamp = (
    parse_train_and_test_data_for_training(
        train_path=RAW_DATA_DIR / "train.csv",
        test_path=RAW_DATA_DIR / "test.csv",
        artifacts=artifacts,
    )
)

print("Finalizing experiment...")

finalize_experiment(
    output_dir=output_dir,
    final_dir=FINAL_DIR,
    exp_name=args.experiment,
    train_df=train_df,
    artifacts=artifacts,
)
