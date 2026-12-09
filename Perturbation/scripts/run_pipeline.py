"""Run one AdaMob perturbation experiment.

    python -m Perturbation.scripts.run_pipeline --dataset Foursquare_NYC --config <config.json> [--max_iterations N]

Results go to Data/<Dataset>/results/perturbation/<experiment>/, the final perturbed
training set to Data/<Dataset>/perturbed/.
"""

import json
import os
import random

import numpy as np
import pandas as pd
import torch

from Perturbation.privacy_pipeline.finalize import finalize_experiment
from Perturbation.privacy_pipeline.pipeline import PrivacyPipeline
from Utils.artifacts import load_artifacts_for_dataset
from Utils.cli import parse_args, resolve_config, setup_dirs
from Utils.trajectory_parser import parse_train_and_test_data_for_training


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    set_seed(42)

    args = parse_args("Specify high-level dataset")
    dirs = setup_dirs(args.dataset)

    DATA_DIR = dirs["data_dir"]
    RAW_DATA_DIR = DATA_DIR / "raw"
    EMBEDDINGS_DIR = DATA_DIR / "embeddings"
    MAPPINGS_DIR = DATA_DIR / "mappings"
    MODEL_DIR = DATA_DIR / "models"
    ANONYMITY_SETS_DIR = DATA_DIR / "anonymity_sets"
    FINAL_DIR = DATA_DIR / "perturbed"
    os.makedirs(FINAL_DIR, exist_ok=True)

    print("Data dir:", DATA_DIR)

    embbeddings_suffix = "orig"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = load_artifacts_for_dataset(
        embbeddings_suffix, EMBEDDINGS_DIR, MAPPINGS_DIR, device=device
    )

    # All parameters come from the config; --max_iterations overrides it for quick test runs.
    config_path = resolve_config(
        args.dataset, args.config or "adamob_baseline.json"
    )
    with open(config_path) as f:
        config = json.load(f)

    exp_name = config.pop("experiment_name", config_path.stem)
    if args.max_iterations is not None:
        config["max_iterations"] = args.max_iterations

    print(f"\nRunning experiment: {exp_name} (config: {config_path})")
    output_dir = DATA_DIR / f"results/perturbation/{exp_name}/"
    os.makedirs(output_dir, exist_ok=True)

    pd.DataFrame([config]).to_csv(output_dir / "config.csv", index=False)

    train_df, _, train_df_no_timestamp, test_df_no_timestamp = (
        parse_train_and_test_data_for_training(
            train_path=RAW_DATA_DIR / "train.csv",
            test_path=RAW_DATA_DIR / "test.csv",
            artifacts=artifacts,
        )
    )

    pipeline = PrivacyPipeline(
        train_df=train_df_no_timestamp,
        test_df=test_df_no_timestamp,
        config=config,
        artifacts=artifacts,
        output_dir=output_dir,
        shared_model_dir=MODEL_DIR,
        shared_anonymity_sets_dir=ANONYMITY_SETS_DIR,
    )

    pipeline.run()
    print("Pipeline completed.")

    finalize_experiment(
        output_dir=output_dir,
        final_dir=FINAL_DIR,
        exp_name=exp_name,
        train_df=train_df,
        artifacts=artifacts,
    )
    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
