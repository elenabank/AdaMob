"""Utility metrics (mobility statistics, Markov next-location prediction) of perturbed data.

    python -m Utility_Tests.scripts.run_utility --dataset Foursquare_NYC \
        --experiments adamob_baseline GI200

Each experiment name X reads Data/<dataset>/perturbed/train_X_latlon.csv.
"""

import os

import pandas as pd

from Utility_Tests.utility.main import evaluate_utility
from Utils.cli import parse_args, setup_dirs

args = parse_args(
    "Run the mobility-statistics/Markov utility pipeline (Utility_Tests/utility)"
)
dirs = setup_dirs(args.dataset)
DATA_DIR = dirs["data_dir"]
RAW_DATA_DIR = DATA_DIR / "raw"
PERTURBED_DATA_DIR = DATA_DIR / "perturbed"

EXPERIMENTS = args.experiments or ["adamob_baseline"]

OUTPUT_DIR = DATA_DIR / "results" / "utility_outputs_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

original_train_df = pd.read_csv(RAW_DATA_DIR / "train_orig_latlon.csv")
original_test_df = pd.read_csv(RAW_DATA_DIR / "test_orig_latlon.csv")

for dataset in EXPERIMENTS:
    perturbed_path = PERTURBED_DATA_DIR / f"train_{dataset}_latlon.csv"
    if not perturbed_path.exists():
        if dataset == "orig":
            perturbed_path = RAW_DATA_DIR / "train_orig_latlon.csv"
        else:
            print(f"Skipping {dataset}: {perturbed_path} not found")
            continue

    print(f"Running utility evaluation for dataset: {dataset}")
    anonymized_train_df = pd.read_csv(perturbed_path)

    evaluate_utility(
        original_dataset_df=original_train_df,
        anonymized_dataset_df=anonymized_train_df,
        original_test_df=original_test_df,
        output_dir=OUTPUT_DIR / dataset,
        latitude_col="lat",
        longitude_col="lon",
    )
