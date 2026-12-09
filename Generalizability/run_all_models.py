"""Re-identification with LDA, S2TUL, TULER and ScaleTUL on perturbed training sets.

    python -m Generalizability.run_all_models --dataset Foursquare_NYC \
        --experiments orig adamob_baseline GI200

Each experiment name X reads Data/<dataset>/perturbed/train_X.csv ("orig": raw/train.csv).
ScaleTUL is skipped without a CUDA GPU or without mamba-ssm. --epochs overrides the 20 training epochs of
S2TUL and TULER (test.sh uses 1 for a quick CPU run).
"""

import importlib.util
import os

import pandas as pd
import torch

from Generalizability.LDA.scripts.run_pipeline import run_lda
from Generalizability.S2TUL.scripts.run_pipeline import run_s2tul
from Generalizability.ScaleTUL.scripts.run_pipeline import MODEL_NAME as SCALETUL_NAME
from Generalizability.ScaleTUL.scripts.run_pipeline import run_scaletul
from Generalizability.TULER.scripts.run_pipeline import run_tuler
from Utils.artifacts import load_artifacts_for_dataset
from Utils.cli import parse_args, setup_dirs
from Utils.trajectory_parser import parse_data_for_training

args = parse_args("Re-identification models on perturbed training sets")
EXPERIMENTS = args.experiments or ["adamob_baseline"]
dirs = setup_dirs(args.dataset)
DATA_DIR = dirs["data_dir"]
RAW_DATA_DIR = DATA_DIR / "raw"
PERTURBED_DATA_DIR = DATA_DIR / "perturbed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
MAPPINGS_DIR = DATA_DIR / "mappings"
MODEL_DIR = DATA_DIR / "models"
OUTPUT_DIR = DATA_DIR / "results" / "re-identification"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Data dir:", DATA_DIR)
device = "cuda" if torch.cuda.is_available() else "cpu"
RUN_SCALETUL = (
    torch.cuda.is_available() and importlib.util.find_spec("mamba_ssm") is not None
)


for dataset in EXPERIMENTS:
    print(f"DATASET: {dataset}")

    artifacts = load_artifacts_for_dataset(
        dataset, EMBEDDINGS_DIR, MAPPINGS_DIR, device
    )

    # Test set encoded with this experiment's artifacts
    _, test_df_no_timestamp = parse_data_for_training(
        RAW_DATA_DIR / "test.csv", artifacts
    )

    dataset_output_dir = OUTPUT_DIR / dataset
    os.makedirs(dataset_output_dir, exist_ok=True)

    # ---- LDA ----

    lda_out = dataset_output_dir / "lda"
    os.makedirs(lda_out, exist_ok=True)

    run_lda(
        dataset,
        RAW_DATA_DIR,
        PERTURBED_DATA_DIR,
        lda_out,
        test_df_no_timestamp,
        artifacts,
    )

    # ---- S2TUL ----

    s2tul_out = dataset_output_dir / "s2tul"
    os.makedirs(s2tul_out, exist_ok=True)

    run_s2tul(
        dataset,
        RAW_DATA_DIR,
        PERTURBED_DATA_DIR,
        s2tul_out,
        test_df_no_timestamp,
        artifacts,
        num_epochs=args.epochs,
    )

    # ---- TULER ----

    tuler_out = dataset_output_dir / "tuler"
    os.makedirs(tuler_out, exist_ok=True)

    run_tuler(
        dataset,
        RAW_DATA_DIR,
        PERTURBED_DATA_DIR,
        tuler_out,
        test_df_no_timestamp,
        artifacts,
        num_epochs=args.epochs,
    )

    # ---- ScaleTUL ----
    # Needs a CUDA GPU + mamba-ssm. Loads the timestamped test.csv itself,
    # restricted to the rows of test_df_no_timestamp.
    summary_dirs = [s2tul_out, lda_out, tuler_out]
    if RUN_SCALETUL:
        scaletul_out = dataset_output_dir / SCALETUL_NAME
        os.makedirs(scaletul_out, exist_ok=True)

        run_scaletul(
            dataset,
            RAW_DATA_DIR,
            PERTURBED_DATA_DIR,
            scaletul_out,
            test_df_no_timestamp,
            artifacts,
        )
        summary_dirs.append(scaletul_out)
    else:
        print("No CUDA GPU or mamba-ssm not installed - skipping ScaleTUL.")

    # ---- Combine summaries ----
    combined = pd.concat(
        [pd.read_csv(d / "summary.csv") for d in summary_dirs], ignore_index=True
    )
    combined.to_csv(dataset_output_dir / "summary.csv", index=False)

    print(f"Combined summary saved → {dataset_output_dir / 'summary.csv'}")
