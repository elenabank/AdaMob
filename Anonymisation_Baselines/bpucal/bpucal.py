# Anonymisation_Baselines/bpucal/bpucal.py
"""
Top-level orchestration for the BPUCAL baseline (see model.py and trainer.py
for the architecture/training details, and the module docstrings there for
where this implementation deviates from the paper's printed equations).

Unlike the other Anonymisation_Baselines (geo_indistinguishability, k_scale),
which perturb independent (lat, lon) points, BPUCAL perturbs
whole day-trajectories of check-ins and needs a pretrained embedding space
and a TUL model to guide it. It therefore plugs into this repo's existing
per-dataset trajectory/embedding artifacts (Utils/artifacts.py,
Utils/trajectory_parser.py, Data/<dataset>/raw/train.csv + test.csv) rather
than taking a bare lat/lon DataFrame.

Usage (mirrors how scripts/run_pipeline.py dispatches --method bpucal):

    from Anonymisation_Baselines.bpucal.bpucal import run_bpucal

    for ratio, df_perturbed_latlon in run_bpucal("Geolife_Beijing").items():
        postprocess_perturbed_data(df_perturbed_latlon, ..., tag=f"BPUCAL{int(ratio*100)}")
"""

import time

import pandas as pd
import torch

from Anonymisation_Baselines.bpucal.model import Discriminator, PerturbationGenerator
from Anonymisation_Baselines.bpucal.trainer import (
    DEFAULT_CONFIG,
    build_models,
    generate_perturbed_trajectories,
    pretrain_reconstruction,
    pretrain_tuler_guide,
    train_adversarial,
)
from Utils.artifacts import load_artifacts_for_dataset
from Utils.cli import setup_dirs
from Utils.geo_lookup import decode_geohash
from Utils.trajectory_parser import (
    finalize_perturbed_df,
    parse_train_and_test_data_for_training,
)

# Matches the paper's evaluated operating points (Table 1: BPUCAL-10 .. -30,
# i.e. 10%-30% of check-ins perturbed).
DEFAULT_RATIOS = [0.10, 0.15, 0.20, 0.25, 0.30]


def explode_trajectories_to_latlon(df):
    """df: columns user_id, trajectory (list of (geohash, timestamp) tuples),
    plus optional orig_user_id/traj_id (see finalize_perturbed_df) carried
    straight through when present. Returns one row per check-in - the same
    canonical point-level shape geo_indistinguishability/k_scale produce
    (user_id, [orig_user_id, traj_id,] lat, lon, geohash, timestamp)."""
    passthrough_cols = [c for c in ("orig_user_id", "traj_id") if c in df.columns]

    rows = []
    for row in df.itertuples(index=False):
        if not row.trajectory:
            continue
        extra = tuple(getattr(row, c) for c in passthrough_cols)
        for gh, ts in row.trajectory:
            lat, lon = decode_geohash(gh)
            rows.append((row.user_id, *extra, lat, lon, gh, ts))

    columns = ["user_id", *passthrough_cols, "lat", "lon", "geohash", "timestamp"]
    return pd.DataFrame(rows, columns=columns)


def prepare_bpucal(dataset, config=None):
    """Loads artifacts/data and runs the shared pretraining stage (TE + PTG
    reconstruction, then the frozen TULER guide) once, so it can be reused
    across multiple perturbation ratios without repeating the expensive part."""
    config = {**DEFAULT_CONFIG, **(config or {})}

    dirs = setup_dirs(dataset)
    data_dir = dirs["data_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BPUCAL prepare] dataset={dataset} device={device} config={config}")

    t0 = time.time()
    print("[BPUCAL prepare] loading pretrained embeddings/mappings artifacts...")
    artifacts = load_artifacts_for_dataset(
        "orig", data_dir / "embeddings", data_dir / "mappings", device=device
    )
    print(
        f"[BPUCAL prepare] artifacts loaded: vocab_size={len(artifacts['key_to_index'])} "
        f"n_classes={artifacts['n_classes']} embedding_dim={artifacts['embedding_dim']} "
        f"({time.time() - t0:.1f}s elapsed)"
    )

    print(
        "[BPUCAL prepare] parsing train/test trajectories (this involves ast.literal_eval "
        "over every row and can take a minute or two on large datasets)..."
    )
    t1 = time.time()
    train_df, test_df, train_df_no_ts, test_df_no_ts = (
        parse_train_and_test_data_for_training(
            train_path=data_dir / "raw" / "train.csv",
            test_path=data_dir / "raw" / "test.csv",
            artifacts=artifacts,
        )
    )
    print(
        f"[BPUCAL prepare] parsed train={len(train_df)} rows, test={len(test_df)} rows "
        f"({time.time() - t1:.1f}s elapsed)"
    )

    models = build_models(artifacts, config)

    print(
        f"[BPUCAL prepare] pretraining TE+PTG (reconstruction) for {config['pretrain_epochs']} epochs..."
    )
    t2 = time.time()
    pretrain_reconstruction(
        models["te"], models["ptg"], train_df_no_ts, artifacts, config
    )
    print(f"[BPUCAL prepare] TE+PTG pretraining done ({time.time() - t2:.1f}s elapsed)")

    print(
        f"[BPUCAL prepare] pretraining TULER guide for {config['tuler_epochs']} epochs..."
    )
    t3 = time.time()
    pretrain_tuler_guide(
        models["te"], models["tuler"], train_df_no_ts, test_df_no_ts, artifacts, config
    )
    print(f"[BPUCAL prepare] TULER pretraining done ({time.time() - t3:.1f}s elapsed)")

    print(
        f"[BPUCAL prepare] all pretraining done, total {time.time() - t0:.1f}s elapsed"
    )

    return {
        "artifacts": artifacts,
        "config": config,
        "train_df": train_df,
        "train_df_no_ts": train_df_no_ts,
    } | models


def run_bpucal_ratio(state, ratio):
    """Trains a fresh generator/discriminator for `ratio` (the emphasized
    perturbation selector's target changed-check-in fraction feeds directly
    into the adversarial training loop, so G is retrained per ratio - see
    model.py's PerturbationGenerator docstring) and returns the perturbed
    point-level (user_id, lat, lon, timestamp) DataFrame."""
    artifacts, config = state["artifacts"], state["config"]

    generator = PerturbationGenerator(config["hidden_dim"]).to(artifacts["device"])
    discriminator = Discriminator(config["hidden_dim"]).to(artifacts["device"])

    t0 = time.time()
    print(
        f"[BPUCAL] ratio={ratio}: adversarial training of generator/discriminator "
        f"for {config['adv_epochs']} epochs"
    )
    train_adversarial(
        state["te"],
        state["tuler"],
        generator,
        discriminator,
        state["train_df_no_ts"],
        artifacts,
        config,
        ratio,
    )
    print(
        f"[BPUCAL] ratio={ratio}: adversarial training done ({time.time() - t0:.1f}s elapsed)"
    )

    t1 = time.time()
    print(f"[BPUCAL] ratio={ratio}: generating perturbed trajectories")
    perturbed_indices = generate_perturbed_trajectories(
        state["te"],
        state["ptg"],
        generator,
        state["train_df_no_ts"],
        artifacts,
        config,
        ratio,
    )
    print(
        f"[BPUCAL] ratio={ratio}: generated {len(perturbed_indices)} perturbed trajectories "
        f"({time.time() - t1:.1f}s elapsed)"
    )

    out = state["train_df_no_ts"][["row_id", "user_id"]].copy()
    out["trajectory"] = out["row_id"].map(perturbed_indices)

    print(
        f"[BPUCAL] ratio={ratio}: finalizing perturbed DataFrame to real geohashes/timestamps"
    )
    finalized = finalize_perturbed_df(out, state["train_df"], artifacts["index_to_key"])
    result = explode_trajectories_to_latlon(finalized)
    print(
        f"[BPUCAL] ratio={ratio}: done, {len(result)} perturbed check-ins "
        f"(total {time.time() - t0:.1f}s elapsed for this ratio)"
    )
    return result


def run_bpucal(dataset, ratios=None, config=None):
    """Runs BPUCAL end-to-end for `dataset` (a Data/<dataset> sub-directory
    with raw/train.csv, raw/test.csv and pretrained "orig" embeddings/mappings
    already built - see scripts/run_pipeline.py for the rest of the pipeline).

    Returns {ratio: df_perturbed_latlon}.
    """
    ratios = ratios or DEFAULT_RATIOS
    print(f"[BPUCAL] run_bpucal starting: dataset={dataset} ratios={ratios}")
    state = prepare_bpucal(dataset, config)

    results = {}
    for i, ratio in enumerate(ratios, 1):
        print(
            f"[BPUCAL] dataset={dataset} ratio={ratio} ({i}/{len(ratios)}): "
            f"training generator/discriminator"
        )
        results[ratio] = run_bpucal_ratio(state, ratio)
    return results
