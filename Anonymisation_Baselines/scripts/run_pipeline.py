"""Run one anonymisation baseline (gi / bpucal / kscale) on one dataset.

    python -m Anonymisation_Baselines.scripts.run_pipeline \
        --dataset Foursquare_NYC --method gi --config gi_200.json

--config (required) is a file name in configs/<dataset>/ or a path.
Writes train_<tag>.csv, train_<tag>_latlon.csv and the Word2Vec embeddings for <tag>.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from Anonymisation_Baselines.bpucal.bpucal import run_bpucal
from Anonymisation_Baselines.geo_indistinguishability.geo_indistinguishability import (
    run_gi,
)
from Anonymisation_Baselines.k_scale.k_scale import run_kscale
from Utils.cli import parse_args, resolve_config, setup_dirs
from Utils.embeddings import run as run_embeddings
from Utils.trajectory_parser import (
    build_daily_geohash_trajectories,
    compute_geohashes,
    load_data,
    remove_timestamps_df,
)

# Line-buffered output, so logs written via nohup show up immediately.
sys.stdout.reconfigure(line_buffering=True)

METHODS = ("gi", "bpucal", "kscale")


def postprocess_perturbed_data(
    df_perturbed_latlon: pd.DataFrame,
    test_df_no_time: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
    tag: str,
) -> None:
    """Lat/lon check-ins -> geohash day trajectories -> CSVs + Word2Vec embeddings."""
    t0 = time.time()
    print(
        f"[postprocess {tag}] starting on {len(df_perturbed_latlon)} perturbed check-ins"
    )

    # Geohash reconstruction + trajectory building
    print(
        f"[postprocess {tag}] re-encoding lat/lon -> geohash (row-wise, can take a while for large datasets)"
    )
    df_perturbed_latlon = compute_geohashes(df_perturbed_latlon)
    print(
        f"[postprocess {tag}] geohash re-encoding done ({time.time() - t0:.1f}s elapsed) - building daily trajectories"
    )
    df_perturbed = build_daily_geohash_trajectories(df_perturbed_latlon)
    print(
        f"[postprocess {tag}] {len(df_perturbed)} daily trajectories built ({time.time() - t0:.1f}s elapsed)"
    )

    # Persist
    df_perturbed.to_csv(output_dir / f"train_{tag}.csv", index=False)
    df_perturbed_latlon.to_csv(output_dir / f"train_{tag}_latlon.csv", index=False)
    print(
        f"[postprocess {tag}] wrote train_{tag}.csv and train_{tag}_latlon.csv to {output_dir}"
    )

    # Embedding on train (no timestamps) + test
    df_no_time = remove_timestamps_df(df_perturbed)
    df_for_embed = pd.concat([df_no_time, test_df_no_time], ignore_index=True)
    print(
        f"[postprocess {tag}] training Word2Vec embeddings on {len(df_for_embed)} trajectories (train+test)"
    )
    run_embeddings(df_for_embed, data_dir, tag)
    print(f"[postprocess {tag}] done, total {time.time() - t0:.1f}s")


def main():
    PIPELINE_START = time.time()

    args = parse_args("Run one Anonymisation_Baselines method against one dataset")
    if args.method not in METHODS:
        raise ValueError(f"--method must be one of {METHODS} (got {args.method!r})")
    if not args.config:
        raise ValueError("--config is required, e.g. --config gi_200.json")

    dirs = setup_dirs(args.dataset)
    DATA_DIR = dirs["data_dir"]
    RAW_DATA_DIR = DATA_DIR / "raw"
    OUTPUT_DIR = DATA_DIR / "perturbed"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    config_path = resolve_config(args.dataset, args.config)
    with open(config_path) as f:
        config = json.load(f)
    tag = config.pop("experiment_name", config_path.stem)
    config.pop("method", None)  # informational only; --method selects the baseline

    print("=" * 70)
    print(f"[pipeline] dataset={args.dataset} method={args.method} tag={tag}")
    print(f"[pipeline] data_dir={DATA_DIR}  output_dir={OUTPUT_DIR}")
    print(f"[pipeline] config={config}  (from {config_path})")
    if torch.cuda.is_available():
        dev_idx = torch.cuda.current_device()
        print(
            f"[pipeline] CUDA available: {torch.cuda.device_count()} device(s), "
            f"using cuda:{dev_idx} ({torch.cuda.get_device_name(dev_idx)}). "
            f"Set CUDA_VISIBLE_DEVICES to pin a specific GPU."
        )
    else:
        print("[pipeline] CUDA not available - running on CPU")
    print("=" * 70)

    print("[pipeline] loading raw train/test data...")
    train_df, test_df, test_df_no_time = load_data(RAW_DATA_DIR)
    print(
        f"[pipeline] loaded train_df={train_df.shape}, test_df={test_df.shape} "
        f"({time.time() - PIPELINE_START:.1f}s elapsed)"
    )

    # Saved up front so it exists even if the run is interrupted.
    pd.DataFrame([config]).to_csv(OUTPUT_DIR / f"{tag}_config.csv", index=False)

    if args.method == "gi":
        print(f"[GI] radius={config['radius']}m")
        df_perturbed = run_gi(train_df, radius=config["radius"])
        postprocess_perturbed_data(
            df_perturbed, test_df_no_time, OUTPUT_DIR, DATA_DIR, tag
        )

    elif args.method == "kscale":
        print(f"[k-scale] k={config['k']}")
        df_perturbed = run_kscale(train_df, k=config["k"])
        postprocess_perturbed_data(
            df_perturbed, test_df_no_time, OUTPUT_DIR, DATA_DIR, tag
        )

    elif args.method == "bpucal":
        # BPUCAL loads its own data and embeddings from Data/<dataset>/ and can
        # share one pretraining pass across several ratios.
        ratios = config["ratios"]
        print(f"[BPUCAL] ratios={ratios}")
        results = run_bpucal(args.dataset, ratios=ratios)
        for ratio, df_perturbed in results.items():
            ratio_tag = tag if len(results) == 1 else f"{tag}_{int(ratio * 100)}"
            print(f"[BPUCAL] postprocessing ratio={ratio}")
            postprocess_perturbed_data(
                df_perturbed, test_df_no_time, OUTPUT_DIR, DATA_DIR, ratio_tag
            )

    print(f"[pipeline] all done, total elapsed {time.time() - PIPELINE_START:.1f}s")


if __name__ == "__main__":
    main()
