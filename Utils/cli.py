import argparse
from pathlib import Path


def get_project_root() -> Path:
    """Repository root (the parent of Utils/)."""
    return Path(__file__).resolve().parents[1]


def parse_args(description: str = "Specify high-level dataset") -> argparse.Namespace:
    """Shared command-line arguments of all scripts (--dataset is required)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset",
        required=True,
        help="Sub-directory name under Data/, e.g. 'Geolife_Beijing'",
    )
    parser.add_argument(
        "--experiment",
        required=False,
        help="Experiment name or identifier",
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        required=False,
        help="List of experiment folder names",
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        required=False,
        help="Override the experiment config's max_iterations - handy for a quick test run without editing the script",
    )
    parser.add_argument(
        "--config",
        required=False,
        help="Experiment config: a file name in configs/<Dataset>/ (e.g. adamob_baseline.json) "
        "or a path to a JSON file.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        required=False,
        help="Override the training epochs of S2TUL and TULER (run_all_models only), for quick tests",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute/overwrite outputs that already exist on disk, instead of skipping them.",
    )
    parser.add_argument(
        "--method",
        required=False,
        choices=["gi", "bpucal", "kscale"],
        help="Anonymisation_Baselines method to run: geo-indistinguishability (gi), "
        "BPUCAL (bpucal), or k-scale (kscale). "
        "Only used by Anonymisation_Baselines/scripts/run_pipeline.py.",
    )

    return parser.parse_args()


def resolve_config(dataset: str, config: str) -> Path:
    """A path to an existing file, else configs/<dataset>/<config>[.json]."""
    path = Path(config)
    if path.is_file():
        return path
    name = config if config.endswith(".json") else f"{config}.json"
    path = get_project_root() / "configs" / dataset / name
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {config} (looked in {path.parent})")
    return path


def setup_dirs(dataset: str) -> dict[str, Path]:
    """
    Build the standard directory layout for a dataset.

    Returns a dict with key: data_dir (Data/<dataset>).
    """
    root = get_project_root()
    data_dir = root / "Data" / dataset
    return {"data_dir": data_dir}
