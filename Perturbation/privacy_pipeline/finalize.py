"""Build the final output of a perturbation experiment from the completed iterations on disk."""

import os

from Perturbation.privacy_pipeline.pipeline import (
    find_last_complete_iteration,
    read_iteration_results,
)
from Utils.geo import GeoDecoder
from Utils.trajectory_parser import finalize_perturbed_df


def finalize_experiment(output_dir, final_dir, exp_name, train_df, artifacts):
    """Write train_<exp_name>.csv and train_<exp_name>_latlon.csv to final_dir.

    Uses the last completed iteration. train_df is the original training set (with
    timestamps). Returns the final DataFrame, or None if no iteration is complete.
    """
    last_complete_iter = find_last_complete_iteration(output_dir)
    if last_complete_iter == 0:
        print(
            f"No completed iterations found under {output_dir} - nothing to finalize yet."
        )
        return None

    print(f"Reading results of iteration {last_complete_iter}...")
    iteration_results = read_iteration_results(output_dir, last_complete_iter)
    train_df_final = iteration_results[f"iter_{last_complete_iter}"]["train_perturbed"]

    # Vocab indices -> geohashes, with the original timestamps
    train_df_final = finalize_perturbed_df(
        train_df_final, train_df, artifacts["index_to_key"]
    )
    train_df_final_latlon = GeoDecoder().trajectory_to_latlon_df(train_df_final)

    os.makedirs(final_dir, exist_ok=True)
    train_df_final.to_csv(os.path.join(final_dir, f"train_{exp_name}.csv"), index=False)
    train_df_final_latlon.to_csv(
        os.path.join(final_dir, f"train_{exp_name}_latlon.csv"), index=False
    )

    print(
        f"Finalized output for {exp_name} saved to {final_dir} "
        f"(iteration {last_complete_iter})."
    )
    return train_df_final
