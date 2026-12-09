import math
import multiprocessing as mp
import os
import random

import pandas as pd
import torch
from tqdm import tqdm

from Perturbation.privacy_pipeline.model import TULER
from Perturbation.privacy_pipeline.tuler_scorer import TulerScorer

from .beam_search import beam_search_trajectory_perturbation
from .nodes import build_perturbation_stages
from .random_replacement import random_replacement_trajectory_perturbation
from .results import PerturbationResult


def available_cpu_count():
    """CPU cores this process may use (respects cgroup/cpuset limits where available)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _perturb_single_row(
    row_id,
    traj_id,
    original_traj,
    true_user,
    orig_user_id,
    anon_set_id,
    scorer,
    geohash_neighbors,
    config: dict,
    index_to_key: dict,
    key_to_index: dict,
    anon_user_ids,
    anon_trajectories,
) -> tuple[PerturbationResult, str | None]:
    """Perturb one trajectory with config["perturbation_variant"] ("beam_search" or "random").

    Returns (result, error message or None); errors are returned so worker processes can report them.
    """
    try:
        H_max = math.log(len(anon_user_ids))
        H_target = config.get("entropy_target_frac", 0.8) * H_max
        max_depth = config.get("max_depth", 10)
        variant = config.get("perturbation_variant", "beam_search")

        if variant == "beam_search":
            best_node, root = beam_search_trajectory_perturbation(
                scorer=scorer,
                original_traj=original_traj,
                anon_user_ids=anon_user_ids,
                anon_trajectories=anon_trajectories,
                neighbors=geohash_neighbors,
                H_target=H_target,
                beam_width=config["beam_width"],
                max_depth=max_depth,
                max_candidates_per_loc=config["max_candidates_per_loc"],
                alpha=config.get("alpha", 1.0),
                padding_token=config.get("padding_token", "__PAD__"),
                index_to_key=index_to_key,
                key_to_index=key_to_index,
            )
        elif variant == "random":
            best_node, root = random_replacement_trajectory_perturbation(
                scorer=scorer,
                original_traj=original_traj,
                anon_user_ids=anon_user_ids,
                anon_trajectories=anon_trajectories,
                H_target=H_target,
                max_depth=max_depth,
                padding_token=config.get("padding_token", "__PAD__"),
                index_to_key=index_to_key,
                key_to_index=key_to_index,
                # Seeded per row and current trajectory: reproducible across runs and worker
                # processes, but different in every iteration since the trajectory changes.
                rng=random.Random(f"{row_id}:{original_traj}"),
            )
        else:
            raise ValueError(f"Unknown config['perturbation_variant']: {variant!r}")

        perturbed_traj = best_node.trajectory

        H_orig = root.entropy
        H_pert = best_node.entropy
        orig_probs = root.probs
        pert_probs = best_node.probs

        success = H_pert >= H_target
        stages = build_perturbation_stages(best_node, index_to_key)

        result = PerturbationResult(
            row_id=row_id,
            traj_id=traj_id,
            user_id=true_user,
            orig_user_id=orig_user_id,
            anon_set_id=anon_set_id,
            original_traj=original_traj,
            perturbed_traj=perturbed_traj,
            H_orig=round(H_orig, 4),
            H_pert=round(H_pert, 4),
            success=success,
            orig_probs=orig_probs,
            pert_probs=pert_probs,
            stages=stages,
        )
        return result, None

    except Exception as e:
        result = PerturbationResult(
            row_id=row_id,
            traj_id=traj_id,
            user_id=true_user,
            orig_user_id=orig_user_id,
            anon_set_id=anon_set_id,
            original_traj=original_traj,
            perturbed_traj=original_traj,
            H_orig=float("nan"),
            H_pert=float("nan"),
            success=False,
            orig_probs=None,
            pert_probs=None,
        )
        return result, str(e)


def _anon_set_lookup(anon_set_id, true_user, anon_set_data):
    """(anon_user_ids, trajectories of the other users) of a row's anonymity set."""
    user_ids_list, trajectories_list = anon_set_data[anon_set_id]
    anon_user_ids = list(set(user_ids_list))
    anon_trajectories = [
        t for t, u in zip(trajectories_list, user_ids_list) if u != true_user
    ]
    return anon_user_ids, anon_trajectories


# ---------------------------------------------------------------------------
# Multiprocessing: each worker rebuilds the TULER model once at startup and
# then perturbs one trajectory per task.
# ---------------------------------------------------------------------------

_worker_state = {}


def _tuler_spec_for_worker(model):
    """CPU (model_kwargs, state_dict) of the model, so a worker process can rebuild it."""
    model_kwargs = {
        "input_dim": model.lstm.input_size,
        "hidden_dim": model.lstm.hidden_size,
        "n_classes": model.fc.out_features,
        "dropout": model.dropout.p,
    }
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    return model_kwargs, state_dict


def _init_worker(
    model_kwargs,
    state_dict,
    embedding_layer,
    config,
    geohash_neighbors,
    index_to_key,
    key_to_index,
    anon_set_data,
    device_queue,
):
    # Parallelism is across processes, so each worker uses a single thread.
    torch.set_num_threads(1)
    # One device per worker (GPUs round-robin, or CPU).
    device = device_queue.get()

    model = TULER(**model_kwargs)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    _worker_state["scorer"] = TulerScorer(
        model, {"embedding_layer": embedding_layer, "device": device}
    )
    _worker_state["config"] = config
    _worker_state["geohash_neighbors"] = geohash_neighbors
    _worker_state["index_to_key"] = index_to_key
    _worker_state["key_to_index"] = key_to_index
    _worker_state["anon_set_data"] = anon_set_data


def _worker_task(task):
    row_id, traj_id, original_traj, true_user, orig_user_id, anon_set_id = task
    anon_user_ids, anon_trajectories = _anon_set_lookup(
        anon_set_id, true_user, _worker_state["anon_set_data"]
    )
    return _perturb_single_row(
        row_id,
        traj_id,
        original_traj,
        true_user,
        orig_user_id,
        anon_set_id,
        _worker_state["scorer"],
        _worker_state["geohash_neighbors"],
        _worker_state["config"],
        _worker_state["index_to_key"],
        _worker_state["key_to_index"],
        anon_user_ids,
        anon_trajectories,
    )


class BeamSearchPerturber:
    """Perturbs the selected trajectories with beam search or the random baseline (config["perturbation_variant"])."""

    def name(self) -> str:
        return "beam_search"

    def perturb(
        self,
        train_df,
        scorer,
        geohash_neighbors,
        config: dict,
        index_to_key: dict,
        key_to_index: dict,
    ) -> tuple[pd.DataFrame, list[PerturbationResult]]:

        train_df = train_df.copy()
        # Index by row_id so results can be written back to the right rows.
        train_df = train_df.set_index("row_id", drop=False)

        to_perturb_mask = train_df["to_perturb"] == 1
        train_df_to_perturb = train_df[to_perturb_mask].copy()
        train_df_to_perturb["traj_length"] = train_df_to_perturb["trajectory"].apply(
            len
        )
        train_df_to_perturb = train_df_to_perturb.sort_values(
            by="traj_length", ascending=True
        ).reset_index(drop=True)

        anon_groups = train_df.groupby("anonymity_set_id")

        num_workers = config.get("perturbation_workers", 1)
        # No more workers than usable cores or trajectories to perturb.
        num_workers = (
            min(num_workers, available_cpu_count(), len(train_df_to_perturb))
            if num_workers
            else 1
        )

        if len(train_df_to_perturb) == 0:
            results = []
        elif num_workers <= 1:
            results = self._perturb_sequential(
                train_df_to_perturb,
                anon_groups,
                scorer,
                geohash_neighbors,
                config,
                index_to_key,
                key_to_index,
            )
        else:
            results = self._perturb_parallel(
                train_df_to_perturb,
                train_df,
                scorer,
                geohash_neighbors,
                config,
                index_to_key,
                key_to_index,
                num_workers,
            )

        for result in results:
            train_df.at[result.row_id, "trajectory"] = result.perturbed_traj

        return train_df, results

    def _perturb_sequential(
        self,
        train_df_to_perturb,
        anon_groups,
        scorer,
        geohash_neighbors,
        config,
        index_to_key,
        key_to_index,
    ):
        results: list[PerturbationResult] = []

        variant = config.get("perturbation_variant", "beam_search")
        for _, row in tqdm(
            train_df_to_perturb.iterrows(),
            total=len(train_df_to_perturb),
            desc=f"Perturbation ({variant})",
        ):
            row_id = row["row_id"]
            traj_id = row["traj_id"]
            original_traj = row["trajectory"]
            true_user = row["user_id"]
            orig_user_id = row["orig_user_id"]
            anon_set_id = row["anonymity_set_id"]

            anon_df = anon_groups.get_group(anon_set_id)
            anon_user_ids = anon_df["user_id"].unique().tolist()
            anon_trajectories = anon_df[anon_df["user_id"] != true_user][
                "trajectory"
            ].tolist()

            result, error = _perturb_single_row(
                row_id,
                traj_id,
                original_traj,
                true_user,
                orig_user_id,
                anon_set_id,
                scorer,
                geohash_neighbors,
                config,
                index_to_key,
                key_to_index,
                anon_user_ids,
                anon_trajectories,
            )
            if error is not None:
                tqdm.write(f"Perturbation ({variant}) failed for row {row_id}: {error}")

            results.append(result)

        return results

    def _perturb_parallel(
        self,
        train_df_to_perturb,
        train_df,
        scorer,
        geohash_neighbors,
        config,
        index_to_key,
        key_to_index,
        num_workers,
    ):
        # Per anonymity set: (user_ids, trajectories), sent to every worker once.
        anon_set_data = {
            anon_set_id: (group["user_id"].tolist(), group["trajectory"].tolist())
            for anon_set_id, group in train_df.groupby("anonymity_set_id")
        }

        model_kwargs, state_dict = _tuler_spec_for_worker(scorer.model)

        # The embedding layer stays on the CPU, so it can be passed to workers as is.
        embedding_layer_cpu = scorer.artifacts["embedding_layer"]

        tasks = [
            (
                row["row_id"],
                row["traj_id"],
                row["trajectory"],
                row["user_id"],
                row["orig_user_id"],
                row["anonymity_set_id"],
            )
            for _, row in train_df_to_perturb.iterrows()
        ]

        # "spawn" instead of "fork": forking a process that already uses CUDA can hang.
        ctx = mp.get_context("spawn")

        # One GPU per worker (round-robin over visible GPUs), or CPU if there is none.
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            devices = [f"cuda:{i % num_gpus}" for i in range(num_workers)]
        else:
            devices = ["cpu"] * num_workers

        device_queue = ctx.Queue()
        for d in devices:
            device_queue.put(d)

        results: list[PerturbationResult] = []
        with ctx.Pool(
            processes=num_workers,
            initializer=_init_worker,
            initargs=(
                model_kwargs,
                state_dict,
                embedding_layer_cpu,
                config,
                geohash_neighbors,
                index_to_key,
                key_to_index,
                anon_set_data,
                device_queue,
            ),
        ) as pool:
            for result, error in tqdm(
                pool.imap_unordered(_worker_task, tasks, chunksize=1),
                total=len(tasks),
                desc=f"Perturbation ({config.get('perturbation_variant', 'beam_search')}, {num_workers} workers)",
            ):
                if error is not None:
                    tqdm.write(f"Perturbation failed for row {result.row_id}: {error}")
                results.append(result)

        return results
