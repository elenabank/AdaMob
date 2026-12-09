import os
import shutil
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from Perturbation.privacy_pipeline.evaluate_privacy import (
    evaluate_privacy,
    evaluate_test_privacy_all_users,
)
from Perturbation.privacy_pipeline.model import TULER
from Perturbation.privacy_pipeline.perturbation.perturber import BeamSearchPerturber
from Perturbation.privacy_pipeline.trainer import train_model
from Perturbation.privacy_pipeline.trajectory_selector import (
    mark_trajectories_by_entropy,
    mark_trajectories_randomly,
)
from Perturbation.privacy_pipeline.tuler_scorer import TulerScorer
from Utils.trajectory_parser import parse_trajectory

# Written last into an iteration's folder; marks the iteration as complete.
ITERATION_DONE_MARKER = "ITERATION_COMPLETE"


def iter_dir(output_dir, iteration_1indexed):
    return os.path.join(output_dir, f"iter_{iteration_1indexed}")


def find_last_complete_iteration(output_dir):
    """Highest completed iteration (1-indexed) under output_dir, or 0."""
    last = 0
    n = 1
    while os.path.exists(os.path.join(iter_dir(output_dir, n), ITERATION_DONE_MARKER)):
        last = n
        n += 1
    return last


def read_iteration_results(output_dir, last_iter):
    """Read train_perturbed.csv and privacy_per_anonymity_set.csv of iterations 1..last_iter."""
    iteration_results = {}
    for n in range(1, last_iter + 1):
        print(f"Checking results for iteration {n}")
        this_iter_dir = iter_dir(output_dir, n)

        train_perturbed = pd.read_csv(
            os.path.join(this_iter_dir, "train_perturbed.csv")
        )
        train_perturbed["trajectory"] = train_perturbed["trajectory"].apply(
            parse_trajectory
        )

        privacy_per_anonymity_set = pd.read_csv(
            os.path.join(this_iter_dir, "privacy_per_anonymity_set.csv")
        ).to_dict("records")

        iteration_results[f"iter_{n}"] = {
            "train_perturbed": train_perturbed,
            "privacy_per_anonymity_set": privacy_per_anonymity_set,
        }
    return iteration_results


class PrivacyPipeline:
    def __init__(
        self,
        train_df,
        test_df,
        config,
        artifacts,
        output_dir="output",
        shared_model_dir=None,
        shared_anonymity_sets_dir=None,
    ):
        """
        Args:
            train_df: original training DataFrame
            test_df: original test DataFrame
            config: experiment config (see the JSON files in configs/). With "resume"
                (default True), run() continues after the last completed iteration.
            artifacts: loaded by Utils.artifacts
            output_dir: folder for the per-iteration results
            shared_model_dir: cache for the iteration-1 model (e.g. Data/<Dataset>/models).
                Iteration 1 trains on unperturbed data, so the model is the same for all
                experiments and is trained only once.
            shared_anonymity_sets_dir: cache for the initial anonymity sets, one per
                anonymity_set_size (e.g. Data/<Dataset>/anonymity_sets). Reusing them also
                keeps the sets identical across experiments despite GPU nondeterminism.
        """
        self.train_df = train_df
        self.test_df = test_df
        self.config = config
        self.artifacts = artifacts
        self.anonymity_results = None  # {user_id: anonymity_set_id}, built in iteration 1
        self.output_dir = output_dir
        self.shared_model_dir = shared_model_dir
        self.shared_anonymity_sets_dir = shared_anonymity_sets_dir
        # Sets that passed once are never selected for perturbation again, even if they fail later.
        self.anonymity_set_passed = set()

        os.makedirs(self.output_dir, exist_ok=True)

    def select_trajectories(
        self,
        scorer,
        row_ids_train,
        traj_ids_train,
        orig_user_ids_train,
        user_ids_train,
        trajectories_train,
        anonymity_set_passed,
    ):
        """Select trajectories to perturb based on config["selection_strategy"]."""
        if self.config["selection_strategy"] == "entropy":
            print("Selecting trajectories based on entropy over anonymity set...")
            return mark_trajectories_by_entropy(
                trajectories=trajectories_train,
                row_ids=row_ids_train,
                traj_ids=traj_ids_train,
                orig_user_ids=orig_user_ids_train,
                user_ids=user_ids_train,
                user_to_cluster=self.anonymity_results,
                scorer=scorer,
                anonymity_set_passed=anonymity_set_passed,
                k_percent=self.config.get("k_percent", 10),
                H_target_frac=self.config.get("entropy_target_frac", 0.8),
            )
        if self.config["selection_strategy"] == "random":
            print("Selecting trajectories randomly...")
            return mark_trajectories_randomly(
                trajectories=trajectories_train,
                row_ids=row_ids_train,
                traj_ids=traj_ids_train,
                orig_user_ids=orig_user_ids_train,
                user_ids=user_ids_train,
                user_to_cluster=self.anonymity_results,
                anonymity_set_passed=anonymity_set_passed,
                k_percent=self.config.get("k_percent", 10),
            )
        raise ValueError(f"Unknown selection strategy: {self.config['selection_strategy']}")

    def build_anonymity_sets(self, embeddings, user_ids, k=7, save_path=None):
        """Cluster trajectory embeddings with KMeans and assign each user to their majority cluster.

        Users alone in a cluster move to their next most common cluster. The saved
        assignment_confidence is the share of a user's trajectories in their final cluster.
        """

        user_ids = np.array(user_ids)
        K = np.unique(user_ids).size // k

        print(
            f"[build_anonymity_sets] {len(user_ids)} trajectories from {np.unique(user_ids).size} unique users"
        )
        print(
            f"[build_anonymity_sets] Target anonymity set size k={k} -> K={K} clusters"
        )

        print(f"[build_anonymity_sets] Running KMeans (n_clusters={K})...")
        kmeans = KMeans(n_clusters=K, random_state=42)
        trajectory_clusters = kmeans.fit_predict(embeddings)
        print(
            f"[build_anonymity_sets] KMeans done. Cluster sizes (trajectories): "
            f"{dict(sorted(Counter(trajectory_clusters).items()))}"
        )

        user_cluster_counts = defaultdict(Counter)
        for c, u in zip(trajectory_clusters, user_ids):
            user_cluster_counts[u][c] += 1

        user_total_trajectories = {
            u: sum(counter.values()) for u, counter in user_cluster_counts.items()
        }
        user_to_cluster = {
            u: counter.most_common(1)[0][0]
            for u, counter in user_cluster_counts.items()
        }

        print(
            f"[build_anonymity_sets] Initial majority-vote assignment done for {len(user_to_cluster)} users"
        )

        reassignment_log = []

        max_iterations = 10
        for iteration in range(max_iterations):
            cluster_population = Counter(user_to_cluster.values())
            lone_users = [
                u for u, c in user_to_cluster.items() if cluster_population[c] == 1
            ]

            print(
                f"[iteration {iteration}] {len(cluster_population)} occupied clusters, "
                f"{len(lone_users)} lone user(s)"
            )

            if not lone_users:
                print(f"[iteration {iteration}] No lone users left. Stopping.")
                break

            print(f"[iteration {iteration}] Lone users: {lone_users}")

            for u in lone_users:
                original_cluster = user_to_cluster[u]
                candidates = user_cluster_counts[u].most_common()
                reassigned = False
                for cluster, count in candidates[1:]:
                    if cluster_population[cluster] > 1 or cluster != user_to_cluster[u]:
                        user_to_cluster[u] = cluster
                        reassigned = True
                        print(
                            f"  -> User {u}: cluster {original_cluster} -> {cluster} "
                            f"(second most common, {count} trajectories there)"
                        )
                        reassignment_log.append(
                            {
                                "user_id": u,
                                "iteration": iteration,
                                "original_cluster": original_cluster,
                                "new_cluster": cluster,
                                "method": "second_most_common",
                                "was_natural_cluster": cluster
                                in user_cluster_counts[u],
                            }
                        )
                        break
                if not reassigned:
                    best_cluster = cluster_population.most_common()
                    for cluster, count in best_cluster:
                        if cluster != user_to_cluster[u]:
                            user_to_cluster[u] = cluster
                            print(
                                f"  -> User {u}: cluster {original_cluster} -> {cluster} "
                                f"(FALLBACK, most populous cluster, 0 natural trajectories there)"
                            )
                            reassignment_log.append(
                                {
                                    "user_id": u,
                                    "iteration": iteration,
                                    "original_cluster": original_cluster,
                                    "new_cluster": cluster,
                                    "method": "fallback_most_populous",
                                    "was_natural_cluster": cluster
                                    in user_cluster_counts[u],
                                }
                            )
                            break
        else:
            print(
                f"[build_anonymity_sets] WARNING: reached max_iterations={max_iterations} "
                f"without fully resolving lone users"
            )

        print(
            f"[build_anonymity_sets] Total reassignment events: {len(reassignment_log)}"
        )

        user_assignment_confidence = {
            u: user_cluster_counts[u].get(user_to_cluster[u], 0)
            / user_total_trajectories[u]
            for u in user_to_cluster
        }

        n_zero_confidence = sum(
            1 for v in user_assignment_confidence.values() if v == 0.0
        )
        print(
            f"[build_anonymity_sets] {n_zero_confidence} users have assignment_confidence == 0.0"
        )
        print(
            f"[build_anonymity_sets] Mean confidence: {np.mean(list(user_assignment_confidence.values())):.3f}"
        )

        if save_path:
            df = pd.DataFrame(
                [
                    (u, user_to_cluster[u], user_assignment_confidence[u])
                    for u in user_to_cluster
                ],
                columns=["user_id", "anonymity_set_id", "assignment_confidence"],
            )
            df = df.sort_values(["anonymity_set_id"])
            df.to_csv(save_path / "user_to_anonymity_set.csv", index=False)
            print(
                f"[build_anonymity_sets] Saved user_to_anonymity_set.csv ({len(df)} rows) at: {save_path}"
            )

            reassignment_df = pd.DataFrame(reassignment_log)
            reassignment_df.to_csv(save_path / "reassignment_log.csv", index=False)
            print(
                f"[build_anonymity_sets] Saved reassignment_log.csv ({len(reassignment_df)} rows) at: {save_path}"
            )

        print("[build_anonymity_sets] Done.")

        return {"kmeans": kmeans, "user_to_cluster": user_to_cluster}

    def build_anonymity_sets_random(self, user_ids, k=7, save_path=None):
        """
        Randomly assign users to anonymity sets of size k.
        """
        user_ids = np.array(user_ids)
        unique_users = np.unique(user_ids)
        np.random.shuffle(unique_users)

        user_to_cluster = {}
        for i, u in enumerate(unique_users):
            cluster_id = i // k
            user_to_cluster[u] = cluster_id

        if save_path:
            df = pd.DataFrame(
                [(u, user_to_cluster[u]) for u in user_to_cluster],
                columns=["user_id", "anonymity_set_id"],
            )
            df = df.sort_values(["anonymity_set_id"])
            df.to_csv(save_path / "user_to_anonymity_set.csv", index=False)
            print(
                f"[build_anonymity_sets_random] Saved user_to_anonymity_set.csv ({len(df)} rows) at: {save_path}"
            )

        return {"user_to_cluster": user_to_cluster}

    def _iter_dir(self, iteration_1indexed):
        return iter_dir(self.output_dir, iteration_1indexed)

    def _find_last_complete_iteration(self):
        """Highest iteration number (1-indexed) with a completion marker under
        self.output_dir, or 0 if none exists (i.e. nothing to resume from)."""
        return find_last_complete_iteration(self.output_dir)

    def _resume_from_iteration(self, last_iter):
        """Reconstructs the state run()'s loop needs to continue right after
        iter_{last_iter}, from the CSVs each completed iteration already
        writes to disk. Returns (train_df_current, iteration_results,
        privacy_goal_already_reached).
        """
        print(
            f"Resuming: found {last_iter} completed iteration(s) in {self.output_dir}, continuing from iteration {last_iter + 1}."
        )

        iteration_results = read_iteration_results(self.output_dir, last_iter)
        train_df_current = iteration_results[f"iter_{last_iter}"]["train_perturbed"]

        passed_path = os.path.join(
            self._iter_dir(last_iter), "anonymity_set_passed.csv"
        )
        if os.path.exists(passed_path):
            self.anonymity_set_passed = set(
                pd.read_csv(passed_path)["anon_set_id"].tolist()
            )

        if self.anonymity_results is None:
            anon_csv = os.path.join(self.output_dir, "user_to_anonymity_set.csv")
            if os.path.exists(anon_csv):
                anon_df = pd.read_csv(anon_csv)
                self.anonymity_results = dict(
                    zip(anon_df["user_id"], anon_df["anonymity_set_id"])
                )

        last_privacy_stats = iteration_results[f"iter_{last_iter}"][
            "privacy_per_anonymity_set"
        ]
        privacy_goal_already_reached = bool(last_privacy_stats) and all(
            row["passes"] for row in last_privacy_stats
        )

        return train_df_current, iteration_results, privacy_goal_already_reached

    def _load_checkpointed_model(self, iter_dir):
        """Load a trained model saved in iter_dir, or return None if there is none (or it doesn't fit the config)."""
        model_path = os.path.join(iter_dir, "best_model.pth")
        epoch_results_path = os.path.join(iter_dir, "training_epoch_results.csv")
        if not (os.path.exists(model_path) and os.path.exists(epoch_results_path)):
            return None

        try:
            checkpoint = torch.load(model_path, map_location=self.artifacts["device"])
            model = TULER(
                input_dim=self.artifacts["embedding_dim"],
                hidden_dim=self.config["hidden_dim"],
                n_classes=self.artifacts["n_classes"],
                dropout=self.config["dropout"],
            ).to(self.artifacts["device"])
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            print(
                f"Found an already-trained model at {model_path} - will reuse it instead of retraining."
            )
            return model
        except Exception as e:
            print(
                f"Found a model checkpoint at {model_path} but failed to load it ({e}) - will retrain instead."
            )
            return None

    def _shared_anonymity_sets_csv(self, k):
        """Cached anonymity sets for size k: <dir>/k<k>/ for KMeans, <dir>/k<k>_<strategy>/ otherwise."""
        if self.shared_anonymity_sets_dir is None:
            return None
        strategy = self.config.get("anonymity_set_strategy", "kmeans")
        subdir = f"k{k}" if strategy == "kmeans" else f"k{k}_{strategy}"
        return os.path.join(
            self.shared_anonymity_sets_dir, subdir, "user_to_anonymity_set.csv"
        )

    def _load_shared_anonymity_sets(self, k):
        """Cached {user_id: anonymity_set_id} for size k, or None."""
        shared_csv = self._shared_anonymity_sets_csv(k)
        if shared_csv is None or not os.path.exists(shared_csv):
            return None
        print(
            f"Reusing cached anonymity sets from {shared_csv} "
            f"(shared across experiments on this dataset with anonymity_set_size={k})."
        )
        df = pd.read_csv(shared_csv)
        return dict(zip(df["user_id"], df["anonymity_set_id"]))

    def run(self):
        """Iterate: train TULER, evaluate privacy per anonymity set, select and perturb trajectories.

        Stops when all anonymity sets pass or after max_iterations. Resumes after the last
        completed iteration if output_dir already contains some.
        """
        last_complete_iter = (
            self._find_last_complete_iteration()
            if self.config.get("resume", True)
            else 0
        )

        if last_complete_iter > 0:
            train_df_current, iteration_results, privacy_goal_reached = (
                self._resume_from_iteration(last_complete_iter)
            )
            iteration = last_complete_iter
            if privacy_goal_reached:
                print(
                    "Resumed state already satisfies the privacy goal. Nothing left to do."
                )
                return train_df_current, None, iteration_results
        else:
            iteration = 0
            train_df_current = self.train_df.copy()
            iteration_results = {}
            privacy_goal_reached = False

        max_iterations = self.config.get("max_iterations", 4)
        if iteration >= max_iterations:
            print(
                f"Already completed {iteration} iteration(s), which meets max_iterations={max_iterations}. Nothing left to do."
            )
            return train_df_current, None, iteration_results

        # Reuse a model already trained for the next iteration by an interrupted run.
        resumed_model = self._load_checkpointed_model(self._iter_dir(iteration + 1))
        resumed_model_iteration = iteration + 1 if resumed_model is not None else None

        # Delete incomplete or stale iteration folders (keeping the reusable model checkpoint).
        n = iteration + 1
        while os.path.exists(self._iter_dir(n)):
            iter_dir_n = self._iter_dir(n)
            if n == resumed_model_iteration:
                keep = {"best_model.pth", "training_epoch_results.csv"}
                for fname in os.listdir(iter_dir_n):
                    if fname in keep:
                        continue
                    path = os.path.join(iter_dir_n, fname)
                    shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
                print(
                    f"Cleared stale/incomplete output at {iter_dir_n} (kept the already-trained model checkpoint)."
                )
            else:
                print(f"Clearing stale/incomplete output at {iter_dir_n}.")
                shutil.rmtree(iter_dir_n)
            n += 1

        test_df_current = self.test_df.copy()

        while iteration < max_iterations and not privacy_goal_reached:
            print(f"\n=== Pipeline Iteration {iteration + 1} ===")
            iter_dir = self._iter_dir(iteration + 1)
            os.makedirs(iter_dir, exist_ok=True)

            shared_model = (
                self._load_checkpointed_model(self.shared_model_dir)
                if iteration == 0 and self.shared_model_dir is not None
                else None
            )

            if (
                resumed_model is not None
                and iteration + 1 == resumed_model_iteration
            ):
                print(
                    f"Skipping training for iteration {iteration + 1} - reusing the checkpoint loaded above."
                )
                model = resumed_model
            elif shared_model is not None:
                print(
                    f"Reusing cached iteration-1 model from {self.shared_model_dir} "
                    "(shared across experiments on this dataset) - skipping training."
                )
                model = shared_model
                # Copy into iter_1 so every iteration folder has its model.
                shutil.copy2(
                    os.path.join(self.shared_model_dir, "best_model.pth"),
                    os.path.join(iter_dir, "best_model.pth"),
                )
                shutil.copy2(
                    os.path.join(
                        self.shared_model_dir, "training_epoch_results.csv"
                    ),
                    os.path.join(iter_dir, "training_epoch_results.csv"),
                )
            else:
                # ---- Train model ----
                print("Training model on current training set...")
                model_path = os.path.join(iter_dir, "best_model.pth")
                best_model, epoch_results = train_model(
                    train_df=train_df_current,
                    test_df=test_df_current,
                    artifacts=self.artifacts,
                    config=self.config,
                )

                # ---- Save epoch results and best model for this iteration ----
                epoch_results_df = pd.DataFrame(epoch_results)
                epoch_results_df.to_csv(
                    os.path.join(iter_dir, "training_epoch_results.csv"),
                    index=False,
                )

                torch.save(
                    {
                        "epoch": best_model["epoch"],
                        "model_state_dict": best_model["model"],
                        "optimizer_state_dict": best_model["optimizer"],
                        "best_acc": best_model["best_acc"],
                        "best_top5": best_model["best_top5"],
                        "config": self.config,
                    },
                    model_path,
                )

                # ---- Load best model for evaluation ----
                model = TULER(
                    input_dim=self.artifacts["embedding_dim"],
                    hidden_dim=self.config["hidden_dim"],
                    n_classes=self.artifacts["n_classes"],
                    dropout=self.config["dropout"],
                ).to(self.artifacts["device"])

                model.load_state_dict(best_model["model"])
                model.eval()

                if iteration == 0 and self.shared_model_dir is not None:
                    os.makedirs(self.shared_model_dir, exist_ok=True)
                    shutil.copy2(
                        model_path,
                        os.path.join(self.shared_model_dir, "best_model.pth"),
                    )
                    shutil.copy2(
                        os.path.join(iter_dir, "training_epoch_results.csv"),
                        os.path.join(
                            self.shared_model_dir, "training_epoch_results.csv"
                        ),
                    )
                    print(
                        f"Cached this iteration-1 model at {self.shared_model_dir} "
                        "for reuse by future experiments on this dataset."
                    )

            scorer = TulerScorer(model, self.artifacts)

            if iteration == 0 and self.anonymity_results is None:
                k = self.config.get("anonymity_set_size", 3)
                cached_anonymity_results = self._load_shared_anonymity_sets(k)

                if cached_anonymity_results is not None:
                    self.anonymity_results = cached_anonymity_results
                    # Keep a copy in output_dir (used when resuming).
                    pd.DataFrame(
                        list(cached_anonymity_results.items()),
                        columns=["user_id", "anonymity_set_id"],
                    ).to_csv(
                        os.path.join(self.output_dir, "user_to_anonymity_set.csv"),
                        index=False,
                    )
                else:
                    print("Building initial anonymity sets...")

                    if self.config.get("anonymity_set_strategy", None) == "random":
                        anonymity_results = self.build_anonymity_sets_random(
                            user_ids=train_df_current["user_id"].tolist(),
                            k=k,
                            save_path=self.output_dir,
                        )
                    else:
                        embeddings_train = scorer.embed(
                            train_df_current["trajectory"].tolist()
                        )

                        anonymity_results = self.build_anonymity_sets(
                            embeddings=embeddings_train,
                            user_ids=train_df_current["user_id"].tolist(),
                            k=k,
                            save_path=self.output_dir,
                        )

                    self.anonymity_results = anonymity_results["user_to_cluster"]

                    shared_csv = self._shared_anonymity_sets_csv(k)
                    if shared_csv is not None:
                        os.makedirs(os.path.dirname(shared_csv), exist_ok=True)
                        shutil.copy2(
                            os.path.join(self.output_dir, "user_to_anonymity_set.csv"),
                            shared_csv,
                        )
                        print(
                            f"Cached these anonymity sets at {shared_csv} for reuse by future "
                            f"experiments on this dataset with anonymity_set_size={k}."
                        )
            else:
                print("Using previously built anonymity sets for this iteration.")

            # ---- Privacy evaluation ----
            print("Evaluating privacy set...")

            privacy_report = evaluate_privacy(
                scorer=scorer,
                df=train_df_current,
                # "mean_entropy" or "min_entropy" over each anonymity set
                criterion=self.config["passing_criterion"],
                user_to_cluster=self.anonymity_results,
                entropy_threshold_frac=self.config["entropy_target_frac"],
            )

            for anon_set in privacy_report["per_anonymity_set"]:
                if anon_set["passes"]:
                    self.anonymity_set_passed.add(anon_set["anon_set_id"])
                    print(
                        f"Anonymity set {anon_set['anon_set_id']} passed the privacy goal "
                        f"and will be excluded from future perturbation selection."
                    )

            pd.DataFrame(privacy_report["per_trajectory"]).to_csv(
                os.path.join(iter_dir, "privacy_per_trajectory.csv"), index=False
            )

            pd.DataFrame(privacy_report["per_anonymity_set"]).to_csv(
                os.path.join(iter_dir, "privacy_per_anonymity_set.csv"), index=False
            )

            # The test set is never perturbed: this tracks how the retrained model's
            # re-identification risk (over all users) changes across iterations.
            test_privacy_per_trajectory = evaluate_test_privacy_all_users(
                scorer=scorer,
                df=test_df_current,
                user_to_cluster=self.anonymity_results,
                all_user_ids=list(range(self.artifacts["n_classes"])),
            )
            pd.DataFrame(test_privacy_per_trajectory).to_csv(
                os.path.join(iter_dir, "test_privacy_per_trajectory.csv"), index=False
            )

            print("Evaluated privacy set")

            # ---- Check stopping condition ----
            all_passed = all(
                anon_set["passes"] for anon_set in privacy_report["per_anonymity_set"]
            )
            if all_passed:
                privacy_goal_reached = True
                print(
                    "All anonymity sets passed. Dataset privacy check passed. Stopping perturbation."
                )

            # ---- Select trajectories to perturb ----
            row_ids_train = train_df_current["row_id"].tolist()
            traj_ids_train = train_df_current["traj_id"].tolist()
            orig_user_ids_train = train_df_current["orig_user_id"].tolist()
            user_ids_train = train_df_current["user_id"].tolist()
            trajectories_train = train_df_current["trajectory"].tolist()

            train_marked = self.select_trajectories(
                scorer,
                row_ids_train,
                traj_ids_train,
                orig_user_ids_train,
                user_ids_train,
                trajectories_train,
                self.anonymity_set_passed,
            )

            print(
                f"Selected {train_marked['to_perturb'].sum()}/{len(train_marked)} trajectories for perturbation"
            )

            # ---- Apply perturbation ----
            perturber = BeamSearchPerturber()
            train_perturbed_subset, perturbation_results = perturber.perturb(
                train_df=train_marked,
                scorer=scorer,
                geohash_neighbors=self.artifacts["geohash_neighbors"],
                config=self.config,
                index_to_key=self.artifacts["index_to_key"],
                key_to_index=self.artifacts["key_to_index"],
            )
            print("Applied perturbation to selected trajectories")

            # Write the perturbed trajectories back into the full training set.
            train_perturbed = train_df_current.copy().set_index("row_id")
            train_perturbed.update(
                train_perturbed_subset.set_index("row_id")[["trajectory"]]
            )
            train_perturbed = train_perturbed.reset_index()
            train_perturbed["anonymity_set_id"] = train_perturbed["user_id"].map(
                self.anonymity_results
            )

            # ---- Save iteration results ----
            csv_rows = [
                {
                    "row_id": r.row_id,
                    "traj_id": r.traj_id,
                    "user_id": r.user_id,
                    "orig_user_id": r.orig_user_id,
                    "anon_set_id": r.anon_set_id,
                    "to_perturb": 1,
                    "H_orig": r.H_orig,
                    "H_pert": r.H_pert,
                    "entropy_gain": round(r.H_pert - r.H_orig, 4),
                }
                for r in perturbation_results
            ]

            # Replacement steps of every changed trajectory (see nodes.build_perturbation_stages).
            stage_rows = [
                {
                    "row_id": r.row_id,
                    "traj_id": r.traj_id,
                    "user_id": r.user_id,
                    "orig_user_id": r.orig_user_id,
                    "stages": r.stages,
                }
                for r in perturbation_results
                if r.original_traj != r.perturbed_traj
            ]

            train_path = os.path.join(iter_dir, "train_perturbed.csv")
            train_perturbed.to_csv(train_path, index=False)
            print(f"Saved perturbed trajectories to {train_path}")

            metrics_path = os.path.join(iter_dir, "perturb_metrics.csv")
            pd.DataFrame(csv_rows).to_csv(metrics_path, index=False)

            stages_path = os.path.join(iter_dir, "perturbation_stages.csv")
            pd.DataFrame(stage_rows).to_csv(stages_path, index=False)

            print(
                sum(
                    1
                    for o, p in zip(
                        train_marked["trajectory"], train_perturbed_subset["trajectory"]
                    )
                    if o != p
                ),
                "trajectories changed",
            )
            iteration_results[f"iter_{iteration + 1}"] = {
                "train_perturbed": train_perturbed,
                "privacy_per_anonymity_set": privacy_report["per_anonymity_set"],
            }

            pd.DataFrame({"anon_set_id": sorted(self.anonymity_set_passed)}).to_csv(
                os.path.join(iter_dir, "anonymity_set_passed.csv"), index=False
            )
            with open(os.path.join(iter_dir, ITERATION_DONE_MARKER), "w") as f:
                f.write(f"iteration {iteration + 1} complete\n")

            train_df_current = train_perturbed
            iteration += 1

        return train_df_current, model, iteration_results
