import copy
import random
import time

import pandas as pd
import torch
from torch import nn, optim
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from Perturbation.privacy_pipeline.model import TULER
from Utils.metrics import compute_entropy_stats, compute_topk_accuracies


def create_batches(seqs, users, batch_size, pad_idx, device, shuffle=False):
    idx = list(range(len(seqs)))
    if shuffle:
        random.shuffle(idx)

    for i in range(0, len(idx), batch_size):
        batch_idx = idx[i : i + batch_size]

        batch_seqs = [torch.LongTensor(seqs[j]) for j in batch_idx]
        lengths = torch.LongTensor([len(s) for s in batch_seqs])

        padded = pad_sequence(batch_seqs, batch_first=True, padding_value=pad_idx)

        yield (
            padded.to(device),
            lengths.to(device),
            torch.LongTensor([users[j] for j in batch_idx]).to(device),
        )


def predict_per_trajectory(model, df, artifacts, batch_size, prob_threshold=1e-3):
    """One row per trajectory: top-1 guess, true user's rank/probability, entropy,
    and the ranking of users with probability >= prob_threshold."""
    device = artifacts["device"]
    embedding_layer = artifacts["embedding_layer"]
    pad_idx = artifacts["pad_idx"]

    trajectories = df["trajectory"].tolist()
    user_ids = df["user_id"].tolist()
    traj_ids = df["traj_id"].tolist() if "traj_id" in df.columns else [None] * len(df)

    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(trajectories), batch_size):
            batch_seqs = trajectories[start : start + batch_size]
            batch_users = user_ids[start : start + batch_size]
            batch_traj_ids = traj_ids[start : start + batch_size]

            seqs = [torch.LongTensor(s) for s in batch_seqs]
            lengths = torch.LongTensor([len(s) for s in seqs]).to(device)
            padded = pad_sequence(seqs, batch_first=True, padding_value=pad_idx)

            emb = embedding_layer(padded).to(device)
            logits = model(emb, lengths)
            probs = torch.softmax(logits, dim=1)

            p = probs.clamp(min=1e-12)
            entropy = -(p * p.log()).sum(dim=1)
            sorted_probs, sorted_users = torch.sort(probs, dim=1, descending=True)

            for i, true_user in enumerate(batch_users):
                ranking = sorted_users[i].tolist()

                sorted_probs_i = sorted_probs[i].tolist()
                sparse_probs = []
                sparse_users = []

                for prob, user_id in zip(sorted_probs_i, ranking):
                    if prob >= prob_threshold:
                        sparse_probs.append(prob)
                        sparse_users.append(user_id)

                rows.append(
                    {
                        "traj_id": batch_traj_ids[i],
                        "true_user_id": true_user,
                        "predicted_user_id": ranking[0],
                        "true_user_rank": ranking.index(true_user) + 1,
                        "true_user_probability": probs[i, true_user].item(),
                        "prediction_entropy": entropy[i].item(),
                        "predicted_user_ids": sparse_users,
                        "predicted_probabilities": sparse_probs,
                    }
                )

    return pd.DataFrame(rows)


def train_model(train_df, test_df, config, artifacts):

    device = artifacts["device"]
    embedding_layer = artifacts["embedding_layer"]
    pad_idx = artifacts["pad_idx"]

    trajectories_train = train_df["trajectory"]
    user_ids_train = train_df["user_id"].tolist()

    trajectories_test = test_df["trajectory"]
    user_ids_test = test_df["user_id"].tolist()

    if config.get("debug", False):
        print("⚠️  Debug mode ON: using only first 4 samples")
        trajectories_train = trajectories_train[:4]
        user_ids_train = user_ids_train[:4]
        trajectories_test = trajectories_test[:4]
        user_ids_test = user_ids_test[:4]
        epochs = 2
    else:
        epochs = config["num_epochs"]

    model = TULER(
        input_dim=artifacts["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        n_classes=artifacts["n_classes"],
        dropout=config["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])

    epoch_results = []
    best_acc = float("-inf")
    best_model = None

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        model.train()

        train_loader = create_batches(
            trajectories_train,
            user_ids_train,
            config["batch_size"],
            pad_idx,
            device,
            shuffle=True,
        )

        total_train_loss = 0.0
        num_batches = 0

        for batch_x, lengths, batch_y in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{epochs}"
        ):
            optimizer.zero_grad()
            emb = embedding_layer(batch_x.cpu()).to(device)
            logits = model(emb, lengths)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            num_batches += 1

        avg_train_loss = total_train_loss / num_batches

        # ---- Evaluation ----
        model.eval()
        all_logits = []
        all_labels = []

        with torch.no_grad():
            test_loader = create_batches(
                trajectories_test,
                user_ids_test,
                config["batch_size"],
                pad_idx,
                device,
                shuffle=False,
            )

            for batch_x, lengths, batch_y in test_loader:
                emb = embedding_layer(batch_x.cpu()).to(device)
                logits = model(emb, lengths)
                all_logits.append(logits)
                all_labels.append(batch_y)

        all_test_logits = torch.cat(all_logits, dim=0)
        all_test_labels = torch.cat(all_labels, dim=0)
        all_test_probs = torch.softmax(all_test_logits, dim=1)

        topk_accs = compute_topk_accuracies(all_test_logits, all_test_labels)
        entropy_mean, entropy_std = compute_entropy_stats(all_test_probs)

        acc = topk_accs["acc@1"]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"test_acc={acc:.4f} | "
            f"top5_acc={topk_accs['acc@5']:.4f} | "
            f"top3_acc={topk_accs['acc@3']:.4f} | "
            f"entropy={entropy_mean:.4f}+/-{entropy_std:.4f}"
        )

        if acc > best_acc:
            best_acc = acc
            best_model = {
                "epoch": epoch + 1,
                "model": copy.deepcopy(model.state_dict()),
                "optimizer": copy.deepcopy(optimizer.state_dict()),
                "best_acc": best_acc,
                "metrics": {
                    **topk_accs,
                    "entropy_mean": entropy_mean,
                    "entropy_std": entropy_std,
                },
            }

        epoch_results.append(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "test_acc": acc,
                "top5_acc": topk_accs["acc@5"],
                "top3_acc": topk_accs["acc@3"],
                "entropy_mean": entropy_mean,
                "entropy_std": entropy_std,
                "num_train_samples": len(user_ids_train),
                "num_test_samples": len(user_ids_test),
            }
        )

    # Per-trajectory predictions on the (possibly debug-truncated) training set,
    # using the best-epoch weights.
    model.load_state_dict(best_model["model"])
    train_df_for_predict = train_df.iloc[: len(trajectories_train)]
    train_predictions = predict_per_trajectory(
        model, train_df_for_predict, artifacts, config["batch_size"]
    )

    return best_model, epoch_results, train_predictions
