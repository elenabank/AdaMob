import copy
import random
import time

import torch
from torch import nn, optim
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from Generalizability.S2TUL.privacy_pipeline.model import S2TULModel, build_graph
from Utils.metrics import compute_entropy_stats, compute_topk_accuracies
from Utils.metrics_v2 import compute_additional_metrics


def create_batches(indices, users, batch_size, shuffle=False):
    """Yield (global trajectory indices, labels) batches; the graph itself is not sliced."""
    idx = list(range(len(indices)))
    if shuffle:
        random.shuffle(idx)

    for i in range(0, len(idx), batch_size):
        chunk = idx[i : i + batch_size]
        global_ids = [indices[c] for c in chunk]
        labels = [users[c] for c in chunk]
        yield (
            torch.tensor(global_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def train_model(train_df, test_df, config, artifacts):
    """Train S2TUL (TULER-style LSTM + trajectory graph). Returns (best_model, epoch_results)."""
    device = artifacts["device"]
    embedding_layer = artifacts["embedding_layer"]
    pad_idx = artifacts["pad_idx"]

    # ---- Parse trajectories ----
    trajectories_train = train_df["trajectory"]
    user_ids_train = train_df["user_id"].tolist()

    trajectories_test = test_df["trajectory"]
    user_ids_test = test_df["user_id"].tolist()

    # ---- Debug mode ----
    if config.get("debug", False):
        print("⚠️  Debug mode ON: using only first 4 samples")
        trajectories_train = trajectories_train[:4]
        user_ids_train = user_ids_train[:4]
        trajectories_test = trajectories_test[:4]
        user_ids_test = user_ids_test[:4]
        epochs = 2
    else:
        epochs = config["num_epochs"]

    # ---- Drop trajectories that are empty after vocab filtering ----
    # (pack_padded_sequence needs length > 0)
    def drop_empty(trajs, users, split_name):
        trajs = list(trajs)
        users = list(users)
        kept = [(t, u) for t, u in zip(trajs, users) if len(t) > 0]
        n_dropped = len(trajs) - len(kept)
        if n_dropped > 0:
            print(
                f"⚠️  Dropped {n_dropped} empty {split_name} trajectories (all locations were out-of-vocabulary)"
            )
        if not kept:
            return [], []
        trajs_out, users_out = map(list, zip(*kept))
        return list(trajs_out), list(users_out)

    trajectories_train, user_ids_train = drop_empty(
        trajectories_train, user_ids_train, "train"
    )
    trajectories_test, user_ids_test = drop_empty(
        trajectories_test, user_ids_test, "test"
    )

    n_train = len(trajectories_train)
    n_test = len(trajectories_test)
    n_total = n_train + n_test

    # ---- Build ONE transductive graph over train+test trajectories ----
    # Nodes [0, n_train) are train, [n_train, n_total) test trajectories. As in
    # S2TUL (semi-supervised), the loss uses train nodes only.
    trajectories_all = list(trajectories_train) + list(trajectories_test)
    edge_index, edge_weight, edge_type = build_graph(trajectories_all)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)
    edge_type = edge_type.to(device)

    # ---- Pre-pad ALL (train+test) sequences, reused every epoch ----
    def pad_trajectories(trajs):
        tensors = [torch.tensor(t, dtype=torch.long) for t in trajs]
        lengths = torch.tensor([len(t) for t in trajs], dtype=torch.long)
        padded = pad_sequence(tensors, batch_first=True, padding_value=pad_idx)
        return padded, lengths

    all_padded, all_lengths = pad_trajectories(trajectories_all)
    all_lengths = all_lengths.to(device)

    test_global_indices = torch.arange(
        n_train, n_total, dtype=torch.long, device=device
    )

    # ---- Model / Optimizer ----
    model = S2TULModel(
        input_dim=artifacts["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        n_classes=artifacts["n_classes"],
        n_trajectories=n_total,  # one identity embedding per train+test node
        dropout=config["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    print(f"Learning rate: {config['lr']} (type: {type(config['lr']).__name__})")
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])

    # ---- Training Loop ----
    epoch_results = []
    best_acc = float("-inf")
    best_top5 = 0.0
    best_top3 = 0.0
    best_model = None

    train_global_indices = list(range(n_train))

    for epoch in range(epochs):
        print(f"\n{'=' * 70}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"{'=' * 70}")

        model.train()
        total_train_loss = 0.0
        num_batches = 0

        # ---- Pre-compute embeddings (no grad needed) ----
        with torch.no_grad():
            all_emb = embedding_layer(all_padded).to(
                device
            )  # (N_total, seq_len, emb_dim)

        # Detach to stop gradient through embedding layer
        all_emb = all_emb.detach()

        batch_loader = create_batches(
            train_global_indices,
            user_ids_train,
            config["batch_size"],
            shuffle=True,
        )

        # ---- Mini-batch training ----
        for batch_global_idx, batch_y in tqdm(
            batch_loader, desc=f"Training Epoch {epoch + 1}/{epochs}", leave=False
        ):
            batch_global_idx = batch_global_idx.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            # Forward pass over the FULL transductive graph (train+test nodes);
            # loss is computed only on this batch's train indices.
            all_logits = model(
                all_emb,
                all_lengths,
                edge_index,
                edge_weight,
            )  # (N_total, n_classes)

            # Select only this batch's predictions for loss
            batch_logits = all_logits[batch_global_idx]  # (B, n_classes)

            loss = criterion(batch_logits, batch_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            num_batches += 1

        avg_train_loss = total_train_loss / num_batches

        # ---- Evaluation ----
        model.eval()

        with torch.no_grad():
            # Same full-graph forward pass as training; slice out the test nodes.
            all_logits = model(
                all_emb,
                all_lengths,
                edge_index,
                edge_weight,
            )  # (N_total, n_classes)
            all_test_logits = all_logits[test_global_indices]  # (N_test, n_classes)

            all_test_labels = torch.tensor(user_ids_test, dtype=torch.long).to(device)
            all_test_probs = torch.softmax(all_test_logits, dim=1)

        # ---- Compute Metrics ----
        topk_accs = compute_topk_accuracies(all_test_logits, all_test_labels)
        entropy_mean, entropy_std = compute_entropy_stats(all_test_probs)

        # Additional metrics
        additional_metrics = compute_additional_metrics(
            all_test_logits, all_test_labels, all_test_probs
        )

        acc = topk_accs["acc@1"]
        top5 = topk_accs["acc@5"]
        top3 = topk_accs["acc@3"]
        mrr = additional_metrics["mrr"]
        macro_f1 = additional_metrics["macro_f1"]
        macro_precision = additional_metrics["macro_precision"]
        macro_recall = additional_metrics["macro_recall"]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"test_acc@1={acc:.4f} | "
            f"test_acc@5={top5:.4f} | "
            f"test_acc@3={top3:.4f} | "
            f"MRR={mrr:.4f} | "
            f"F1={macro_f1:.4f} | "
            f"entropy={entropy_mean:.4f}±{entropy_std:.4f}"
        )

        # ---- Model Checkpoint ----
        if acc > best_acc:
            best_acc = acc
            best_top5 = top5
            best_top3 = top3
            best_model = {
                "epoch": epoch + 1,
                "model": copy.deepcopy(model.state_dict()),
                "optimizer": copy.deepcopy(optimizer.state_dict()),
                "best_acc": best_acc,
                "best_top5": best_top5,
                "best_top3": best_top3,
                "metrics": {
                    **topk_accs,
                    **additional_metrics,
                    "entropy_mean": entropy_mean,
                    "entropy_std": entropy_std,
                },
            }
            print(f"✓ New best model saved (acc={best_acc:.4f})")

        epoch_results.append(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "test_acc@1": acc,
                "test_acc@3": top3,
                "test_acc@5": top5,
                "mrr": mrr,
                "macro_f1": macro_f1,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "entropy_mean": entropy_mean,
                "entropy_std": entropy_std,
                "num_train_samples": len(user_ids_train),
                "num_test_samples": len(user_ids_test),
                "num_edges": edge_index.size(1),
                "avg_edge_weight": edge_weight.mean().item(),
            }
        )

    print(f"\n{'=' * 70}")
    print(
        f"Training complete. Best accuracy: {best_acc:.4f} at epoch {best_model['epoch']}"
    )
    print(f"{'=' * 70}")

    return best_model, epoch_results
