import copy
import random
import time

import torch
from torch import nn, optim
from torch.nn.utils.rnn import pad_sequence

from .model import TULER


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


def top_k_accuracy(logits, labels, k=5):
    top = logits.topk(k, dim=1).indices
    correct = (top == labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


def train_model(train_df, test_df, config, artifacts):
    """Train TULER on train_df and evaluate on test_df after every epoch.

    Returns (best model checkpoint dict, list of per-epoch results).
    """

    device = artifacts["device"]
    embedding_layer = artifacts["embedding_layer"]
    pad_idx = artifacts["pad_idx"]

    trajectories_train = train_df["trajectory"]
    user_ids_train = train_df["user_id"].tolist()

    trajectories_test = test_df["trajectory"]
    user_ids_test = test_df["user_id"].tolist()

    model = TULER(
        input_dim=artifacts["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        n_classes=artifacts["n_classes"],
        dropout=config["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    print("lr value:", config["lr"])
    print("lr type :", type(config["lr"]))
    lr = config["lr"]
    optimizer = optim.Adam(model.parameters(), lr=lr)

    if config.get("debug", False):
        print("⚠️ Debug mode ON: Using only first 4 samples for training and testing")
        trajectories_train = trajectories_train[:4]
        user_ids_train = user_ids_train[:4]
        trajectories_test = trajectories_test[:4]
        user_ids_test = user_ids_test[:4]
        epochs = 2
    else:
        epochs = config["num_epochs"]

    epoch_results = []
    best_top5 = 0.0
    best_acc = float("-inf")
    best_model = None

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        model.train()
        train_loader = create_batches(
            trajectories_train,
            user_ids_train,
            config["batch_size"],
            pad_idx,
            device,
            shuffle=True,
        )

        total_train_loss = 0
        num_batches = 0

        for batch_x, lengths, batch_y in train_loader:
            if num_batches % 1000 == 0:
                print(
                    f"Batch {num_batches}: train_loss={total_train_loss / (num_batches + 1):.4f}",
                    flush=True,
                )
            optimizer.zero_grad()
            emb = embedding_layer(batch_x.cpu()).to(device)
            logits = model(emb, lengths)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            num_batches += 1

        avg_train_loss = total_train_loss / num_batches

        # ---------- Evaluation ----------
        model.eval()
        correct, total, top5_sum = 0, 0, 0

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

                preds = logits.argmax(dim=1)
                correct += (preds == batch_y).sum().item()
                top5_sum += top_k_accuracy(logits, batch_y, k=5) * batch_y.size(0)
                total += batch_y.size(0)

        acc = correct / total
        top5 = top5_sum / total

        if acc > best_acc:
            best_acc = acc
            best_top5 = top5

            best_model = {
                "epoch": epoch + 1,
                "model": copy.deepcopy(model.state_dict()),
                "optimizer": copy.deepcopy(optimizer.state_dict()),
                "best_acc": best_acc,
                "best_top5": best_top5,
            }

        epoch_results.append(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "test_acc": acc,
                "top5_acc": top5,
                "num_train_samples": len(user_ids_train),
                "num_test_samples": len(user_ids_test),
            }
        )

    return best_model, epoch_results
