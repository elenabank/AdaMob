# Anonymisation_Baselines/bpucal/trainer.py
"""
Training routines for BPUCAL (see model.py for the architecture and for the
paper equations each step implements).

Training follows the paper's two-stage recipe (Section 4.4):

1. Pretraining
   a. Trajectory Embedding (TE) + Perturbed Trajectory Generation (PTG) are
      pretrained jointly by minimising the reconstruction error (Eq. 10),
      then frozen.
   b. The TUL guide (TULER) is pretrained to classify the user from the
      (now-frozen) trajectory embedding X, then frozen.
2. Adversarial training of the perturbation generator G and discriminator D
   (Eq. 11-14), with TE/PTG/TULER kept frozen throughout.

Eq. 12-14 as printed in the paper contain sign/label inconsistencies typical
of PDF-extracted math (e.g. a double negative in Eq. 12, and Eq. 14 grading
real trajectories with the same label direction as fake ones). We implement
the standard, well-behaved equivalents that match the paper's *textual*
description ("D(X_hat) denotes the probability the perturbed sample is
classified as genuine"; "L_TUL drives G to fool the TUL model"):
  - L_TUL = -CrossEntropy(TULER(X_hat), true_user)   (minimising it maximises
    the guide's loss on the true label, i.e. fools it)
  - L_dc  = -log(D(X_hat))                            (non-saturating GAN
    generator loss; the same intent as Eq. 13 without its vanishing gradient)
  - L_D   = BCE(D(X), 1) + BCE(D(X_hat), 0)            (standard discriminator
    loss: real trajectories -> 1, perturbed -> 0)
"""

import math
import random
import time

import torch
from torch import nn, optim
from torch.nn.utils.rnn import pad_sequence

from Anonymisation_Baselines.bpucal.model import (
    Discriminator,
    PerturbationGenerator,
    PerturbedTrajectoryGeneration,
    TrajectoryEmbedding,
    TulerGuide,
)

EPS = 1e-8

DEFAULT_CONFIG = {
    "hidden_dim": 128,  # paper's check-in embedding dimension d
    "beta": 0.3,  # damping decrement (paper's beta = 0.3)
    "pretrain_epochs": 15,
    "tuler_epochs": 15,
    "adv_epochs": 15,
    "batch_size": 32,
    "lr": 1e-3,
}


def create_batches(seqs, users, row_ids, batch_size, pad_idx, device, shuffle=False):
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
            lengths,
            torch.LongTensor([users[j] for j in batch_idx]).to(device),
            [row_ids[j] for j in batch_idx],
        )


def _valid_mask(lengths, seq_len, device):
    arange = torch.arange(seq_len, device=device).unsqueeze(0)
    return arange < lengths.to(device).unsqueeze(1)


def _progress_interval(n_items, batch_size, updates_per_epoch=10):
    """Batch count between progress prints, so a slow epoch (thousands of
    batches) isn't silent in a nohup log for minutes at a time."""
    total_batches = math.ceil(n_items / batch_size)
    return max(1, total_batches // updates_per_epoch), total_batches


def embed_checkins(indices, artifacts):
    """Looks up the frozen pretrained Word2Vec embedding on CPU (where
    artifacts["embedding_layer"] lives, see Utils/artifacts.py) and moves
    only the resulting dense tensor to the training device."""
    with torch.no_grad():
        emb = artifacts["embedding_layer"](indices.cpu())
    return emb.to(artifacts["device"])


def build_models(artifacts, config):
    hidden_dim = config["hidden_dim"]
    vocab_size = artifacts["embedding_layer"].weight.shape[0] - 1  # minus the pad row
    device = artifacts["device"]

    te = TrajectoryEmbedding(
        embedding_dim=artifacts["embedding_dim"],
        hidden_dim=hidden_dim,
    ).to(device)
    ptg = PerturbedTrajectoryGeneration(hidden_dim, vocab_size).to(device)
    tuler = TulerGuide(hidden_dim, artifacts["n_classes"]).to(device)
    generator = PerturbationGenerator(hidden_dim).to(device)
    discriminator = Discriminator(hidden_dim).to(device)

    return {
        "te": te,
        "ptg": ptg,
        "tuler": tuler,
        "generator": generator,
        "discriminator": discriminator,
    }


def pretrain_reconstruction(te, ptg, train_df, artifacts, config):
    """Eq. 10: pretrain TE + PTG jointly to reconstruct the original
    check-ins from their own embedding. Returns the two modules frozen
    (eval mode, requires_grad=False)."""
    device = artifacts["device"]
    pad_idx = artifacts["pad_idx"]

    seqs = train_df["trajectory"].tolist()
    row_ids = train_df["row_id"].tolist()
    dummy_labels = [0] * len(seqs)

    params = list(te.parameters()) + list(ptg.parameters())
    optimizer = optim.Adam(params, lr=config["lr"])
    log_every, total_batches = _progress_interval(len(seqs), config["batch_size"])

    for epoch in range(config["pretrain_epochs"]):
        te.train()
        ptg.train()
        total_loss, n_batches = 0.0, 0
        epoch_t0 = time.time()

        for padded, lengths, _, _ in create_batches(
            seqs,
            dummy_labels,
            row_ids,
            config["batch_size"],
            pad_idx,
            device,
            shuffle=True,
        ):
            optimizer.zero_grad()
            X = te(embed_checkins(padded, artifacts), lengths)
            logits = ptg(X)  # (batch, seq, vocab)

            mask = _valid_mask(lengths, padded.size(1), device).float()
            targets = padded.clamp(
                max=logits.size(-1) - 1
            )  # pad rows never used (masked out below)
            loss_per_pos = nn.functional.cross_entropy(
                logits.transpose(1, 2), targets, reduction="none"
            )
            loss = (loss_per_pos * mask).sum() / mask.sum().clamp(min=1)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            if n_batches % log_every == 0:
                print(
                    f"[BPUCAL pretrain TE+PTG] epoch {epoch + 1}/{config['pretrain_epochs']} "
                    f"batch {n_batches}/{total_batches} running_loss={total_loss / n_batches:.4f}"
                )

        print(
            f"[BPUCAL pretrain TE+PTG] epoch {epoch + 1}/{config['pretrain_epochs']} "
            f"reconstruction_loss={total_loss / max(n_batches, 1):.4f} "
            f"({time.time() - epoch_t0:.1f}s)"
        )

    for p in params:
        p.requires_grad = False
    te.eval()
    ptg.eval()
    return te, ptg


def pretrain_tuler_guide(te, tuler, train_df, test_df, artifacts, config):
    """Pretrain the frozen TUL guide on the (already frozen) trajectory
    embedding X, per Fig. 2's TULER branch off X."""
    device = artifacts["device"]
    pad_idx = artifacts["pad_idx"]

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(tuler.parameters(), lr=config["lr"])

    train_seqs, train_users, train_ids = (
        train_df["trajectory"].tolist(),
        train_df["user_id"].tolist(),
        train_df["row_id"].tolist(),
    )
    test_seqs, test_users, test_ids = (
        test_df["trajectory"].tolist(),
        test_df["user_id"].tolist(),
        test_df["row_id"].tolist(),
    )

    best_acc, best_state = -1.0, None
    log_every, total_batches = _progress_interval(len(train_seqs), config["batch_size"])

    for epoch in range(config["tuler_epochs"]):
        tuler.train()
        total_loss, n_batches = 0.0, 0
        epoch_t0 = time.time()
        for padded, lengths, users, _ in create_batches(
            train_seqs,
            train_users,
            train_ids,
            config["batch_size"],
            pad_idx,
            device,
            shuffle=True,
        ):
            optimizer.zero_grad()
            with torch.no_grad():
                X = te(embed_checkins(padded, artifacts), lengths)
            logits = tuler(X, lengths)
            loss = criterion(logits, users)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

            if n_batches % log_every == 0:
                print(
                    f"[BPUCAL pretrain TULER guide] epoch {epoch + 1}/{config['tuler_epochs']} "
                    f"batch {n_batches}/{total_batches} running_loss={total_loss / n_batches:.4f}"
                )

        tuler.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for padded, lengths, users, _ in create_batches(
                test_seqs,
                test_users,
                test_ids,
                config["batch_size"],
                pad_idx,
                device,
                shuffle=False,
            ):
                X = te(embed_checkins(padded, artifacts), lengths)
                logits = tuler(X, lengths)
                correct += (logits.argmax(dim=1) == users).sum().item()
                total += users.size(0)
        acc = correct / max(total, 1)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in tuler.state_dict().items()}

        print(
            f"[BPUCAL pretrain TULER guide] epoch {epoch + 1}/{config['tuler_epochs']} "
            f"loss={total_loss / max(n_batches, 1):.4f} test_acc={acc:.4f} "
            f"({time.time() - epoch_t0:.1f}s)"
        )

    if best_state is not None:
        tuler.load_state_dict(best_state)

    for p in tuler.parameters():
        p.requires_grad = False
    # NOTE: tuler must stay in train() mode (not eval()) even though its
    # weights are frozen: the adversarial step backpropagates *through* it to
    # reach the generator, and cuDNN's LSTM kernel refuses to run backward in
    # eval mode. Its own dropout is disabled explicitly instead, so it stays
    # deterministic as a guide despite the parent module being in train mode.
    tuler.train()
    tuler.dropout.eval()
    return tuler


def train_adversarial(
    te, tuler, generator, discriminator, train_df, artifacts, config, ratio
):
    """Eq. 11-14: alternating updates of G and D, with TE/TULER frozen."""
    device = artifacts["device"]
    pad_idx = artifacts["pad_idx"]
    ratio_t = torch.tensor(ratio)

    seqs = train_df["trajectory"].tolist()
    users = train_df["user_id"].tolist()
    row_ids = train_df["row_id"].tolist()

    opt_g = optim.Adam(generator.parameters(), lr=config["lr"])
    opt_d = optim.Adam(discriminator.parameters(), lr=config["lr"])
    ce = nn.CrossEntropyLoss()
    log_every, total_batches = _progress_interval(len(seqs), config["batch_size"])

    for epoch in range(config["adv_epochs"]):
        generator.train()
        discriminator.train()
        g_loss_sum, d_loss_sum, n_batches = 0.0, 0.0, 0
        epoch_t0 = time.time()

        for padded, lengths, batch_users, _ in create_batches(
            seqs, users, row_ids, config["batch_size"], pad_idx, device, shuffle=True
        ):
            with torch.no_grad():
                X = te(embed_checkins(padded, artifacts), lengths)
            mask = _valid_mask(lengths, padded.size(1), device).float()

            # ---- Generator step ----
            opt_g.zero_grad()
            delta = generator(X, lengths, ratio_t, config["beta"])
            X_hat = X + delta

            tuler_logits = tuler(X_hat, lengths)
            L_TUL = -ce(tuler_logits, batch_users)

            d_fake = discriminator(X_hat)
            L_dc = -((torch.log(d_fake + EPS) * mask).sum() / mask.sum().clamp(min=1))

            L_G = L_TUL + L_dc
            L_G.backward()
            opt_g.step()

            # ---- Discriminator step ----
            opt_d.zero_grad()
            delta_detached = generator(X, lengths, ratio_t, config["beta"]).detach()
            X_hat_detached = X + delta_detached

            d_real = discriminator(X)
            d_fake = discriminator(X_hat_detached)
            L_D = 0.5 * (
                -((torch.log(d_real + EPS) * mask).sum() / mask.sum().clamp(min=1))
                - ((torch.log(1 - d_fake + EPS) * mask).sum() / mask.sum().clamp(min=1))
            )
            L_D.backward()
            opt_d.step()

            g_loss_sum += L_G.item()
            d_loss_sum += L_D.item()
            n_batches += 1

            if n_batches % log_every == 0:
                print(
                    f"[BPUCAL adversarial ratio={ratio}] epoch {epoch + 1}/{config['adv_epochs']} "
                    f"batch {n_batches}/{total_batches} "
                    f"running_G_loss={g_loss_sum / n_batches:.4f} running_D_loss={d_loss_sum / n_batches:.4f}"
                )

        print(
            f"[BPUCAL adversarial ratio={ratio}] epoch {epoch + 1}/{config['adv_epochs']} "
            f"G_loss={g_loss_sum / max(n_batches, 1):.4f} D_loss={d_loss_sum / max(n_batches, 1):.4f} "
            f"({time.time() - epoch_t0:.1f}s)"
        )

    generator.eval()
    discriminator.eval()
    return generator, discriminator


@torch.no_grad()
def generate_perturbed_trajectories(
    te, ptg, generator, train_df, artifacts, config, ratio
):
    """Runs the full BPUCAL forward pass (Eq. 3-9) and returns, for every
    row_id in train_df, the perturbed check-in vocab index sequence (same
    length as the input, order preserved)."""
    device = artifacts["device"]
    pad_idx = artifacts["pad_idx"]
    ratio_t = torch.tensor(ratio)

    te.eval()
    ptg.eval()
    generator.eval()

    seqs = train_df["trajectory"].tolist()
    row_ids = train_df["row_id"].tolist()
    dummy_labels = [0] * len(seqs)
    log_every, total_batches = _progress_interval(len(seqs), config["batch_size"])
    t0 = time.time()

    results = {}
    for padded, lengths, _, batch_row_ids in create_batches(
        seqs,
        dummy_labels,
        row_ids,
        config["batch_size"],
        pad_idx,
        device,
        shuffle=False,
    ):
        X = te(embed_checkins(padded, artifacts), lengths)
        delta = generator(X, lengths, ratio_t, config["beta"])
        X_hat = X + delta
        logits = ptg(X_hat)
        pred_idx = logits.argmax(dim=-1).cpu()

        for i, rid in enumerate(batch_row_ids):
            length = lengths[i].item()
            results[rid] = pred_idx[i, :length].tolist()

        n_done_batches = math.ceil(len(results) / config["batch_size"])
        if n_done_batches % log_every == 0:
            print(
                f"[BPUCAL generate ratio={ratio}] batch {n_done_batches}/{total_batches} "
                f"({len(results)}/{len(seqs)} trajectories, {time.time() - t0:.1f}s)"
            )

    return results
