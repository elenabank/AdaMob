# Generalizability/ScaleTUL/privacy_pipeline/trainer.py
#
# Two-stage ScaleTUL training, adapted from ScalableTUL-main/ScaleTUL_code/
# {main.py, predictor_main.py, test.py} to our pipeline interface
# (same as Generalizability/TULER/privacy_pipeline/trainer.py):
#
#   train_model(train_df, test_df, config, artifacts)
#       -> best_model, epoch_results, train_predictions
#
# Stage 1 (main.train_model): the dual-stream encoder (LSTM + Mamba) and a
#   projection head are trained with a supervised contrastive loss (SupCon),
#   contrasting each trajectory with a 90%-masked version of itself and with
#   the other trajectories in the batch (same user = positive).
#   Checkpoint chosen by the lowest VALIDATION contrastive loss, early stopping
#   with patience 6, StepLR(5, 0.8) - as in the original.
#
# Between the stages: one prototype per user = mean of the (normalised)
#   projected encodings of all their training trajectories.
#
# Stage 2 (predictor_main.predictor): the encoder is frozen; a predictor MLP
#   is trained to map a trajectory's encoding onto its user's prototype
#   (cosine loss). Checkpoint chosen by the best VALIDATION acc@1, early
#   stopping with patience 5, StepLR(5, 0.1), lr/2 - as in the original.
#
# Prediction (model.calculate_similarity): cosine similarity between the
#   predictor output and every user prototype; the most similar user wins.
#
# Main changes vs. the original (details at the respective places):
#   - wandb, logging to ./log, checkpoint files in ./temp, argparse and
#     nn.DataParallel removed; best checkpoints are kept in memory like TULER.
#   - Prototypes are built from the BEST stage-1 checkpoint. The original
#     builds them from the last model (6 epochs after the best one) and only
#     when early stopping fires - if it never fires, stage 2 crashes.
#   - Predictions are returned as a score for every user (n_classes columns)
#     instead of just the top-5 ids, so Utils.metrics works unchanged.
#   - Test accuracy is additionally logged per stage-2 epoch (only logged,
#     never used for model selection) to compare with TULER, which selects
#     its epoch by test accuracy.

import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from Generalizability.ScaleTUL.privacy_pipeline.data import (
    augment_records, build_records, make_loader, split_train_val,
)
from Generalizability.ScaleTUL.privacy_pipeline.loss import SupConLoss, cos_loss
from Generalizability.ScaleTUL.privacy_pipeline.model import (
    PredictorLayer, ProjectionLayer, build_encoder,
)
from Utils.metrics import compute_entropy_stats, compute_topk_accuracies

KS = (1, 3, 5, 10, 20)  # same k's as Utils.metrics / the other models


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class EarlyStopping:
    """
    In-memory version of the original EarlyStopping_loss / EarlyStopping_acc
    (utils.py), with the same rule: an epoch counts as an improvement only if
    it is strictly better than the best so far (delta=0); after `patience`
    epochs without improvement, early_stop is set.
    mode="min" for losses, "max" for accuracies.
    """

    def __init__(self, patience, mode):
        self.patience = patience
        self.sign = -1.0 if mode == "min" else 1.0
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def step(self, value):
        """Returns True if this epoch is the new best."""
        score = self.sign * value
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.counter = 0
            return True
        self.counter += 1
        print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def _seed_everything(seed):
    # As in main.py. The original does not seed python's `random`, which
    # Mask_trajectory uses; we do, for reproducible masking.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def _cpu_state(module):
    """Copy of a state_dict on the CPU (keeps GPU memory free; like TULER's deepcopy)."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _encode(encoder, poi, hour, tm, length, device):
    return encoder(poi.to(device), hour.to(device), length.to(device), tm.to(device))


def _contrastive_loss(encoder, projection, batch, criterion, device):
    """One stage-1 step (main.train_model loop body)."""
    poi, hour, tm, length, m_poi, m_hour, m_time, m_len, label = batch
    out = F.normalize(projection(_encode(encoder, poi, hour, tm, length, device)), dim=1)
    # The original passes the masked view to the DataParallel model without
    # moving it to the GPU (DataParallel does that implicitly); without
    # DataParallel we move it explicitly in _encode.
    pos = F.normalize(projection(_encode(encoder, m_poi, m_hour, m_time, m_len, device)), dim=1)
    features = torch.cat([out.unsqueeze(1), pos.unsqueeze(1)], dim=1)
    return criterion(features, label.to(device))


def _prototype_scores(pred, prototypes_n, has_prototype):
    """
    Cosine similarity of every prediction to every user prototype:
    (batch, n_classes), column i = user i.

    Same similarity as the original calculate_similarity (cosine between the
    predictor output and the normalised prototypes), but returned for ALL
    users instead of only the top-5 ids, so that Utils.metrics can compute
    acc@1..20 exactly as for TULER. Users without a prototype (no training
    trajectories, e.g. all their points were out of vocabulary) get -inf, so
    they are never predicted.
    """
    scores = F.normalize(pred, dim=1) @ prototypes_n.T
    scores[:, ~has_prototype] = float("-inf")
    return scores


@torch.no_grad()
def _evaluate(encoder, predictor, loader, prototypes, has_prototype, device):
    """Runs encoder + predictor over a loader; returns (scores, labels, mean cos loss), all on CPU."""
    encoder.eval()
    predictor.eval()
    prototypes_n = F.normalize(prototypes, dim=1)
    all_scores, all_labels, losses = [], [], []
    for poi, hour, tm, length, label in loader:
        label = label.to(device)
        pred = predictor(_encode(encoder, poi, hour, tm, length, device))
        losses.append(cos_loss(pred, prototypes[label]).item())
        all_scores.append(_prototype_scores(pred, prototypes_n, has_prototype).cpu())
        all_labels.append(label.cpu())
    return torch.cat(all_scores), torch.cat(all_labels), float(np.mean(losses))


def _scores_to_probs(scores, temperature):
    """
    ScaleTUL produces similarities, not probabilities. For the entropy metric
    and the per-trajectory output we turn them into a distribution with
    softmax(similarity / temperature), using the contrastive temperature the
    representations were trained with (default 0.1).
    NOTE: these are not calibrated like the cross-entropy-trained softmax of
    TULER/S2TUL, so entropies are not directly comparable across models.
    """
    return torch.softmax(scores / temperature, dim=1)


# ---------------------------------------------------------------------------
# Per-trajectory predictions (same output format as TULER)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_per_trajectory(encoder, predictor, records, prototypes, has_prototype, config, device,
                           prob_threshold=1e-3):
    """
    Same columns as TULER's predict_per_trajectory: one row per trajectory
    with the top-1 guess, the true user's rank and probability, the entropy
    and the probability-sorted ranking (only users with p >= prob_threshold).
    """
    loader = make_loader(records, config["batch_size"], mode="eval", shuffle=False,
                         num_workers=config["num_workers"])
    scores, labels, _ = _evaluate(encoder, predictor, loader, prototypes, has_prototype, device)
    probs = _scores_to_probs(scores, config["temperature"])
    entropy = -(probs.clamp(min=1e-12) * probs.clamp(min=1e-12).log()).sum(dim=1)
    sorted_probs, sorted_users = torch.sort(probs, dim=1, descending=True)

    rows = []
    for i, record in enumerate(records):
        true_user = int(labels[i])
        ranking = sorted_users[i].tolist()
        sp = sorted_probs[i].tolist()
        keep = [j for j, p in enumerate(sp) if p >= prob_threshold]
        rows.append({
            "traj_id": record.traj_id,
            "true_user_id": true_user,
            "predicted_user_id": ranking[0],
            "true_user_rank": ranking.index(true_user) + 1,
            "true_user_probability": probs[i, true_user].item(),
            "prediction_entropy": entropy[i].item(),
            "predicted_user_ids": [ranking[j] for j in keep],
            "predicted_probabilities": [sp[j] for j in keep],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(train_df, test_df, config, artifacts):
    """
    train_df / test_df: dataframes with 'user_id', 'trajectory' WITH timestamps
    [(geohash, "YYYY-MM-DD HH:MM:SS"), ...] and optionally 'traj_id'.
    """
    device = artifacts["device"]
    # mamba_ssm has no CPU implementation, so fail early with a clear message.
    if not str(device).startswith("cuda"):
        raise RuntimeError("ScaleTUL needs a CUDA GPU (the Mamba branch uses mamba_ssm's CUDA kernels).")

    _seed_everything(config["seed"])
    n_classes = artifacts["n_classes"]
    key_to_index = artifacts["key_to_index"]
    vocab_size = len(key_to_index)

    if config.get("debug", False):
        # Same as TULER's debug mode: first 4 rows, 2 epochs.
        print("⚠️  Debug mode ON: using only first 4 samples")
        train_df, test_df = train_df.iloc[:4], test_df.iloc[:4]
        epochs = 2
    else:
        epochs = config["num_epochs"]

    # ---- Data --------------------------------------------------------------
    train_records_all = build_records(train_df, key_to_index, "train")
    test_records = build_records(test_df, key_to_index, "test")
    train_records, val_records = split_train_val(train_records_all, config["val_fraction"], config["seed"])
    if config["augment"]:
        train_records = augment_records(train_records)
    print(f"[ScaleTUL] train={len(train_records)} val={len(val_records)} test={len(test_records)} "
          f"vocab={vocab_size} users={n_classes} embedding_mode={config['embedding_mode']}")

    bs, nw = config["batch_size"], config["num_workers"]
    mask = config["mask_ratio"]
    has_val = len(val_records) > 0
    stage1_train_loader = make_loader(train_records, bs, "train", shuffle=True, mask_ratio=mask, num_workers=nw)
    stage1_val_loader = make_loader(val_records, bs, "train", shuffle=False, mask_ratio=mask, num_workers=nw) if has_val else None
    plain_train_loader = make_loader(train_records, bs, "eval", shuffle=True, num_workers=nw)
    plain_val_loader = make_loader(val_records, bs, "eval", shuffle=False, num_workers=nw) if has_val else None
    test_loader = make_loader(test_records, bs, "eval", shuffle=False, num_workers=nw)

    # ---- Model -------------------------------------------------------------
    pretrained_weight = None
    if config["embedding_mode"] == "pretrained":
        # artifacts' embedding layer has vocab_size rows + 1 padding row at the
        # end (Utils/artifacts.py); PoiEmbedding adds its own padding row at 0.
        pretrained_weight = artifacts["embedding_layer"].weight.data[:vocab_size].clone()
    encoder = build_encoder(config, vocab_size, pretrained_weight).to(device)
    projection = ProjectionLayer(config["embed_size"]).to(device)
    predictor = PredictorLayer(config["embed_size"]).to(device)

    epoch_results = []

    def log_row(stage, epoch, **values):
        row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "epoch": epoch,
               "num_train_samples": len(train_records), "num_val_samples": len(val_records),
               "num_test_samples": len(test_records)}
        row.update(values)
        epoch_results.append(row)

    # ======================================================================
    # Stage 1: contrastive training of encoder + projection
    # ======================================================================
    print("-------------stage 1 begin-------------")
    criterion = SupConLoss(temperature=config["temperature"])
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(projection.parameters()), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, gamma=0.8)
    stopper = EarlyStopping(patience=config["stage1_patience"], mode="min")
    best_stage1 = None

    for epoch in range(epochs):
        encoder.train()
        projection.train()
        train_losses = []
        for batch in tqdm(stage1_train_loader, desc=f"Stage 1 epoch {epoch + 1}/{epochs}"):
            loss = _contrastive_loss(encoder, projection, batch, criterion, device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        val_loss = None
        if has_val:
            encoder.eval()
            projection.eval()
            with torch.no_grad():
                val_loss = float(np.mean([_contrastive_loss(encoder, projection, b, criterion, device).item()
                                          for b in stage1_val_loader]))

        lr = optimizer.param_groups[0]["lr"]
        alph = encoder.alph.item()
        print(f"Stage 1 epoch {epoch + 1}/{epochs} | train_loss={train_loss:.6f} | "
              f"val_loss={val_loss if val_loss is None else round(val_loss, 6)} | alph={alph:.4f}")
        log_row(1, epoch + 1, lr=lr, train_loss=train_loss, val_loss=val_loss, alph=alph)

        # Without a validation set (val_fraction=0) there is nothing to select
        # on: the last epoch is kept and training runs for all epochs.
        if not has_val or stopper.step(val_loss):
            best_stage1 = {"epoch": epoch + 1, "encoder": _cpu_state(encoder), "projection": _cpu_state(projection)}
        if has_val and stopper.early_stop:
            print("Early Stop!")
            break
        scheduler.step()

    encoder.load_state_dict(best_stage1["encoder"])
    projection.load_state_dict(best_stage1["projection"])
    print(f"-------------stage 1 end (best epoch {best_stage1['epoch']})-------------")

    # ======================================================================
    # User prototypes (end of main.train_model + average_pooling)
    # ======================================================================
    # Built from the BEST stage-1 checkpoint (see header), over all
    # (augmented) training trajectories, as in the original. Each prototype
    # is the mean of L2-normalised projected encodings (not re-normalised;
    # the similarity normalises them anyway).
    encoder.eval()
    projection.eval()
    proto_dim = int(config["embed_size"] / 2)
    proto_sum = torch.zeros(n_classes, proto_dim, device=device)
    proto_count = torch.zeros(n_classes, device=device)
    with torch.no_grad():
        for poi, hour, tm, length, label in plain_train_loader:
            label = label.to(device)
            z = F.normalize(projection(_encode(encoder, poi, hour, tm, length, device)), dim=1)
            proto_sum.index_add_(0, label, z)
            proto_count.index_add_(0, label, torch.ones_like(label, dtype=torch.float))
    has_prototype = proto_count > 0
    prototypes = proto_sum / proto_count.clamp(min=1).unsqueeze(1)
    print(f"[ScaleTUL] prototypes for {int(has_prototype.sum())} / {n_classes} users")

    # ======================================================================
    # Stage 2: predictor (encoder frozen)
    # ======================================================================
    print("-------------stage 2 begin-------------")
    optimizer_p = torch.optim.Adam(predictor.parameters(), lr=config["lr"] / 2)
    scheduler_p = torch.optim.lr_scheduler.StepLR(optimizer_p, 5, gamma=0.1)
    stopper = EarlyStopping(patience=config["stage2_patience"], mode="max")
    best_stage2 = None

    for epoch in range(epochs):
        encoder.eval()  # frozen, as in the original
        predictor.train()
        train_losses = []
        for poi, hour, tm, length, label in tqdm(plain_train_loader, desc=f"Stage 2 epoch {epoch + 1}/{epochs}"):
            label = label.to(device)
            with torch.no_grad():
                enc = _encode(encoder, poi, hour, tm, length, device)
            loss = cos_loss(predictor(enc.detach()), prototypes[label])
            optimizer_p.zero_grad()
            loss.backward()
            optimizer_p.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        row = {"lr": optimizer_p.param_groups[0]["lr"], "train_loss": train_loss}
        val_acc = None
        if has_val:
            v_scores, v_labels, v_loss = _evaluate(encoder, predictor, plain_val_loader, prototypes, has_prototype, device)
            v_acc = compute_topk_accuracies(v_scores, v_labels, ks=KS)
            val_acc = v_acc["acc@1"]
            row["val_loss"] = v_loss
            row.update({f"val_{k}": v for k, v in v_acc.items()})

        # Logged only, for comparison with TULER (which picks its epoch by
        # test accuracy). Never used to select the checkpoint.
        t_scores, t_labels, t_loss = _evaluate(encoder, predictor, test_loader, prototypes, has_prototype, device)
        t_acc = compute_topk_accuracies(t_scores, t_labels, ks=KS)
        row["test_loss"] = t_loss
        row.update({f"test_{k}": v for k, v in t_acc.items()})

        print(f"Stage 2 epoch {epoch + 1}/{epochs} | train_loss={train_loss:.6f} | "
              f"val_acc@1={val_acc} | test_acc@1={t_acc['acc@1']:.4f} | test_acc@5={t_acc['acc@5']:.4f}")
        log_row(2, epoch + 1, **row)

        if not has_val or stopper.step(val_acc):
            best_stage2 = {"epoch": epoch + 1, "predictor": _cpu_state(predictor),
                           "val_metrics": {k: v for k, v in row.items() if k.startswith("val_")} or None}
        if has_val and stopper.early_stop:
            print("Early Stop!")
            break
        scheduler_p.step()

    predictor.load_state_dict(best_stage2["predictor"])
    print(f"-------------stage 2 end (best epoch {best_stage2['epoch']})-------------")

    # ======================================================================
    # Final test (test.test_model) with the selected checkpoints
    # ======================================================================
    scores, labels, _ = _evaluate(encoder, predictor, test_loader, prototypes, has_prototype, device)
    topk_accs = compute_topk_accuracies(scores, labels, ks=KS)
    entropy_mean, entropy_std = compute_entropy_stats(_scores_to_probs(scores, config["temperature"]))
    print(f"Test | acc@1={topk_accs['acc@1']:.4f} | acc@5={topk_accs['acc@5']:.4f} | "
          f"entropy={entropy_mean:.4f}+/-{entropy_std:.4f} | alph={encoder.alph.item():.4f}")

    best_model = {
        # "epoch" = selected stage-2 epoch, the last stage (TULER has one epoch number)
        "epoch": best_stage2["epoch"],
        "stage1_epoch": best_stage1["epoch"],
        "stage2_epoch": best_stage2["epoch"],
        "model": {
            "encoder": best_stage1["encoder"],
            "projection": best_stage1["projection"],
            "predictor": best_stage2["predictor"],
            "prototypes": prototypes.cpu(),
            "has_prototype": has_prototype.cpu(),
        },
        "config": copy.deepcopy(config),
        "best_acc": topk_accs["acc@1"],
        "metrics": {**topk_accs, "entropy_mean": entropy_mean, "entropy_std": entropy_std},
        "val_metrics": best_stage2["val_metrics"],
    }

    # Per-trajectory predictions on the ORIGINAL training trajectories
    # (train + validation part, no augmented ones), like TULER does on its
    # training set.
    train_predictions = predict_per_trajectory(
        encoder, predictor, train_records_all, prototypes, has_prototype, config, device,
        prob_threshold=config.get("prob_threshold", 1e-3),
    )

    return best_model, epoch_results, train_predictions
