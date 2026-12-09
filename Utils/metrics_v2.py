"""Additional evaluation metrics for user identification (F1, precision, recall, MRR, ROC-AUC)."""

import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_mrr(logits, targets):
    """
    Mean Reciprocal Rank: average of 1/rank for correct class.

    Measures ranking quality. If model ranks correct class at position 1,
    contribution is 1.0. At position 2, contribution is 0.5, etc.

    Args:
        logits: (N, n_classes)
        targets: (N,)

    Returns:
        mrr: float in [0, 1]
    """
    with torch.no_grad():
        # Sort by confidence (descending)
        sorted_indices = torch.argsort(logits, dim=1, descending=True)  # (N, n_classes)

        # Find rank of correct class for each sample
        ranks = torch.zeros(targets.size(0), dtype=torch.float, device=targets.device)
        for i in range(targets.size(0)):
            rank = torch.where(sorted_indices[i] == targets[i])[0].item() + 1
            ranks[i] = 1.0 / rank

        mrr = ranks.mean().item()

    return mrr


def compute_additional_metrics(logits, targets, probs):
    """
    Comprehensive metrics including F1, Precision, Recall, MRR, ROC-AUC.

    Args:
        logits: (N, n_classes) — raw model outputs
        targets: (N,) — true labels
        probs: (N, n_classes) — softmax probabilities

    Returns:
        Dict with multiple metrics
    """
    with torch.no_grad():
        preds = logits.argmax(dim=1)
        targets_np = targets.cpu().numpy()
        preds_np = preds.cpu().numpy()
        probs_np = probs.cpu().numpy()

        # F1, Precision, Recall (macro averaging)
        macro_f1 = f1_score(targets_np, preds_np, average="macro", zero_division=0)
        macro_precision = precision_score(
            targets_np, preds_np, average="macro", zero_division=0
        )
        macro_recall = recall_score(
            targets_np, preds_np, average="macro", zero_division=0
        )

        # Micro averaging (overall accuracy)
        micro_f1 = f1_score(targets_np, preds_np, average="micro", zero_division=0)

        # Weighted F1 (useful for imbalanced data)
        weighted_f1 = f1_score(
            targets_np, preds_np, average="weighted", zero_division=0
        )

        # MRR
        mrr = compute_mrr(logits, targets)

        # ROC-AUC (one-vs-rest, macro averaging)
        n_classes = logits.size(1)
        if n_classes == 2:
            # Binary classification
            try:
                roc_auc = roc_auc_score(targets_np, probs_np[:, 1])
            except ValueError:
                roc_auc = 0.0
        else:
            # Multi-class: one-vs-rest
            try:
                roc_auc = roc_auc_score(
                    targets_np, probs_np, multi_class="ovr", average="macro"
                )
            except ValueError:
                roc_auc = 0.0

        # Per-class accuracy
        cm = confusion_matrix(targets_np, preds_np, labels=range(n_classes))
        per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-10)
        per_class_acc_mean = per_class_acc.mean()
        per_class_acc_std = per_class_acc.std()

        metrics = {
            "macro_f1": macro_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "micro_f1": micro_f1,
            "weighted_f1": weighted_f1,
            "roc_auc": roc_auc,
            "mrr": mrr,
            "per_class_acc_mean": per_class_acc_mean,
            "per_class_acc_std": per_class_acc_std,
        }

    return metrics
