import torch


def compute_topk_accuracies(logits, labels, ks=(1, 3, 5, 10, 20)):
    """
    Top-k accuracy for each k in `ks`, computed off the same predictions so
    the numbers are directly comparable (as opposed to maximising each k
    independently across, e.g., different training epochs).

    logits: (N, C) array-like of per-class scores (probabilities or raw
        logits - only the ranking matters). Column i must correspond to
        class/user index i.
    labels: (N,) array-like of true class indices.

    Returns {f"acc@{k}": float} for each k, capped to the number of classes.
    """
    logits = torch.as_tensor(logits)
    labels = torch.as_tensor(labels, dtype=torch.long)
    n_classes = logits.size(1)

    results = {}
    for k in ks:
        kk = min(k, n_classes)
        top = logits.topk(kk, dim=1).indices
        correct = (top == labels.unsqueeze(1)).any(dim=1)
        results[f"acc@{k}"] = correct.float().mean().item()
    return results


def compute_entropy_stats(probs, eps=1e-12):
    """
    Shannon entropy (nats) of each row of `probs`, a (N, C) array-like of
    per-class probabilities that sum to 1 per row. Column order doesn't
    matter for entropy.

    Returns (mean_entropy, std_entropy) across rows.
    """
    probs = torch.as_tensor(probs, dtype=torch.float64).clamp(min=eps)
    entropy = -(probs * probs.log()).sum(dim=1)
    return entropy.mean().item(), entropy.std().item()
