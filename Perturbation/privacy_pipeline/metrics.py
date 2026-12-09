import torch
import torch.nn.functional as F


@torch.no_grad()
def probs_over_anonymity_set_batch(
    model, embedding_layer, trajectories, anon_user_ids, device
):
    """Softmax over anon_user_ids for a batch of equal-length trajectories, shape (N, len(anon_user_ids))."""
    model.eval()

    x = torch.LongTensor(trajectories)
    lengths = torch.LongTensor([len(t) for t in trajectories]).to(device)

    x_emb = embedding_layer(x).to(device)
    traj_emb = model.extract_embeddings(x_emb, lengths)
    logits = model.fc(traj_emb)

    anon_logits = logits[:, anon_user_ids]
    return F.softmax(anon_logits, dim=1)
