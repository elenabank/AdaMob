import numpy as np
import torch

from Perturbation.privacy_pipeline.metrics import probs_over_anonymity_set_batch


class TulerScorer:
    """Trained TULER model as a scorer.

    - embed(): LSTM hidden state per trajectory (for the anonymity-set clustering)
    - probs_and_entropy() / entropy(): softmax over a set of users and its entropy
    """

    def __init__(self, model, artifacts):
        self.model = model
        self.artifacts = artifacts

    def embed(self, trajectories):
        """(len(trajectories), hidden_dim) array; one forward pass per trajectory (lengths differ)."""
        device = self.artifacts["device"]
        embedding_layer = self.artifacts["embedding_layer"]

        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for traj in trajectories:
                x = torch.LongTensor(traj).unsqueeze(0)
                lengths = torch.LongTensor([len(traj)]).to(device)
                x_emb = embedding_layer(x).to(device)
                emb = self.model.extract_embeddings(x_emb, lengths).cpu().numpy()
                embeddings.append(emb.squeeze(0))
        return np.stack(embeddings)

    def probs_and_entropy(self, trajectories, candidate_user_ids):
        """Returns (probs, entropy) for a batch of equal-length trajectories:
        probs is a list of {user_id: prob} dicts (one per trajectory, softmax
        restricted to candidate_user_ids), entropy is an (N,) array of H(x)."""
        probs = probs_over_anonymity_set_batch(
            self.model,
            self.artifacts["embedding_layer"],
            trajectories,
            candidate_user_ids,
            self.artifacts["device"],
        ).cpu().numpy()
        entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)
        probs_dicts = [
            {uid: float(p) for uid, p in zip(candidate_user_ids, row)} for row in probs
        ]
        return probs_dicts, entropy

    def entropy(self, trajectories, candidate_user_ids):
        _, entropy = self.probs_and_entropy(trajectories, candidate_user_ids)
        return entropy
