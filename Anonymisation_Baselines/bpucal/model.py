# Anonymisation_Baselines/bpucal/model.py
"""
Model definitions for BPUCAL (Lun et al., "Resisting TUL attack: balancing
data privacy and utility on trajectory via collaborative adversarial
learning", GeoInformatica 2024, https://doi.org/10.1007/s10707-023-00507-3).

There is no public reference implementation, so this reproduces the
architecture from the paper's equations (Sections 4.1-4.3):

  Trajectory Embedding (TE)              -> Eq. 1-2
  Perturbation Generator (G)             -> Eq. 3-6
  Discriminator (D)                      -> Eq. 8
  Perturbed Trajectory Generation (PTG)  -> Eq. 9

Two adaptations to fit this codebase and to resolve ambiguity in the paper:

- Check-in embedding (Eq. 1, "tanh(Wp*p + bp)" over a one-hot check-in) is
  implemented as a tanh-projection on top of this repo's pretrained
  Word2Vec geohash embeddings (`Utils/embeddings.py`) instead of training a
  one-hot projection from scratch - the pretrained table already gives a
  meaningful geometry over the check-in vocabulary, and reusing it is
  consistent with how every other model in this repo consumes geohash
  tokens.
- The "emphasized perturbation selector" (Eq. 4-6) as written keeps only the
  single largest-magnitude perturbation per trajectory. The paper itself
  reports BPUCAL at several different change ratios (10%-30% of points, see
  Table 1), which a single-point selector cannot produce in one pass. We
  generalise Eq. 4-6 to keep the top `ceil(ratio * length)` positions
  (ranked by perturbation L2 norm) at full strength and damp the rest by
  beta, with ratio=1/length reproducing the literal single-point selector.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TrajectoryEmbedding(nn.Module):
    """Eq. 1-2: check-in embedding + stacked LSTM -> per-timestep trajectory
    representation X. Takes an already-looked-up pretrained check-in
    embedding tensor (not raw vocab indices) as input, matching how the rest
    of this repo uses its frozen Word2Vec table: the lookup happens on CPU
    at the call site (e.g. `artifacts["embedding_layer"](indices.cpu())`)
    and only the resulting dense tensor is moved to this module's device -
    see e.g. Perturbation/privacy_pipeline/trainer.py."""

    def __init__(self, embedding_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.checkin_proj = nn.Linear(embedding_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True
        )
        self.hidden_dim = hidden_dim

    def forward(self, emb, lengths):
        # emb: (batch, seq, embedding_dim), already on this module's device
        h = torch.tanh(self.checkin_proj(emb))  # Eq. 1

        packed = pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)  # Eq. 2
        X, _ = pad_packed_sequence(packed_out, batch_first=True)
        return X  # (batch, seq, hidden_dim)


class PerturbationGenerator(nn.Module):
    """Eq. 3-6: perturbation generator G with the emphasized perturbation
    selector, generalised to a configurable top-k ratio (see module docstring)."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.LeakyReLU()

    def forward(self, X, lengths, ratio, beta):
        R = self.norm(self.mlp(X))
        Q = self.act(R)  # Eq. 3

        mask = self._emphasized_perturbation_mask(Q, lengths, ratio, beta)
        delta = Q * mask.unsqueeze(-1)  # Eq. 4-6
        return delta

    @staticmethod
    def _emphasized_perturbation_mask(Q, lengths, ratio, beta):
        """Per trajectory, keep the top ceil(ratio * length) timesteps (by
        perturbation L2 norm) at full strength (mask=1) and damp the rest by
        beta. Padding positions always get mask=0 so they never contribute."""
        batch, seq_len, _ = Q.shape
        device = Q.device
        magnitude = Q.norm(dim=-1)  # (batch, seq)

        arange = torch.arange(seq_len, device=device).unsqueeze(0)
        valid = arange < lengths.to(device).unsqueeze(1)
        magnitude = magnitude.masked_fill(~valid, float("-inf"))

        mask = torch.full_like(magnitude, beta)
        for b in range(batch):
            k = max(1, int(torch.ceil(ratio * lengths[b].float()).item()))
            k = min(k, int(lengths[b].item()))
            top_idx = torch.topk(magnitude[b], k=k).indices
            mask[b, top_idx] = 1.0
        mask = mask.masked_fill(~valid, 0.0)
        return mask


class Discriminator(nn.Module):
    """Eq. 8: distinguishes original trajectory embeddings X from perturbed
    ones X_hat, per timestep."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.LeakyReLU()
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, X):
        I = self.norm(self.mlp(X))
        h = self.act(I)
        return torch.sigmoid(self.out(h)).squeeze(-1)  # (batch, seq)


class PerturbedTrajectoryGeneration(nn.Module):
    """Eq. 9: decodes a (possibly perturbed) trajectory embedding back into a
    distribution over the check-in vocabulary."""

    def __init__(self, hidden_dim, vocab_size):
        super().__init__()
        self.mlp = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.LeakyReLU()
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, X):
        h = self.act(self.norm(self.mlp(X)))
        return self.out(h)  # logits (batch, seq, vocab_size); softmax via loss/argmax


class TulerGuide(nn.Module):
    """The TUL model used to guide the generator (Section 4.2, "Trajectory-
    User Linking Model"). Per Fig. 2, TULER's stacked LSTM branches directly
    off the trajectory embedding X, so this operates on TE's output space
    rather than re-embedding raw check-ins."""

    def __init__(self, hidden_dim, n_classes, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, X, lengths):
        packed = pack_padded_sequence(
            X, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True)
        last = outputs[torch.arange(outputs.size(0)), lengths - 1]
        return self.fc(self.dropout(last))
