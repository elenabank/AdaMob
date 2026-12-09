import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch_geometric.nn import GCNConv


class TrajEncoder(nn.Module):
    """
    TULER-style unidirectional LSTM encoder.
    Processes left→right, returns last hidden state.
    """

    def __init__(self, input_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=False,  # (seq, batch, features) — like TULER
            bidirectional=False,  # Unidirectional only
            num_layers=1,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths):
        """
        Args:
            x: (batch, seq_len, input_dim)
            lengths: (batch,)

        Returns:
            last_hidden: (batch, hidden_dim)
        """
        # Convert to (seq, batch, features) for LSTM
        x = x.permute(1, 0, 2)  # (seq, batch, input_dim)

        packed = pack_padded_sequence(x, lengths.cpu(), enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out)

        # Extract last output for each trajectory (respecting true length)
        batch_size = outputs.size(1)
        last_outputs = outputs[
            lengths - 1, torch.arange(batch_size, device=outputs.device)
        ]  # (batch, hidden_dim)

        return self.dropout(last_outputs)

    def extract_embeddings(self, x, lengths):
        """Extract sequence embeddings without classification."""
        x = x.permute(1, 0, 2)
        packed = pack_padded_sequence(x, lengths.cpu(), enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out)
        batch_size = outputs.size(1)
        last_outputs = outputs[
            lengths - 1, torch.arange(batch_size, device=outputs.device)
        ]
        return last_outputs  # (batch, hidden_dim)


class S2TULModel(nn.Module):
    """
    S2TUL: Trajectory User Linking with Graph Neural Networks

    Combines:
    - Sequence encoding (TULER-style LSTM)
    - Graph-based trajectory correlation (GCN with edge weights)
    - Trajectory-level embeddings
    """

    def __init__(self, input_dim, hidden_dim, n_classes, n_trajectories, dropout=0.0):
        super().__init__()

        # Sequence encoder: TULER-style unidirectional LSTM
        self.encoder = TrajEncoder(input_dim, hidden_dim, dropout=dropout)

        # Trajectory-level learnable embeddings (separate from sequence)
        self.traj_embedding = nn.Embedding(n_trajectories, hidden_dim)

        # Graph layers (GCN with edge weights, instead of RGCN)
        self.gcn1 = GCNConv(hidden_dim, hidden_dim, add_self_loops=False)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=False)

        self.dropout = nn.Dropout(dropout)

        # Final classifier: takes concatenation of graph + sequence
        self.classifier = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x, lengths, edge_index, edge_weight, traj_indices=None):
        """
        Args:
            x:              (N, seq_len, input_dim) — padded sequences
            lengths:        (N,) — true sequence lengths
            edge_index:     (2, E) — trajectory graph edges
            edge_weight:    (E,) — edge weights (overlap similarity)
            traj_indices:   (N,) — which trajectory IDs (optional)

        Returns:
            logits: (N, n_classes)
        """
        # ---- Sequence Encoding (TULER component) ----
        seq_emb = self.encoder(x, lengths)  # (N, hidden_dim)

        # ---- Graph-Based Encoding (S2TUL component) ----
        # Initialize from trajectory embeddings
        if traj_indices is None:
            # Use all trajectory embeddings
            traj_emb = self.traj_embedding.weight  # (N_all, hidden_dim)
        else:
            # Use subset (if needed for inference)
            traj_emb = self.traj_embedding(traj_indices)  # (N, hidden_dim)

        # First GCN layer with edge weights
        h = self.gcn1(traj_emb, edge_index, edge_weight=edge_weight)
        h = torch.relu(h)
        h = self.dropout(h)

        # Second GCN layer with edge weights
        h = self.gcn2(h, edge_index, edge_weight=edge_weight)
        h = torch.relu(h)
        h = self.dropout(h)

        # ---- Fusion: Concatenate Graph + Sequence ----
        # This allows the model to leverage both modalities
        combined = torch.cat([h, seq_emb], dim=-1)  # (N, hidden_dim*2)

        # Final classification
        logits = self.classifier(combined)  # (N, n_classes)

        return logits

    def extract_embeddings(self, x, lengths):
        """Extract fused embeddings for analysis."""
        seq_emb = self.encoder.extract_embeddings(x, lengths)
        graph_emb = self.traj_embedding.weight
        combined = torch.cat([graph_emb, seq_emb], dim=-1)
        return combined


def build_graph(trajectories):
    """
    Build trajectory-trajectory similarity graph with edge weights.

    Edge weight = Jaccard similarity (intersection / union)
    Only connects trajectories with at least 1 shared POI.

    Args:
        trajectories: List[List[int]] — POI sequences

    Returns:
        edge_index:  (2, E) tensor — [2, num_edges]
        edge_weight: (E,) tensor  — weights in [0, 1]
        edge_type:   (E,) tensor  — relation types (currently all 0)
    """

    trajectory_sets = [set(t) for t in trajectories]
    edges = []
    weights = []
    edge_types = []

    # Check all pairs (upper triangle to avoid duplication, then mirror)
    for i in range(len(trajectories)):
        for j in range(i + 1, len(trajectories)):
            intersection = len(trajectory_sets[i] & trajectory_sets[j])

            # Only connect if trajectories share at least 1 POI
            if intersection >= 4:
                # Compute Jaccard similarity: |A ∩ B| / |A ∪ B|
                union = len(trajectory_sets[i] | trajectory_sets[j])
                jaccard = intersection / union  # [0, 1]

                # Add bidirectional edges
                edges.extend([[i, j], [j, i]])
                weights.extend([jaccard, jaccard])
                edge_types.extend([0, 0])  # Single relation type for now

    if len(edges) == 0:
        # Empty graph (no connections)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros((0,), dtype=torch.float)
        edge_type = torch.zeros((0,), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(weights, dtype=torch.float)
        edge_type = torch.tensor(edge_types, dtype=torch.long)

    num_edges = edge_index.size(1)
    avg_weight = edge_weight.mean() if len(weights) > 0 else 0.0
    density = num_edges / (len(trajectories) * (len(trajectories) - 1))

    print(
        f"Graph built: {num_edges} edges, {len(trajectories)} nodes, "
        f"density={density:.4f}, avg_weight={avg_weight:.4f}"
    )

    return edge_index, edge_weight, edge_type
