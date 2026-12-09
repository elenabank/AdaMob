# Generalizability/ScaleTUL/privacy_pipeline/model.py
#
# ScaleTUL networks (Zhang et al., "Scalable Trajectory-User Linking with
# Dual-Stream Representation Networks", AAAI 2025), adapted from
# ScalableTUL-main/ScaleTUL_code/{model.py, projection.py, predictor.py}.
#
# The architecture is kept as close to the original as possible. Deviations
# (all marked with "DEVIATION" below):
#   1. No category embedding - our data has no POI categories. In the
#      original, the token embedding is poi_emb + category_emb; here it is
#      poi_emb alone.
#   2. Location embeddings can either be learned from scratch (original,
#      embedding_mode="learned") or taken from our frozen pretrained
#      word2vec embeddings (embedding_mode="pretrained"), see PoiEmbedding.
#   3. The Mamba branch reads the output at each trajectory's *last real
#      point* instead of the last position of the padded batch, see
#      single_Mamba.forward.
#   4. mamba_ssm is imported lazily, so that importing this module (e.g. from
#      the run_all_models_* scripts) doesn't fail on machines without it.

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence


# Index 0 is padding throughout ScaleTUL (padding_idx=0 in every embedding,
# zero-padding in the collate functions). Our location indices from
# key_to_index are therefore shifted by +1 in data.py, so location i in the
# vocabulary is token i+1 here.
PAD = 0


class PoiEmbedding(nn.Module):
    """
    Location (POI) embedding with two modes.

    embedding_mode="learned" (original ScaleTUL, default):
        nn.Embedding(vocab_size+1, embed_size, padding_idx=0), trained from
        scratch. Each branch (LSTM / Mamba) owns its own table, exactly as in
        the original where LstmTimeAwareEmbedding and MambaTimeAwareEmbedding
        each create their own poi_embed.

    embedding_mode="pretrained" (our option, for comparison with TULER/S2TUL):
        The frozen word2vec embeddings from artifacts["embedding_layer"],
        followed by a trainable Linear layer mapping their dimension to
        ScaleTUL's embed_size (the two dimensions differ, e.g. 100 vs 512).
        The table is stored as a non-persistent *buffer* rather than an
        nn.Embedding for two reasons:
          - the original model calls self.apply(_init_weight) in several
            modules, which re-initialises every nn.Embedding it finds with
            xavier_normal_. A buffer is invisible to that, so the pretrained
            weights can't be overwritten by accident;
          - persistent=False keeps the (large, fixed) table out of
            state_dict()/model.pt; it can always be rebuilt from the
            embeddings file.
    """

    def __init__(self, embed_size, vocab_size, embedding_mode="learned", pretrained_weight=None):
        super().__init__()
        self.embedding_mode = embedding_mode
        if embedding_mode == "learned":
            self.embed = nn.Embedding(vocab_size + 1, embed_size, padding_idx=PAD)
        elif embedding_mode == "pretrained":
            if pretrained_weight is None:
                raise ValueError("embedding_mode='pretrained' needs pretrained_weight")
            # pretrained_weight: (vocab_size, d) in key_to_index order. Prepend
            # a zero row so that token 0 = padding and token i+1 = location i,
            # matching the +1 shift in data.py.
            table = torch.cat([torch.zeros(1, pretrained_weight.size(1)), pretrained_weight.float()], dim=0)
            self.register_buffer("table", table, persistent=False)
            self.proj = nn.Linear(pretrained_weight.size(1), embed_size)
        else:
            raise ValueError(f"Unknown embedding_mode: {embedding_mode!r} (use 'learned' or 'pretrained')")

    def forward(self, poi_seq):
        if self.embedding_mode == "learned":
            return self.embed(poi_seq)
        return self.proj(F.embedding(poi_seq, self.table))


class TemporalEncoding(nn.Module):
    """Unchanged from the original: learnable cosine encoding of the raw unix timestamp."""

    def __init__(self, embed_size):
        super().__init__()
        self.w = nn.Parameter((torch.from_numpy(1 / 10 ** np.linspace(0, 9, embed_size))).float(), requires_grad=True)
        self.b = nn.Parameter(torch.zeros(embed_size).float(), requires_grad=True)
        self.div = math.sqrt(1. / (embed_size * 2))

    def forward(self, x, **kwargs):
        timestamp = kwargs['time_seq']  # (batch, seq_len), unix seconds
        time_encode = torch.cos(timestamp.unsqueeze(-1) * self.w.reshape(1, 1, -1) + self.b.reshape(1, 1, -1))
        return self.div * time_encode


def _init_weight(module):
    # Same initialisation as the original (_init_weight in each module).
    if isinstance(module, nn.Embedding):
        nn.init.xavier_normal_(module.weight)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)


class LstmTimeAwareEmbedding(nn.Module):
    """
    Original: dropout(tanh(fc([poi_emb + category_emb ; hour_emb]))).
    DEVIATION: no category embedding, so token_emb = poi_emb.
    """

    def __init__(self, embed_size, vocab_size, embedding_mode="learned", pretrained_weight=None):
        super().__init__()
        self.embed_size = embed_size
        self.poi_embed = PoiEmbedding(embed_size, vocab_size, embedding_mode, pretrained_weight)
        self.hour_embed = nn.Embedding(24 + 1, int(embed_size / 4), padding_idx=PAD)
        self.fc = nn.Linear(embed_size + int(embed_size / 4), embed_size)
        self.dropout = nn.Dropout(0.1)
        self.tanh = nn.Tanh()
        self.apply(_init_weight)

    def forward(self, poi_seq, hour_seq):
        token_emb = self.poi_embed(poi_seq)
        hour_emb = self.hour_embed(hour_seq)
        return self.dropout(self.tanh(self.fc(torch.cat([token_emb, hour_emb], dim=-1))))


class MambaTimeAwareEmbedding(nn.Module):
    """
    Original: dropout(tanh(fc([poi_emb + category_emb ; hour_emb])) + temporal_encoding).
    DEVIATION: no category embedding, so token_emb = poi_emb.
    """

    def __init__(self, encoding_layer, embed_size, vocab_size, embedding_mode="learned", pretrained_weight=None):
        super().__init__()
        self.embed_size = embed_size
        self.encoding_layer = encoding_layer
        self.poi_embed = PoiEmbedding(embed_size, vocab_size, embedding_mode, pretrained_weight)
        self.hour_embed = nn.Embedding(24 + 1, int(embed_size / 4), padding_idx=PAD)
        self.fc = nn.Linear(embed_size + int(embed_size / 4), embed_size)
        self.dropout = nn.Dropout(0.1)
        self.tanh = nn.Tanh()
        self.apply(_init_weight)

    def forward(self, poi_seq, hour_seq, **kwargs):
        token_emb = self.poi_embed(poi_seq)
        hour_emb = self.hour_embed(hour_seq)
        pos_embed = self.encoding_layer(poi_seq, **kwargs)
        return self.dropout(self.tanh(self.fc(torch.cat([token_emb, hour_emb], dim=-1)) + pos_embed))


class LSTMEncoder(nn.Module):
    """Unchanged from the original (apart from the dropped category input)."""

    def __init__(self, LSTM_embed, hidden_size):
        super().__init__()
        self.embed_size = LSTM_embed.embed_size
        self.LSTM_embed = LSTM_embed
        # dropout=0.1 with num_layers=1 has no effect and makes PyTorch emit a
        # warning; kept as in the original.
        self.lstm = nn.LSTM(input_size=self.embed_size, hidden_size=hidden_size, batch_first=True,
                            num_layers=1, bidirectional=True, dropout=0.1)
        self.LSTM_fc = nn.Linear(hidden_size * 2, self.embed_size)
        self.apply(self._init_weight)

    @staticmethod
    def _init_weight(module):
        _init_weight(module)
        if isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    nn.init.constant_(param.data, 0)

    def forward(self, poi_seq, hour_seq, len_seq):
        token_emb = self.LSTM_embed(poi_seq, hour_seq)
        token_packed = pack_padded_sequence(token_emb, len_seq.cpu(), batch_first=True, enforce_sorted=False)
        _, (poi_hidden, _) = self.lstm(token_packed)
        # concatenate the last forward and backward hidden states
        LSTM_output = torch.cat([poi_hidden[-2, :, :], poi_hidden[-1, :, :]], dim=1)
        return self.LSTM_fc(LSTM_output)


class single_Mamba(nn.Module):
    """Mamba branch. Same hyperparameters as the original (d_state=128, d_conv=2, expand=2)."""

    def __init__(self, Mamba_embed, hidden_size, d_state=128, d_conv=2, expand=2):
        super().__init__()
        # DEVIATION (technical only): imported here instead of at module level,
        # so the rest of the codebase can import this file without mamba_ssm
        # installed. mamba_ssm needs an NVIDIA GPU + CUDA; it has no CPU path.
        try:
            from mamba_ssm import Mamba
        except ImportError as e:
            raise ImportError(
                "ScaleTUL needs the 'mamba-ssm' package (and a CUDA GPU). "
                "The original was developed with mamba-ssm==1.2.0.post1 and torch==2.0.1+cu117."
            ) from e
        self.embed_size = Mamba_embed.embed_size
        self.Mamba_embed = Mamba_embed
        self.encoder = Mamba(d_model=self.embed_size, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, poi_seq, hour_seq, time_seq, len_seq):
        hidden_states = self.Mamba_embed(poi_seq, hour_seq, time_seq=time_seq)
        Mamba_output = self.encoder(hidden_states)  # (batch, seq_len, embed)

        # DEVIATION: the original takes Mamba_output[:, -1, :], i.e. the last
        # position of the *padded* batch. For every trajectory shorter than the
        # longest one in its batch, that position is padding, so its
        # representation additionally depends on how much padding the batch
        # happened to need. Mamba is causal, so the output at position len-1
        # summarises exactly the real points - we take that instead.
        last_idx = (len_seq - 1).clamp(min=0).to(Mamba_output.device)
        batch_idx = torch.arange(Mamba_output.size(0), device=Mamba_output.device)
        return Mamba_output[batch_idx, last_idx, :]


class TulNet(nn.Module):
    """Dual-stream encoder, unchanged: alph * LSTM + (1 - alph) * Mamba, all L2-normalised."""

    def __init__(self, LSTM_encoder, Mamba_encoder, embed_size):
        super().__init__()
        self.LSTM_encoder = LSTM_encoder
        self.Mamba_encoder = Mamba_encoder
        self.embed_size = embed_size
        self.alph = nn.Parameter(torch.tensor([0.8]), requires_grad=True)

    def forward(self, poi_seq, hour_seq, len_seq, time_seq):
        LSTM_output = F.normalize(self.LSTM_encoder(poi_seq, hour_seq, len_seq), dim=-1)
        Mamba_output = F.normalize(self.Mamba_encoder(poi_seq, hour_seq, time_seq, len_seq), dim=1)
        output = self.alph * LSTM_output + (1 - self.alph) * Mamba_output
        return F.normalize(output, dim=1)


class ProjectionLayer(nn.Module):
    """Unchanged: stage-1 projection head (embed_size -> embed_size/2) for the contrastive loss."""

    def __init__(self, embed_size):
        super().__init__()
        self.projection = nn.Linear(embed_size, int(embed_size / 2))

    def forward(self, x):
        return self.projection(x)


class PredictorLayer(nn.Module):
    """Unchanged: stage-2 MLP mapping an encoding onto the user-prototype space (embed_size/2)."""

    def __init__(self, embed_size):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_size, embed_size * 2),
            nn.ReLU(),
            nn.Linear(embed_size * 2, embed_size),
            nn.ReLU(),
            nn.Linear(embed_size, int(embed_size / 2)),
        )

    def forward(self, x):
        return self.fc(x)


def build_encoder(config, vocab_size, pretrained_weight=None):
    """
    Builds TulNet exactly as main.py does (LSTM hidden = Mamba hidden =
    embed_size*2), minus nn.DataParallel: our pipeline runs on a single device,
    and DataParallel would only change parameter names (the 'module.' prefix).
    """
    embed_size = config["embed_size"]
    mode = config["embedding_mode"]

    lstm_embedding = LstmTimeAwareEmbedding(embed_size, vocab_size, mode, pretrained_weight)
    lstm_encoder = LSTMEncoder(lstm_embedding, embed_size * 2)

    temporal_encoding = TemporalEncoding(embed_size)
    mamba_embedding = MambaTimeAwareEmbedding(temporal_encoding, embed_size, vocab_size, mode, pretrained_weight)
    mamba_encoder = single_Mamba(mamba_embedding, embed_size * 2)

    return TulNet(lstm_encoder, mamba_encoder, embed_size)
