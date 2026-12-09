
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TULER(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes, dropout=0.5):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim, hidden_dim, batch_first=False, bidirectional=False, num_layers=1
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, lengths):
        # x: (batch, seq, embed)
        x = x.permute(1, 0, 2)  # (seq, batch, embed)

        packed = pack_padded_sequence(x, lengths.cpu(), enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out)

        batch_size = outputs.size(1)
        last_outputs = outputs[lengths - 1, torch.arange(batch_size)]

        return self.fc(self.dropout(last_outputs))

    def extract_embeddings(self, x, lengths):
        x = x.permute(1, 0, 2)

        packed = pack_padded_sequence(x, lengths.cpu(), enforce_sorted=False)

        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out)

        batch_size = outputs.size(1)

        last_outputs = outputs[lengths - 1, torch.arange(batch_size)]

        return last_outputs  # (batch, hidden_dim)
