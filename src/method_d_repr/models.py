"""Learned encoders for the Method 3.1 representation panel (SPEC v2 §5).

Two architectures over the SAME argument-enriched tokens (category:predicate):
  * BiGRU over the collapsed token sequence (seq_gru);
  * SAGE / GAT over the per-sample token-transition graph (graph_sage/gat).

Neither has been run on this corpus: the manuscript LSTM used raw truncated API
names, the RF baseline is not a learned sequence model, and A′ is rules. The
question is whether learning over the argument-enriched stream recovers anything
n-grams miss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BiGRU(nn.Module):
    """Bidirectional GRU + mean/max pool + MLP head over token ids."""

    def __init__(self, vocab: int, emb: int = 48, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab + 1, emb, padding_idx=0)   # 0 = pad
        self.gru = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(4 * hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x, lengths):
        # x: [B, T] long (1-based token ids; 0 = pad). lengths: [B] true lengths.
        e = self.emb(x)
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)   # [B, T, 2H]
        mask = (x != 0).unsqueeze(-1)                                       # [B, T, 1]
        summed = (out * mask).sum(1)
        mean = summed / mask.sum(1).clamp(min=1)
        neg_inf = torch.finfo(out.dtype).min
        mx = out.masked_fill(~mask, neg_inf).max(1).values
        return self.head(torch.cat([mean, mx], dim=-1))


class TokenGraphNet(nn.Module):
    """SAGE or GAT over the token-transition graph, learned node embedding."""

    def __init__(self, vocab: int, conv: str = "sage", emb: int = 48,
                 hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool
        self.emb = nn.Embedding(vocab, emb)
        self._pool = global_mean_pool
        if conv == "sage":
            self.c1 = SAGEConv(emb, hidden)
            self.c2 = SAGEConv(hidden, hidden)
        elif conv == "gat":
            self.c1 = GATConv(emb, hidden, heads=4, concat=False)
            self.c2 = GATConv(hidden, hidden, heads=1, concat=False)
        else:
            raise ValueError(conv)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2)

    def forward(self, data):
        x = self.emb(data.x.squeeze(-1))
        x = torch.relu(self.c1(x, data.edge_index))
        x = self.drop(x)
        x = torch.relu(self.c2(x, data.edge_index))
        return self.head(self._pool(x, data.batch))
