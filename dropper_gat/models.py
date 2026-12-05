"""Graph classifiers: edge-aware GAT and a GCN baseline.

The GAT uses GATConv(edge_dim=...) so the transition-frequency edge feature
is actually used by attention (vanilla GAT would ignore edge weights).
An optional API embedding is concatenated to the continuous node features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool


class GATNet(nn.Module):
    def __init__(self, in_dim, num_apis, emb_dim=16, hidden=64, heads=8,
                 num_classes=2, dropout=0.4, edge_dim=1,
                 use_edge_attr=True, use_api_emb=True):
        super().__init__()
        self.use_edge_attr = use_edge_attr
        self.use_api_emb = use_api_emb
        self.emb = nn.Embedding(num_apis + 1, emb_dim, padding_idx=0) if use_api_emb else None
        self.dropout = dropout
        d0 = in_dim + (emb_dim if use_api_emb else 0)
        ed = edge_dim if use_edge_attr else None
        self.g1 = GATConv(d0, hidden, heads=heads, dropout=dropout, edge_dim=ed)
        self.g2 = GATConv(hidden * heads, hidden, heads=1, concat=True,
                          dropout=dropout, edge_dim=ed)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, data, return_attention=False):
        x = data.x
        if self.use_api_emb:
            x = torch.cat([x, self.emb(data.api_idx)], dim=-1)
        ea = data.edge_attr if self.use_edge_attr else None
        x = F.elu(self.g1(x, data.edge_index, edge_attr=ea))
        x = F.dropout(x, p=self.dropout, training=self.training)
        if return_attention:
            x, att = self.g2(x, data.edge_index, edge_attr=ea,
                             return_attention_weights=True)
            x = F.elu(x)
            z = global_mean_pool(x, data.batch)
            return self.head(z), att
        x = F.elu(self.g2(x, data.edge_index, edge_attr=ea))
        z = global_mean_pool(x, data.batch)
        return self.head(z)


class GCNNet(nn.Module):
    def __init__(self, in_dim, num_apis, emb_dim=16, hidden=64,
                 num_classes=2, dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(num_apis + 1, emb_dim, padding_idx=0)
        self.dropout = dropout
        self.g1 = GCNConv(in_dim + emb_dim, hidden)
        self.g2 = GCNConv(hidden, hidden)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, data):
        x = torch.cat([data.x, self.emb(data.api_idx)], dim=-1)
        ew = data.edge_attr[:, 0] if data.edge_attr is not None else None
        x = F.relu(self.g1(x, data.edge_index, edge_weight=ew))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.g2(x, data.edge_index, edge_weight=ew))
        z = global_mean_pool(x, data.batch)
        return self.head(z)
