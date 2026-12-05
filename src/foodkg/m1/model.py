"""M1: R-GCN encoder + level head + DistMult link head. Owner: Member 2.

    model = M1(in_dim=388, hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"])
    h = model(data)                       # [N, hidden], one vector per node
    logits = model.levels(h[m1.dish])     # [num_dishes, 4, 3]
    s = model.link(h[d], h[i])            # DistMult score of (dish, contains, ingredient)
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import RGCNConv

from foodkg.levels import LEVELS, NUTRIENTS

NUM_RELATIONS = 6


class RGCNEncoder(nn.Module):
    """RGCNConv(in -> hidden), ReLU, dropout, then (layers - 1) x RGCNConv(hidden -> hidden)."""

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float,
                 num_relations: int = NUM_RELATIONS):
        super().__init__()
        dims = [in_dim] + [hidden] * layers
        self.convs = nn.ModuleList(
            RGCNConv(dims[k], dims[k + 1], num_relations) for k in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type):
        for k, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if k < len(self.convs) - 1:
                x = self.dropout(torch.relu(x))
        return x


class LevelHead(nn.Module):
    """Linear(hidden, hidden) -> ReLU -> Linear(hidden, 12) -> [n, 4 nutrients, 3 levels]."""

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, len(NUTRIENTS) * len(LEVELS)))

    def forward(self, h):
        return self.net(h).view(-1, len(NUTRIENTS), len(LEVELS))


class DistMultHead(nn.Module):
    """One relation vector r: score(h_d, h_i) = sum(h_d * r * h_i)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.r = nn.Parameter(torch.ones(hidden))

    def forward(self, h_dish, h_ing):
        return (h_dish * self.r * h_ing).sum(-1)


class M1(nn.Module):
    """Encoder + both heads. forward(data) -> h [N, hidden]."""

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.encoder = RGCNEncoder(in_dim, hidden, layers, dropout)
        self.levels = LevelHead(hidden)
        self.link = DistMultHead(hidden)

    def forward(self, data):
        return self.encoder(data.x, data.edge_index, data.edge_type)
