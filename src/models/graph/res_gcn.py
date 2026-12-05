"""
Residual Gated Graph ConvNets for graph-level prediction.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn

from src.models.utils import head, pool, target_rows


class ResidualGatedGCNConfig(BaseModel):
    hidden_channels: int = 128
    n_layers: int = 5
    in_channels: int = 1
    out_channels: int = 5
    batch_norm: bool = True
    residuals: bool = True
    dropout: float = 0.5


class ResidualGatedGCNLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        batch_norm: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        self.batch_norm = batch_norm
        self.residual = residual and (in_dim == out_dim)

        self.self_lin = nn.Linear(in_dim, out_dim, bias=True)
        self.msg_lin = nn.Linear(in_dim, out_dim, bias=False)
        self.gate_src = nn.Linear(in_dim, out_dim, bias=True)
        self.gate_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        h_in = x

        src_feat = x[src]
        dst_feat = x[dst]
        gates = torch.sigmoid(self.gate_src(src_feat) + self.gate_dst(dst_feat))
        messages = gates * self.msg_lin(src_feat)

        aggregated = x.new_zeros((x.size(0), messages.size(1)))
        aggregated.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)

        out = self.self_lin(x) + aggregated
        if self.batch_norm:
            out = self.bn(out)
        out = F.relu(out)
        if self.residual:
            out = out + h_in
        return out


def rank_relations(rank: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Relation of every edge of a Hasse diagram.

    The message from a simplex of rank r to a coface gets relation 2r,
    the message back 2r + 1.
    """
    source, target = rank[edge_index[0]], rank[edge_index[1]]
    if not torch.all((source - target).abs() == 1):
        raise ValueError(
            "edges must join adjacent ranks; the Hasse chain needs "
            "rank_feature=True and the model its max_rank"
        )
    return 2 * torch.minimum(source, target) + (source > target)


class RankGatedGCNLayer(nn.Module):
    """`ResidualGatedGCNLayer` on a Hasse diagram with typed weights.

    Every boundary and coboundary map has its own message and gate
    weights and every rank its own self weight, as in message passing
    on a simplicial complex without upper and lower adjacencies. With
    the weights tied it is `ResidualGatedGCNLayer`.
    """

    def __init__(
        self,
        dim: int,
        max_rank: int,
        batch_norm: bool = True,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.batch_norm = batch_norm
        self.residual = residual
        relations = range(2 * max_rank)
        self.self_lin = nn.ModuleList(
            nn.Linear(dim, dim) for _ in range(max_rank + 1)
        )
        self.msg_lin = nn.ModuleList(
            nn.Linear(dim, dim, bias=False) for _ in relations
        )
        self.gate_src = nn.ModuleList(nn.Linear(dim, dim) for _ in relations)
        self.gate_dst = nn.ModuleList(
            nn.Linear(dim, dim, bias=False) for _ in relations
        )
        self.bn = nn.BatchNorm1d(dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        rank: torch.Tensor,
        relation: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros_like(x)
        for r, lin in enumerate(self.self_lin):
            out[rank == r] = lin(x[rank == r])
        typed = zip(self.msg_lin, self.gate_src, self.gate_dst)
        for r, (msg, gate_src, gate_dst) in enumerate(typed):
            src, dst = edge_index[:, relation == r]
            gates = torch.sigmoid(gate_src(x[src]) + gate_dst(x[dst]))
            out.index_add_(0, dst, gates * msg(x[src]))
        if self.batch_norm:
            out = self.bn(out)
        out = F.relu(out)
        return out + x if self.residual else out


class ResidualGatedGCN(nn.Module):
    """Residual gated graph network.

    Parameters
    ----------
    max_rank : int or None
        Highest rank of a Hasse diagram whose nodes end in the one-hot of
        their rank (`HasseDiagram(rank_feature=True)`). When set, the
        layers are `RankGatedGCNLayer`; `None` shares the weights over
        all edges.
    """

    def __init__(
        self,
        hidden_channels: int = 128,
        n_layers: int = 5,
        in_channels: int = 1,
        out_channels: int = 5,
        batch_norm: bool = True,
        residuals: bool = True,
        dropout: float = 0.5,
        pool_method: str = "mean",
        task_level: str = "graph",
        head_layers: int = 0,
        max_rank: Optional[int] = None,
    ):
        super().__init__()
        self.pool_method = pool_method
        self.task_level = task_level
        self.max_rank = max_rank
        self.input_proj = nn.Linear(
            in_channels, hidden_channels
        )
        self.hidden_layers = nn.ModuleList(
            [
                ResidualGatedGCNLayer(
                    in_dim=hidden_channels,
                    out_dim=hidden_channels,
                    batch_norm=batch_norm,
                    residual=residuals,
                )
                if max_rank is None
                else RankGatedGCNLayer(
                    hidden_channels, max_rank, batch_norm, residuals
                )
                for _ in range(n_layers)
            ]
        )
        self.final_linear = head(hidden_channels, out_channels, head_layers)
        self.dropout = dropout

    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        typed = ()
        if self.max_rank is not None:
            rank = x[:, -(self.max_rank + 1) :].argmax(dim=1)
            typed = (rank, rank_relations(rank, edge_index))
        x = self.input_proj(x)
        for layer in self.hidden_layers:
            x = layer(x, edge_index, *typed)
        if self.task_level == "graph":
            x = pool(x, batch_idx, self.pool_method)
        else:
            x = target_rows(x, batch, self.task_level)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.final_linear(x)
        return x
