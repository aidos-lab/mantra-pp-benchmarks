"""
Residual Gated Graph ConvNets for graph-level prediction.
"""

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

        # The linear maps act row by row, so they run on the nodes before
        # the gather: same values, fewer edge-sized tensors kept for backward.
        gates = torch.sigmoid(self.gate_src(x)[src] + self.gate_dst(x)[dst])
        messages = gates * self.msg_lin(x)[src]

        aggregated = x.new_zeros((x.size(0), messages.size(1)))
        aggregated.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)

        out = self.self_lin(x) + aggregated
        if self.batch_norm:
            out = self.bn(out)
        out = F.relu(out)
        if self.residual:
            out = out + h_in
        return out


class ResidualGatedGCN(nn.Module):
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
    ):
        super().__init__()
        self.pool_method = pool_method
        self.task_level = task_level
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
                for _ in range(n_layers)
            ]
        )
        self.final_linear = head(hidden_channels, out_channels, head_layers)
        self.dropout = dropout

    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        x = self.input_proj(x)
        for layer in self.hidden_layers:
            x = layer(x, edge_index)
        if self.task_level == "graph":
            x = pool(x, batch_idx, self.pool_method)
        else:
            x = target_rows(x, batch, self.task_level)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.final_linear(x)
        return x
