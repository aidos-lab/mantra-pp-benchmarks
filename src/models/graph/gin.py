"""Graph Isomorphism Network (GIN).

Xu et al., "How Powerful are Graph Neural Networks?", ICLR 2019
(arXiv:1810.00826), Eq. 4.1: `h_v = MLP((1 + eps) h_v + sum_u h_u)` with
a learned eps (GIN-eps), a 2-layer MLP and BatchNorm on every hidden
layer. Sum aggregation with an MLP update makes GIN as expressive as the
1-WL test, an upper-bound control for the message-passing models on the
triangulation benchmarks.

Deviations, for consistency with the other models of this repository:
the graph readout pools only the final layer (Eq. 4.2 concatenates the
readouts of every layer) with `pool_method`, sum by default as in the
paper's bioinformatics setting, dropout follows every layer, and
residual connections are available.

`GINE` is the same network with edge features, for data that carries
`edge_attr`: Hu et al., "Strategies for Pre-training Graph Neural
Networks", ICLR 2020 (arXiv:1905.12265), in the form of PyTorch
Geometric's `GINEConv`,
`h_v = MLP((1 + eps) h_v + sum_u ReLU(h_u + W e_uv))`. The paper sums
`h_u + e_uv` without the ReLU and treats `v` as a neighbour with a
self-loop feature of its own; every layer has its own linear map `W` of
the edge features, as there.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import MLP, GINConv, GINEConv

from src.models.utils import head, pool, target_rows


class GINLayer(nn.Module):
    """GINConv -> BatchNorm -> ReLU -> Dropout, with an optional residual."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        batch_norm: bool,
        residual: bool,
        dropout: float,
    ):
        super().__init__()
        self.residual = residual
        self.dropout = dropout

        # The 2-layer MLP update of the paper; train_eps learns the
        # self-loop weight (1 + eps).
        mlp = MLP(
            [in_dim, out_dim, out_dim],
            norm="batch_norm" if batch_norm else None,
            plain_last=True,
        )
        self.conv = GINConv(mlp, train_eps=True)
        self.batchnorm_h = (
            nn.BatchNorm1d(out_dim) if batch_norm else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        h = F.relu(self.batchnorm_h(self.conv(x=x, edge_index=edge_index)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        if self.residual:
            h = x + h
        return h


class GIN(nn.Module):
    """GIN with a graph-level or node-level head.

    Parameters
    ----------
    in_channels, hidden_channels, out_channels : int
        Input, hidden and prediction widths; `out_channels` is set from
        the task by `main.py`.
    n_layers : int
        Hidden GIN layers after the input layer.
    residuals, batch_norm : bool
        Residual connections and BatchNorm in the hidden layers.
    dropout : float
        Dropout after every layer.
    pool_method : str
        Graph readout: `'mean'`, `'sum'` or `'max'`.
    task_level : str
        `'graph'` pools before the readout, `'node'` emits one row per
        target row (see `target_rows`).
    head_layers : int
        Hidden layers of the readout (`head`).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        n_layers: int,
        residuals: bool,
        batch_norm: bool,
        dropout: float = 0.5,
        pool_method: str = "sum",
        task_level: str = "graph",
        head_layers: int = 0,
    ):
        super().__init__()
        self.pool_method = pool_method
        self.task_level = task_level

        h = hidden_channels
        self.hidden_layers = nn.ModuleList(
            [GINLayer(in_channels, h, batch_norm, False, dropout)]
            + [
                GINLayer(h, h, batch_norm, residuals, dropout)
                for _ in range(n_layers)
            ]
        )

        self.final_linear = head(h, out_channels, head_layers)

    def forward(self, batch) -> torch.Tensor:
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        for layer in self.hidden_layers:
            x = layer(x, edge_index)

        if self.task_level == "graph":
            x = pool(x, batch_idx, self.pool_method)
        else:
            x = target_rows(x, batch, self.task_level)
        return self.final_linear(x)


class GINELayer(nn.Module):
    """GINEConv -> BatchNorm -> ReLU -> Dropout, with an optional residual."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int,
        batch_norm: bool,
        residual: bool,
        dropout: float,
    ):
        super().__init__()
        self.residual = residual
        self.dropout = dropout

        mlp = MLP(
            [in_dim, out_dim, out_dim],
            norm="batch_norm" if batch_norm else None,
            plain_last=True,
        )
        # edge_dim: GINEConv adds a Linear(edge_dim, in_dim), so that
        # edge_attr can be summed with the neighbour states in the message.
        self.conv = GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
        self.batchnorm_h = (
            nn.BatchNorm1d(out_dim) if batch_norm else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.conv(x=x, edge_index=edge_index, edge_attr=edge_attr)
        h = F.relu(self.batchnorm_h(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        if self.residual:
            h = x + h
        return h


class GINE(nn.Module):
    """GIN with edge features and a graph-level or node-level head.

    Reads `batch.edge_attr`, one row per column of `edge_index`: the
    lattice vector along every edge on the `coordse` chain of the
    Calabi-Yau data, the features `DualGraph` propagates to the dual
    edges on the MANTRA data.

    Parameters
    ----------
    in_channels, hidden_channels, out_channels : int
        Input, hidden and prediction widths; `out_channels` is set from
        the task by `main.py`.
    n_layers : int
        Hidden GINE layers after the input layer.
    residuals, batch_norm : bool
        Residual connections and BatchNorm in the hidden layers.
    edge_channels : int
        Width of `edge_attr`.
    dropout : float
        Dropout after every layer.
    pool_method : str
        Graph readout: `'mean'`, `'sum'` or `'max'`.
    task_level : str
        `'graph'` pools before the readout, `'node'` emits one row per
        target row (see `target_rows`).
    head_layers : int
        Hidden layers of the readout (`head`).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        n_layers: int,
        residuals: bool,
        batch_norm: bool,
        edge_channels: int = 1,
        dropout: float = 0.5,
        pool_method: str = "sum",
        task_level: str = "graph",
        head_layers: int = 0,
    ):
        super().__init__()
        self.pool_method = pool_method
        self.task_level = task_level

        h = hidden_channels
        self.hidden_layers = nn.ModuleList(
            [
                GINELayer(
                    in_channels, h, edge_channels, batch_norm, False, dropout
                )
            ]
            + [
                GINELayer(h, h, edge_channels, batch_norm, residuals, dropout)
                for _ in range(n_layers)
            ]
        )

        self.final_linear = head(h, out_channels, head_layers)

    def forward(self, batch) -> torch.Tensor:
        if "edge_attr" not in batch:
            raise ValueError(
                "GINE reads `edge_attr`, which this representation chain "
                "does not write"
            )
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        for layer in self.hidden_layers:
            x = layer(x, edge_index, batch.edge_attr)

        if self.task_level == "graph":
            x = pool(x, batch_idx, self.pool_method)
        else:
            x = target_rows(x, batch, self.task_level)
        return self.final_linear(x)
