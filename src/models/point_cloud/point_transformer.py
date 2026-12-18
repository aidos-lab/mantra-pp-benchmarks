"""Point Transformer over a set of points with coordinates.

Zhao et al., "Point Transformer", ICCV 2021 (arXiv:2012.09164): vector
self-attention over the k nearest neighbours with a learned encoding of
the relative positions (Eq. 3 and 4, PyTorch Geometric's
`PointTransformerConv`), in residual blocks, between transitions that
sample the points down and interpolate them back up (Section 3.5).

Deviations from the paper:

- Two transitions down instead of four: a set here has about 180 points.
- LayerNorm instead of BatchNorm, as in the rest of this repository.
- Points as far as the k-th neighbour are kept (`knn_with_ties`).
- The rows of a set are sorted before the sampling, so the output does
  not depend on their order.
- The sampling rounds up, so every stage keeps a point of every set.
- The graph readout sums by default; the paper averages.

Left open by the paper's text and taken from the code of its first
author (github.com/POSTECH-CVLab/point-transformer): the normalisation
and ReLU placement in the block, the coordinates among the input
features, the relative coordinates in the transition down, and the
interpolation over the three nearest points by inverse distance, summed
with the skip features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import PointTransformerConv, fps
from torch_geometric.utils import scatter, to_dense_batch

from src.models.utils import head, mlp, pool, target_rows


def knn_with_ties(
    pos: torch.Tensor,
    batch: torch.Tensor,
    k: int,
    query: torch.Tensor | None = None,
    query_batch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pair every query point with the `k` points of its set nearest to
    it and with every point as far as the last of them.

    Keeping the ties makes the pairs independent of the order of the
    rows, which a search that stops at `k` is not on lattice points. A
    set of at most `k` points is paired completely. The distances of a
    whole set are held at once, `queries x points` per set.

    Parameters
    ----------
    pos : torch.Tensor
        Positions, of shape `(points, dim)`.
    batch : torch.Tensor
        Set of every point, sorted as in a PyG batch.
    k : int
        Neighbours of a query point before ties.
    query, query_batch : torch.Tensor, optional
        Positions and sets of the query points; the points themselves
        when left out, each of which is then its own nearest neighbour.

    Returns
    -------
    torch.Tensor
        Neighbour and query point of every pair, of shape `(2, pairs)`.
    """
    dense, mask = to_dense_batch(pos, batch)
    if query is None:
        query_dense, query_mask = dense, mask
    else:
        query_dense, query_mask = to_dense_batch(query, query_batch)
    pair = query_mask[:, :, None] & mask[:, None, :]
    if dense.shape[1] > k:
        # One coordinate at a time: the differences of all of them at
        # once would be `dim` times the size of the distance matrix.
        dist2 = sum(
            (query_dense[:, :, None, c] - dense[:, None, :, c]).pow(2)
            for c in range(dense.shape[2])
        )
        dist2 = dist2.masked_fill(~pair, float("inf"))
        pair &= dist2 <= dist2.kthvalue(k, dim=2, keepdim=True).values
    set_idx, point, neighbour = pair.nonzero(as_tuple=True)
    size, query_size = mask.sum(1), query_mask.sum(1)
    first = size.cumsum(0) - size  # first point of every set
    query_first = query_size.cumsum(0) - query_size
    return torch.stack([neighbour + first[set_idx], point + query_first[set_idx]])


class PointTransformerBlock(nn.Module):
    """Linear -> Point Transformer layer -> Linear, plus the input.

    Parameters
    ----------
    channels : int
        Width of the point features.
    pos_channels : int
        Dimension of the positions.
    """

    def __init__(self, channels: int, pos_channels: int):
        super().__init__()
        self.linear_in = nn.Linear(channels, channels, bias=False)
        self.norm_in = nn.LayerNorm(channels)
        # The pairs of `knn_with_ties` hold every point with itself;
        # PyG's default `pos_nn` is built for three dimensions.
        self.conv = PointTransformerConv(
            channels,
            channels,
            pos_nn=nn.Sequential(
                nn.Linear(pos_channels, pos_channels),
                nn.ReLU(),
                nn.Linear(pos_channels, channels),
            ),
            attn_nn=nn.Sequential(
                nn.Linear(channels, channels),
                nn.ReLU(),
                nn.Linear(channels, channels),
            ),
            add_self_loops=False,
        )
        self.norm_conv = nn.LayerNorm(channels)
        self.linear_out = nn.Linear(channels, channels, bias=False)
        self.norm_out = nn.LayerNorm(channels)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        h = F.relu(self.norm_in(self.linear_in(x)))
        h = F.relu(self.norm_conv(self.conv(h, pos, edge_index)))
        return F.relu(x + self.norm_out(self.linear_out(h)))


class TransitionDown(nn.Module):
    """Keep a share of the points and give each the maximum over its
    neighbourhood of a linear map of features and relative positions.

    Farthest point sampling keeps `ceil(ratio * n)` points of a set of
    `n`, so every set keeps a point. It starts at the first row of a set
    and breaks ties by the order of the rows, which `PointTransformer`
    sorts first.

    Parameters
    ----------
    in_channels, out_channels : int
        Widths of the features before and after.
    pos_channels : int
        Dimension of the positions.
    ratio : float
        Share of the points that is kept.
    k : int
        Neighbours of a kept point (`knn_with_ties`).
    """

    def __init__(
        self, in_channels: int, out_channels: int, pos_channels: int, ratio: float, k: int
    ):
        super().__init__()
        self.ratio = ratio
        self.k = k
        self.linear = nn.Linear(in_channels + pos_channels, out_channels, bias=False)
        self.norm = nn.LayerNorm(out_channels)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = fps(pos, batch, ratio=self.ratio, random_start=False)
        kept, kept_batch = pos[idx], batch[idx]
        src, dst = knn_with_ties(pos, batch, self.k, kept, kept_batch)
        h = torch.cat([pos[src] - kept[dst], x[src]], dim=1)
        h = F.relu(self.norm(self.linear(h)))
        return pool(h, dst, "max"), kept, kept_batch


class TransitionUp(nn.Module):
    """Sum of a map of the skip features and of the coarser features
    interpolated to the finer points.

    The interpolation weighs the three nearest coarser points, and those
    as far as the third, by their inverse distance, as the authors' code
    does; a finer point that was kept takes its own coarser feature.

    Parameters
    ----------
    in_channels, out_channels : int
        Widths of the coarser and of the finer features.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.coarse_nn = mlp([in_channels, out_channels])
        self.skip_nn = mlp([out_channels, out_channels])

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        x_skip: torch.Tensor,
        pos_skip: torch.Tensor,
        batch_skip: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = knn_with_ties(pos, batch, 3, pos_skip, batch_skip)
        weight = 1.0 / ((pos[src] - pos_skip[dst]).norm(dim=1, keepdim=True) + 1e-8)
        size = x_skip.shape[0]
        x = scatter(weight * self.coarse_nn(x)[src], dst, 0, dim_size=size, reduce="sum")
        return self.skip_nn(x_skip) + x / scatter(weight, dst, 0, dim_size=size, reduce="sum")


class PointTransformer(nn.Module):
    """Point Transformer over a batch of point sets.

    The encoder is an embedding and `n_layers` blocks on all points,
    then per entry of `ratios` a transition down and `n_layers` blocks
    on the points it keeps, at twice the width (Figure 3). The graph
    level pools the last stage. The per-point levels add the decoder: a
    shared MLP and `n_layers` blocks on the last stage, then per
    transition, in reverse, a transition up and `n_layers` blocks.

    The rows are put in an order of their own before the sampling, so
    the output does not depend on the order of the points in a set.

    Parameters
    ----------
    in_channels : int
        Width of a point's row.
    hidden_channels : int
        Width of the first stage; every transition down doubles it.
    out_channels : int
        Prediction width; set from the task by `main.py`.
    n_layers : int
        Residual Point Transformer blocks per stage.
    ratios : list of float
        Share of the points every transition down keeps (a quarter in
        the paper, which has four transitions).
    k : int
        Neighbours of a point in the blocks and of a kept point in the
        transitions down (`knn_with_ties`).
    dropout : float
        Dropout after every block.
    pos_channels : int or None
        Leading columns that are the position of a point. The whole row
        is the input feature of a point whatever the value; `None` takes
        every column as the position.
    pool_method : str
        Graph readout over the points of the last stage: `'sum'`,
        `'mean'` (the paper) or `'max'`.
    task_level : str
        `'graph'` for one prediction per set, otherwise one per target
        row (see `target_rows`).
    head_layers : int
        Hidden layers of the readout (`head`).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        out_channels: int = 1,
        n_layers: int = 1,
        ratios=(0.25, 0.25),
        k: int = 16,
        dropout: float = 0.0,
        pos_channels: int | None = None,
        pool_method: str = "sum",
        task_level: str = "graph",
        head_layers: int = 0,
    ):
        super().__init__()
        self.k = k
        self.dropout = dropout
        self.pool_method = pool_method
        self.task_level = task_level
        pos = in_channels if pos_channels is None else pos_channels
        self.pos_channels = pos
        widths = [hidden_channels * 2**i for i in range(len(ratios) + 1)]
        # The decoder has the stages of the encoder, coarsest first.
        stages = widths if task_level == "graph" else widths + widths[::-1]
        blocks = [
            nn.ModuleList([PointTransformerBlock(c, pos) for _ in range(n_layers)])
            for c in stages
        ]

        self.embed = mlp([in_channels, widths[0]])
        self.downs = nn.ModuleList(
            [
                TransitionDown(c_in, c_out, pos, ratio, k)
                for c_in, c_out, ratio in zip(widths, widths[1:], ratios)
            ]
        )
        self.encoder = nn.ModuleList(blocks[: len(widths)])
        if task_level == "graph":
            self.final_linear = head(widths[-1], out_channels, head_layers)
        else:
            self.bottleneck = mlp([widths[-1], widths[-1]])
            self.ups = nn.ModuleList(
                [
                    TransitionUp(c_in, c_out)
                    for c_in, c_out in zip(widths[:0:-1], widths[-2::-1])
                ]
            )
            self.decoder = nn.ModuleList(blocks[len(widths) :])
            self.final_linear = head(widths[0], out_channels, head_layers)

    def forward(self, batch) -> torch.Tensor:
        # Sort the rows of every set by distance from the origin, then by
        # their entries: the sampling then sees the same order, and
        # starts at the same point, however the set is stored.
        order = torch.arange(batch.x.shape[0], device=batch.x.device)
        norm2 = batch.x[:, : self.pos_channels].pow(2).sum(1)
        for key in [*batch.x.unbind(1)[::-1], norm2, batch.batch]:
            order = order[key[order].argsort(stable=True)]
        rows, b = batch.x[order], batch.batch
        pos = rows[:, : self.pos_channels]

        x = self.embed(rows)
        stages = []
        for i, blocks in enumerate(self.encoder):
            if i > 0:
                x, pos, b = self.downs[i - 1](x, pos, b)
            edge_index = knn_with_ties(pos, b, self.k)
            for block in blocks:
                x = F.dropout(block(x, pos, edge_index), self.dropout, self.training)
            stages.append((x, pos, b, edge_index))
        if self.task_level == "graph":
            return self.final_linear(pool(x, b, self.pool_method))

        x = self.bottleneck(x)
        for i, blocks in enumerate(self.decoder):
            if i > 0:
                x_skip, pos_skip, b_skip, edge_index = stages[-1 - i]
                x = self.ups[i - 1](x, pos, b, x_skip, pos_skip, b_skip)
                pos, b = pos_skip, b_skip
            for block in blocks:
                x = F.dropout(block(x, pos, edge_index), self.dropout, self.training)
        x = x[order.argsort()]
        return self.final_linear(target_rows(x, batch, self.task_level))
