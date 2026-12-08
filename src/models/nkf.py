"""Neural k-forms on the simplices of a triangulation.

Maggs, Hacker and Rieck, "Simplicial Representation Learning with Neural
k-Forms", ICLR 2024. A k-form on R^n assigns to a point `x` a vector
`psi(x)` with one entry per k-element subset of the coordinates, and its
integral over a k-simplex with vertices `p_0, ..., p_k` is

    int_sigma omega = int_{Delta^k} <psi(x(lambda)), m> d lambda,

where `m` holds the k x k minors of the matrix with the rows
`p_i - p_0`. `psi` is an MLP with `n_forms` outputs per minor, so each
simplex gets `n_forms` integrals. A 0-form is a function, and its
integral over a vertex is its value there.

The integral changes sign with the order of the vertices. The integrals
are therefore squared before they are summed over the simplices of a
sample, which leaves the model independent of the vertex labels. The
sums of the ranks up to `max_rank` are concatenated: 0 reads the point
set, 1 adds the edges, and so on up to the full triangulation.

At node level a point is predicted from an embedding of its coordinates
concatenated with the embedding of the sample, as in `DECT`.
"""

import math
from itertools import combinations

import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from src.models.utils import head, mlp, target_rows


def quadrature(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rule of degree 2 on the simplex of dimension `rank`.

    Returns
    -------
    nodes : torch.Tensor, shape (rank + 1, rank + 1)
        Barycentric coordinates of the nodes, one node per row.
    weights : torch.Tensor, shape (rank + 1,)
        Equal weights that sum to the volume `1 / rank!`.
    """
    # Stroud's T_n 2-1: every node sits at `far` from one vertex's facet
    # and at `near` from the others. Rank 1 gives the two Gauss points.
    root = math.sqrt(rank + 2)
    near = (rank + 2 - root) / ((rank + 1) * (rank + 2))
    far = (rank + 2 + rank * root) / ((rank + 1) * (rank + 2))
    nodes = torch.full((rank + 1, rank + 1), near).fill_diagonal_(far)
    weights = torch.full((rank + 1,), 1 / ((rank + 1) * math.factorial(rank)))
    return nodes, weights


class NeuralKForms(nn.Module):
    """One set of neural k-forms per rank, squared integrals and a readout.

    Reads the coordinates in `batch.x` and, for `max_rank >= 1`, the
    simplices in `batch.faces_index_<rank>` (`src.transforms.FaceIndex`).

    Parameters
    ----------
    in_channels : int
        Dimension of the coordinates.
    out_channels : int
        Prediction width; set from the task by `main.py`.
    n_forms : int
        Forms per rank.
    radius : float
        Coordinate unit: the coordinates are divided by it, which keeps
        the volumes in the minors of order one.
    max_rank : int
        Highest rank of the simplices that are integrated over.
    hidden_channels : int
        Width of the form networks and of the readout.
    dropout : float
        Dropout in the readout.
    task_level : str
        `'graph'` for one prediction per sample; `'node'`, `'triangle'`
        or `'candidate'` for one per row of `target_rows`.
    head_layers : int
        Hidden layers of the readout (`head`).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_forms: int = 32,
        radius: float = 8.0,
        max_rank: int = 4,
        hidden_channels: int = 128,
        dropout: float = 0.0,
        task_level: str = "graph",
        head_layers: int = 0,
    ):
        super().__init__()
        if task_level not in ("graph", "node", "triangle", "candidate"):
            raise ValueError(f"task_level must be 'graph', 'node', 'triangle' or 'candidate', got {task_level!r}")
        if max_rank > in_channels:
            raise ValueError(f"a {max_rank}-form needs at least {max_rank} coordinates, got {in_channels}")
        self.n_forms = n_forms
        self.radius = radius
        self.max_rank = max_rank
        self.task_level = task_level

        h = hidden_channels
        self.forms = nn.ModuleList()
        for rank in range(max_rank + 1):
            minors = torch.tensor(list(combinations(range(in_channels), rank)), dtype=torch.long)
            nodes, weights = quadrature(rank)
            self.register_buffer(f"minors_{rank}", minors)
            self.register_buffer(f"nodes_{rank}", nodes)
            self.register_buffer(f"weights_{rank}", weights)
            self.forms.append(nn.Sequential(mlp([in_channels, h, h]), nn.Linear(h, n_forms * len(minors))))

        self.norm = nn.BatchNorm1d((max_rank + 1) * n_forms, affine=False)
        self.encoder = mlp([(max_rank + 1) * n_forms, h, h], dropout)
        if task_level != "graph":
            self.point = mlp([in_channels, h, h], dropout)
        readout_in = h if task_level == "graph" else 2 * h
        self.readout = nn.Sequential(mlp([readout_in, h], dropout), head(h, out_channels, head_layers))

    def integrals(self, x: torch.Tensor, simplices: torch.Tensor, rank: int) -> torch.Tensor:
        """Integrals of the forms of `rank` over `simplices`.

        Parameters
        ----------
        x : torch.Tensor, shape (num_points, in_channels)
            Coordinates in units of the radius.
        simplices : torch.Tensor, shape (rank + 1, num_simplices)
            Vertex indices of the simplices.

        Returns
        -------
        torch.Tensor, shape (num_simplices, n_forms)
        """
        vertices = x[simplices].transpose(0, 1)
        points = torch.einsum("qj,sjn->sqn", getattr(self, f"nodes_{rank}"), vertices)
        psi = self.forms[rank](points).unflatten(-1, (self.n_forms, -1))
        density = torch.einsum("q,sqlc->slc", getattr(self, f"weights_{rank}"), psi)
        edges = vertices[:, 1:] - vertices[:, :1]
        # Rank 0 has no edges: the determinant of the empty matrix is 1.
        minors = torch.linalg.det(edges[:, :, getattr(self, f"minors_{rank}")].transpose(1, 2))
        return torch.einsum("slc,sc->sl", density, minors)

    def embed(self, batch) -> torch.Tensor:
        """Sums of the squared integrals, shape `(num_graphs, (max_rank + 1) * n_forms)`."""
        x = batch.x.float() / self.radius
        sums = []
        for rank in range(self.max_rank + 1):
            simplices = batch[f"faces_index_{rank}"] if rank else torch.arange(len(x), device=x.device)[None]
            squares = self.integrals(x, simplices, rank) ** 2
            sums.append(scatter(squares, batch.batch[simplices[0]], dim=0, dim_size=batch.num_graphs, reduce="sum"))
        return torch.cat(sums, dim=1)

    def forward(self, batch) -> torch.Tensor:
        # The sums grow with the number of simplices and with the square
        # of the volumes; the logarithm keeps their tails from the norm.
        g = self.encoder(self.norm(torch.log1p(self.embed(batch))))
        if self.task_level == "graph":
            return self.readout(g)
        z = torch.cat([self.point(batch.x.float()), g[batch.batch]], dim=1)
        return self.readout(target_rows(z, batch, self.task_level))
