"""PONITA over the lattice points of a polytope.

Bekkers et al., "Fast, Expressive SE(n) Equivariant Networks through
Weight-Sharing in Position-Orientation Space", ICLR 2024
(arXiv:2310.02970), the fiber-bundle network of the reference
implementation (`PonitaFiberBundle`, github.com/ebekkers/ponita). Every
point carries a signal over a grid of orientations on the unit sphere.
A layer is a ConvNeXt block around a separable convolution: a depthwise
convolution over the edges, whose kernel is a function of the two
invariants of an edge and an orientation `o` (the component of the
relative position along `o` and the norm of the remainder), then a
depthwise convolution over the sphere, whose kernel is a function of
`o . o'`. The kernels are linear in a basis, an MLP on the monomials of
the invariants up to `degree`, which all layers share. Scalar inputs
are constant over the sphere and a vector input `v` enters as `v . o`;
the mean over the sphere of the last layer is the embedding of a point.
A rotation or reflection that maps the grid to itself only permutes
the orientations, so the embeddings are invariant to it.

The paper covers two and three dimensions; the invariants and the
layers are the same in every dimension, and the lattice points live in
four. What differs from the reference:

- The grid. In four dimensions 8, 16 and 24 orientations are the
  vertices of a regular polytope (`sphere_grid`), which the signed
  permutations of the coordinates map to itself, so the model is
  exactly invariant to the orthogonal maps that preserve the lattice.
  The reference spreads the orientations by repulsion and rotates the
  training samples at random; here no sample is rotated.
- The positions also enter as a vector input (`lift_positions`), like
  the velocities of the reference's N-body model. The model is then
  equivariant to the rotations about the origin, the interior point
  that every polytope shares, and no longer to translations.
- In the plane the reference keeps the sign of the component across
  `o`; here it is the norm in every dimension, so reflections are
  symmetries too.
- `edges` picks the graph: the `edge_index` of the representation, or
  every pair of points of a set, with which the model reads only
  `batch.x` and `batch.batch` like the other point-set models. A point
  is always paired with itself, as in the reference; there is no
  radius graph and no cut-off window.
- The readout is `head` on the last layer with a configurable pooling;
  the reference sums over the points and by default averages a linear
  readout of every layer.
"""

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, coalesce

from src.models.utils import head, pool, target_rows


def sphere_grid(dim: int, num_ori: int) -> torch.Tensor:
    """`num_ori` unit vectors spread over the sphere of R^dim.

    In four dimensions 8 orientations are the signed axes (the
    16-cell), 16 the vertices of the tesseract and 24 both together
    (the 24-cell). In the plane the grid is equally spaced. Any other
    grid minimises the mean inverse squared distance of its points from
    a fixed random start, so it is the same in every run.

    Parameters
    ----------
    dim : int
        Dimension of the positions.
    num_ori : int
        Number of orientations.

    Returns
    -------
    torch.Tensor
        The grid, of shape `(num_ori, dim)`.
    """
    if dim == 4 and num_ori in (8, 16, 24):
        axes = torch.cat([torch.eye(4), -torch.eye(4)])
        cube = torch.tensor(list(itertools.product((-0.5, 0.5), repeat=4)))
        return {8: axes, 16: cube, 24: torch.cat([axes, cube])}[num_ori]
    if dim == 2:
        angles = torch.arange(num_ori) * (2 * math.pi / num_ori)
        return torch.stack([angles.cos(), angles.sin()], dim=1)

    generator = torch.Generator().manual_seed(0)
    raw = torch.randn(num_ori, dim, generator=generator, dtype=torch.float64)
    raw.requires_grad_()
    optimizer = torch.optim.Adam([raw], lr=0.02)
    off_diagonal = ~torch.eye(num_ori, dtype=torch.bool)
    for _ in range(500):
        optimizer.zero_grad()
        points = F.normalize(raw, dim=1)
        dist2 = (points[:, None] - points[None]).pow(2).sum(-1)
        (1.0 / dist2[off_diagonal]).mean().backward()
        optimizer.step()
    return F.normalize(raw.detach(), dim=1).float()


def complete_edges(batch_idx: torch.Tensor) -> torch.Tensor:
    """Every ordered pair of points of the same set, a point with itself
    included, as an `edge_index`.

    Parameters
    ----------
    batch_idx : torch.Tensor
        Set of every point, sorted as in a PyG batch.

    Returns
    -------
    torch.Tensor
        Sending and receiving point of every pair, of shape `(2, pairs)`.
    """
    size = torch.bincount(batch_idx)
    first = size.cumsum(0) - size  # first point of every set
    received = size[batch_idx]  # pairs every point receives
    points = torch.arange(batch_idx.numel(), device=batch_idx.device)
    dst = points.repeat_interleave(received)
    start = received.cumsum(0) - received  # first pair of every receiver
    pairs = torch.arange(dst.numel(), device=batch_idx.device)
    src = first[batch_idx[dst]] + pairs - start[dst]
    return torch.stack([src, dst])


def edge_invariants(rel_pos: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Invariants of every relative position with every orientation `o`:
    its component along `o` and the norm of what is left of it.

    Parameters
    ----------
    rel_pos : torch.Tensor
        Position of the sender relative to the receiver, `(edges, dim)`.
    grid : torch.Tensor
        Orientations, `(orientations, dim)`.

    Returns
    -------
    torch.Tensor
        The two invariants, of shape `(edges, orientations, 2)`.
    """
    along = rel_pos @ grid.T
    across = (rel_pos[:, None, :] - along[..., None] * grid).norm(dim=-1)
    return torch.stack([along, across], dim=-1)


def monomials(x: torch.Tensor, degree: int) -> torch.Tensor:
    """Products of up to `degree` entries of the last axis of `x`, the
    `PolynomialFeatures` of the reference: `x`, the entries of `x x^T`,
    and so on."""
    powers = [x]
    for _ in range(degree - 1):
        powers.append((powers[-1][..., :, None] * x[..., None, :]).flatten(-2))
    return torch.cat(powers, dim=-1)


class FiberBundleConv(nn.Module):
    """Separable depthwise convolution over positions and orientations.

    Parameters
    ----------
    channels : int
        Width of the signal.
    basis_channels : int
        Width of the kernel bases.
    """

    def __init__(self, channels: int, basis_channels: int):
        super().__init__()
        self.kernel = nn.Linear(basis_channels, channels, bias=False)
        self.fiber_kernel = nn.Linear(basis_channels, channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("calibrated", torch.tensor(False))

    def convolve(self, x, edge_index, basis, fiber_basis):
        """The signal after the convolution over the edges and after the
        one over the sphere, without the bias."""
        src, dst = edge_index
        # Over the edges, every orientation and channel on its own.
        messages = self.kernel(basis) * x[src]
        x_1 = torch.zeros_like(x).index_add_(0, dst, messages)
        # Over the sphere: the mean over the sending orientations.
        fiber_kernel = self.fiber_kernel(fiber_basis)
        x_2 = torch.einsum("boc,opc->bpc", x_1, fiber_kernel) / x.shape[1]
        return x_1, x_2

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        basis: torch.Tensor,
        fiber_basis: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Signal, of shape `(points, orientations, channels)`.
        edge_index : torch.Tensor
            Sending and receiving point of every edge.
        basis : torch.Tensor
            Spatial kernel basis, `(edges, orientations, basis_channels)`.
        fiber_basis : torch.Tensor
            Spherical kernel basis, `(orientations, orientations,
            basis_channels)`.
        """
        # As in the reference, the first training batch rescales both
        # kernels so that each convolution keeps the spread of its input.
        # It does so before the batch is convolved, so that the gradients
        # of that batch belong to the rescaled kernels.
        if self.training and not self.calibrated:
            with torch.no_grad():
                x_1, x_2 = self.convolve(x, edge_index, basis, fiber_basis)
                self.kernel.weight.mul_(x.std() / x_1.std())
                self.fiber_kernel.weight.mul_(x_1.std() / x_2.std())
                self.calibrated.fill_(True)
        return self.convolve(x, edge_index, basis, fiber_basis)[1] + self.bias


class ConvNextBlock(nn.Module):
    """Convolution -> LayerNorm -> Linear -> GELU -> Linear, plus the input.

    Parameters
    ----------
    channels, basis_channels : int
        Widths of the signal and of the kernel bases.
    widening_factor : int
        Width of the hidden linear layer in units of `channels`.
    layer_scale : float or None
        Initial value of a learned per-channel scale of the block's
        update; `None` leaves the scale out.
    """

    def __init__(
        self,
        channels: int,
        basis_channels: int,
        widening_factor: int,
        layer_scale: float | None,
    ):
        super().__init__()
        self.conv = FiberBundleConv(channels, basis_channels)
        self.norm = nn.LayerNorm(channels)
        self.linear_1 = nn.Linear(channels, widening_factor * channels)
        self.linear_2 = nn.Linear(widening_factor * channels, channels)
        self.layer_scale = (
            None
            if layer_scale is None
            else nn.Parameter(torch.full((channels,), float(layer_scale)))
        )

    def forward(self, x, edge_index, basis, fiber_basis) -> torch.Tensor:
        h = self.norm(self.conv(x, edge_index, basis, fiber_basis))
        h = self.linear_2(F.gelu(self.linear_1(h)))
        if self.layer_scale is not None:
            h = self.layer_scale * h
        return x + h


class Ponita(nn.Module):
    """PONITA over a batch of point sets or of graphs with coordinates.

    Parameters
    ----------
    in_channels : int
        Width of a point's row (4 for the lattice coordinates).
    hidden_channels : int
        Width of the signal on the sphere.
    out_channels : int
        Prediction width; set from the task by `main.py`.
    n_layers : int
        Number of ConvNeXt blocks.
    num_ori : int
        Orientations per point (`sphere_grid`).
    basis_channels : int or None
        Width of the kernel bases; `None` takes `hidden_channels`.
    degree : int
        Highest degree of the monomials of the invariants.
    widening_factor : int
        Width of a block's hidden linear layer in units of
        `hidden_channels`.
    layer_scale : float or None
        Initial per-channel scale of every block's update; `None`
        leaves it out.
    pos_channels : int or None
        Leading columns that are the position of a point; the rest are
        scalar inputs. `None` takes every column, and a constant is
        then the only scalar input.
    lift_positions : bool
        Feed the position of every point as a vector input, measured
        from the origin.
    edges : str
        `'graph'` convolves over `batch.edge_index`, `'complete'` over
        every pair of points of a set.
    pool_method : str
        Graph readout: `'sum'`, `'mean'` or `'max'`.
    task_level : str
        `'graph'` for one prediction per set, otherwise one per target
        row (see `target_rows`).
    head_layers : int
        Hidden layers of the readout (`head`).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 1,
        n_layers: int = 5,
        num_ori: int = 24,
        basis_channels: int | None = None,
        degree: int = 3,
        widening_factor: int = 4,
        layer_scale: float | None = None,
        pos_channels: int | None = None,
        lift_positions: bool = True,
        edges: str = "graph",
        pool_method: str = "sum",
        task_level: str = "graph",
        head_layers: int = 0,
    ):
        super().__init__()
        if edges not in ("graph", "complete"):
            raise ValueError(f"edges must be 'graph' or 'complete', got {edges!r}")
        self.pool_method = pool_method
        self.task_level = task_level
        self.edges = edges
        self.degree = degree
        self.lift_positions = lift_positions
        pos = in_channels if pos_channels is None else pos_channels
        self.pos_channels = pos
        self.register_buffer("ori_grid", sphere_grid(pos, num_ori))

        h = hidden_channels
        basis = h if basis_channels is None else basis_channels
        # Two invariants per edge and orientation, one per pair of orientations.
        spatial = sum(2**d for d in range(1, degree + 1))
        self.basis_fn = nn.Sequential(
            nn.Linear(spatial, h), nn.GELU(), nn.Linear(h, basis), nn.GELU()
        )
        self.fiber_basis_fn = nn.Sequential(
            nn.Linear(degree, h), nn.GELU(), nn.Linear(h, basis), nn.GELU()
        )

        scalars = max(in_channels - pos, 1)
        self.x_embedder = nn.Linear(scalars + int(lift_positions), h, bias=False)
        self.layers = nn.ModuleList(
            [
                ConvNextBlock(h, basis, widening_factor, layer_scale)
                for _ in range(n_layers)
            ]
        )
        self.final_linear = head(h, out_channels, head_layers)

    def forward(self, batch) -> torch.Tensor:
        pos = batch.x[:, : self.pos_channels]
        scalars = batch.x[:, self.pos_channels :]
        grid = self.ori_grid
        num_points, num_ori = pos.shape[0], grid.shape[0]

        if self.edges == "complete":
            edge_index = complete_edges(batch.batch)
        else:
            if "edge_index" not in batch:
                raise ValueError(
                    "edges='graph' reads `edge_index`, which this "
                    "representation chain does not write; set "
                    "model.edges=complete"
                )
            edge_index = coalesce(
                add_self_loops(batch.edge_index, num_nodes=num_points)[0],
                num_nodes=num_points,
            )

        src, dst = edge_index
        invariants = edge_invariants(pos[src] - pos[dst], grid)
        basis = self.basis_fn(monomials(invariants, self.degree))
        fiber_basis = self.fiber_basis_fn(
            monomials((grid @ grid.T)[..., None], self.degree)
        )

        # Scalars are constant over the sphere, the position enters as p . o.
        if scalars.shape[1] == 0:
            scalars = pos.new_ones(num_points, 1)
        inputs = [scalars[:, None, :].expand(-1, num_ori, -1)]
        if self.lift_positions:
            inputs.append((pos @ grid.T)[..., None])
        x = self.x_embedder(torch.cat(inputs, dim=-1))

        for layer in self.layers:
            x = layer(x, edge_index, basis, fiber_basis)
        x = x.mean(dim=1)

        if self.task_level == "graph":
            x = pool(x, batch.batch, self.pool_method)
        else:
            x = target_rows(x, batch, self.task_level)
        return self.final_linear(x)
