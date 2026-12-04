"""Exact per-rank Euler characteristic transform, computed on the device.

`mantra.transforms.EulerCharacteristicTransform` with `per_rank` counts,
per direction and threshold, the faces of every rank whose highest vertex
lies at or below the threshold; it runs once per sample, for one seeded
direction set, and its output is cached. The functions here return the
same counts for a whole batch from coordinates and face indices, for any
directions and any sorted thresholds. A face falls into the bin of its
highest vertex, so a histogram over the bins and a cumulative sum give
the counts, and the cost does not grow with the number of thresholds.
A dataset then stores points and faces (about 1.5 kB per polytope with
14 points) instead of the transform (41 kB at 64 directions and 64
thresholds).
"""

from itertools import combinations

import numpy as np
import torch


def seeded_directions(num_directions: int, dim: int, seed: int) -> torch.Tensor:
    """The `(num_directions, dim)` unit directions `EulerCharacteristicTransform` draws from `seed`."""
    v = np.random.default_rng(seed).standard_normal((dim, num_directions))
    v /= np.linalg.norm(v, axis=0, keepdims=True)
    return torch.tensor(v.T, dtype=torch.float32).contiguous()


def ect_counts(
    x: torch.Tensor,
    batch_index: torch.Tensor,
    faces: list[torch.Tensor],
    num_graphs: int,
    directions: torch.Tensor,
    thresholds: torch.Tensor,
) -> torch.Tensor:
    """Face counts of a PyG batch.

    Parameters
    ----------
    x : torch.Tensor
        Vertex coordinates of all samples, `(num_vertices, dim)`.
    batch_index : torch.Tensor
        Sample of every vertex.
    faces : list of torch.Tensor
        For the ranks 1, 2, ...: vertex indices `(rank + 1, num_faces)`
        into `x`, as `src.transforms.FaceIndex` writes them and PyG
        offsets them.
    num_graphs : int
        Samples in the batch.
    directions : torch.Tensor
        Unit directions, `(num_directions, dim)`.
    thresholds : torch.Tensor
        Sorted thresholds, any spacing.

    Returns
    -------
    torch.Tensor
        `(num_graphs, len(faces) + 1, num_directions, num_thresholds)`.
    """
    heights = x @ directions.T
    resolution, num_directions = len(thresholds), len(directions)
    direction = torch.arange(num_directions, device=x.device)
    out = []
    for rank in range(len(faces) + 1):
        height, sample = heights, batch_index
        if rank > 0:
            index = faces[rank - 1]
            height, sample = heights[index].amax(0), batch_index[index[0]]
        first = torch.bucketize(height, thresholds)
        flat = (sample[:, None] * num_directions + direction) * (resolution + 1) + first
        histogram = torch.zeros(num_graphs * num_directions * (resolution + 1), device=x.device)
        histogram.scatter_add_(0, flat.reshape(-1), torch.ones(flat.numel(), device=x.device))
        histogram = histogram.view(num_graphs, num_directions, resolution + 1)
        out.append(histogram[..., :resolution].cumsum(-1))
    return torch.stack(out, 1)


def ect_counts_padded(
    points: torch.Tensor,
    faces: list[torch.Tensor],
    counts: torch.Tensor,
    directions: torch.Tensor,
    thresholds: torch.Tensor,
) -> torch.Tensor:
    """Face counts of padded samples, the layout `pretrain.py` reads.

    Parameters
    ----------
    points : torch.Tensor
        `(batch, max_points, dim)`.
    faces : list of torch.Tensor
        For the ranks 1, 2, ...: `(batch, max_faces, rank + 1)` vertex
        indices into the sample's own points.
    counts : torch.Tensor
        Real entries per rank, `(batch, len(faces) + 1)`; column 0 is the
        number of points. Everything beyond is padding.
    directions, thresholds
        As in `ect_counts`.

    Returns
    -------
    torch.Tensor
        `(batch, len(faces) + 1, num_directions, num_thresholds)`.
    """
    heights = points @ directions.T
    batch, num_directions, resolution = len(points), len(directions), len(thresholds)
    out = []
    for rank in range(len(faces) + 1):
        height = heights
        if rank > 0:
            index = faces[rank - 1]
            gathered = heights.gather(1, index.reshape(batch, -1, 1).expand(-1, -1, num_directions))
            height = gathered.view(batch, index.shape[1], rank + 1, num_directions).amax(2)
        first = torch.bucketize(height, thresholds)
        padding = torch.arange(height.shape[1], device=points.device) >= counts[:, rank, None]
        first = first.masked_fill(padding.unsqueeze(-1), resolution).transpose(1, 2)
        histogram = torch.zeros(batch, num_directions, resolution + 1, device=points.device)
        histogram.scatter_add_(2, first, torch.ones_like(first, dtype=histogram.dtype))
        out.append(histogram[..., :resolution].cumsum(-1))
    return torch.stack(out, 1)


def attributed_faces(x: torch.Tensor, faces: list[torch.Tensor], directions: torch.Tensor) -> torch.Tensor:
    """Faces of every rank whose highest vertex each vertex is, per direction.

    A face enters the sublevel complex of a direction together with its
    highest vertex, so the transform is the sum of these counts over the
    vertices at or below the threshold: they hold the per-rank ECT of the
    directions without a threshold grid.

    Parameters
    ----------
    x, faces, directions
        As in `ect_counts`.

    Returns
    -------
    torch.Tensor
        `(num_vertices, num_directions, len(faces) + 1)`; rank 0 is one
        everywhere.
    """
    heights = x @ directions.T
    direction = torch.arange(len(directions), device=x.device)
    out = [torch.ones_like(heights)]
    for index in faces:
        highest = index.T.gather(1, heights[index].argmax(0))
        flat = (highest * len(directions) + direction).reshape(-1)
        count = torch.zeros(heights.numel(), device=x.device)
        out.append(count.scatter_add_(0, flat, torch.ones(len(flat), device=x.device)).view_as(heights))
    return torch.stack(out, -1)


def flatten_padded(
    points: torch.Tensor, faces: list[torch.Tensor], counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Padded samples (see `ect_counts_padded`) as the flat batch `ect_counts` reads.

    Returns the coordinates of the real points, the sample of each and,
    per rank, the face indices `(rank + 1, num_faces)` into those points.
    """
    steps = lambda size: torch.arange(size, device=points.device)
    present = steps(points.shape[1]) < counts[:, :1]
    offset = counts[:, 0].cumsum(0) - counts[:, 0]
    flat = [
        (index + offset[:, None, None])[steps(index.shape[1]) < counts[:, rank, None]].T
        for rank, index in enumerate(faces, start=1)
    ]
    return points[present], present.nonzero()[:, 0], flat


def faces_of_simplices(simplices: torch.Tensor) -> list[torch.Tensor]:
    """Faces of the ranks 1 to 4 of a flat batch of 4-simplices, as `flatten_padded` returns them.

    A geometry folder can then store the simplices alone, a fifth of the
    bytes of all faces (`pretrain.Source`).

    Parameters
    ----------
    simplices : torch.Tensor
        `(5, num_simplices)` vertex indices into the flat batch.

    Returns
    -------
    list of torch.Tensor
        Per rank, the distinct faces as `(rank + 1, num_faces)`.
    """
    cells = simplices.T.sort(1).values
    size = cells.shape[1]
    faces = []
    for rank in range(1, size - 1):
        columns = torch.tensor(list(combinations(range(size), rank + 1)), device=cells.device)
        faces.append(cells[:, columns].reshape(-1, rank + 1).unique(dim=0).T)
    return faces + [cells.T]
