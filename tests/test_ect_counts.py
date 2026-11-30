import pytest
import torch
from torch_geometric.data import Batch, Data

from src.models.ect_counts import ect_counts, ect_counts_padded, seeded_directions
from src.transforms import FaceIndex

transforms = pytest.importorskip("mantra.transforms")

# Two 4-dimensional complexes sharing no vertices: a 4-simplex with a cone point, and two glued 4-simplices.
TRIANGULATIONS = [
    [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]],
    [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]],
]


def _samples():
    torch.manual_seed(0)
    samples = []
    for triangulation in TRIANGULATIONS:
        num_points = max(max(s) for s in triangulation)
        coords = torch.randint(-4, 5, (num_points, 4)).float()
        samples.append(Data(coords=coords, x=coords, triangulation=triangulation, num_nodes=num_points))
    return samples


def _reference(samples, num_directions=16, resolution=24, radius=8.0):
    ect = transforms.EulerCharacteristicTransform(
        num_directions=num_directions, resolution=resolution, radius=radius, per_rank=True, seed=0
    )
    return torch.cat([ect(s.clone()).ect for s in samples]).float()


def test_batch_counts_equal_the_cached_transform():
    samples = [FaceIndex(4)(s) for s in _samples()]
    batch = Batch.from_data_list(samples)
    faces = [batch[f"faces_index_{rank}"] for rank in range(1, 5)]
    counts = ect_counts(
        batch.x, batch.batch, faces, batch.num_graphs, seeded_directions(16, 4, 0), torch.linspace(-8, 8, 24)
    )
    assert torch.equal(counts, _reference(samples))


def test_padded_counts_equal_the_batch_counts_on_any_grid():
    samples = [FaceIndex(4)(s) for s in _samples()]
    batch = Batch.from_data_list(samples)
    directions = torch.nn.functional.normalize(torch.randn(7, 4), dim=1)
    thresholds = (torch.rand(11) * 16 - 8).sort().values
    faces = [batch[f"faces_index_{rank}"] for rank in range(1, 5)]
    expected = ect_counts(batch.x, batch.batch, faces, batch.num_graphs, directions, thresholds)

    sizes = torch.tensor([[s.num_nodes] + [s[f"faces_index_{r}"].shape[1] for r in range(1, 5)] for s in samples])
    points = torch.zeros(len(samples), sizes[:, 0].max(), 4)
    padded = [torch.zeros(len(samples), sizes[:, r].max(), r + 1, dtype=torch.long) for r in range(1, 5)]
    for i, s in enumerate(samples):
        points[i, : s.num_nodes] = s.x
        for r in range(1, 5):
            padded[r - 1][i, : sizes[i, r]] = s[f"faces_index_{r}"].t()
    assert torch.equal(ect_counts_padded(points, padded, sizes, directions, thresholds), expected)
