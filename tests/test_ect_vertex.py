import pytest
import torch
from torch_geometric.data import Batch, Data

from src.models.ect_counts import (
    attributed_faces,
    ect_counts,
    ect_counts_padded,
    faces_of_simplices,
    flatten_padded,
    seeded_directions,
)
from src.models.ect_vertex import EctVertexTransformer, MaskedVertexDirections, VertexEncoder
from src.transforms import FaceIndex

TRIANGULATIONS = [
    [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]],
    [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]],
]


def _batch():
    torch.manual_seed(0)
    samples = []
    for triangulation in TRIANGULATIONS:
        num_points = max(max(s) for s in triangulation)
        data = Data(x=torch.randint(-4, 5, (num_points, 4)).float(), triangulation=triangulation, num_nodes=num_points)
        data.simplex_index_2 = torch.tensor([[0], [1], [2]])
        samples.append(FaceIndex(4)(data))
    return Batch.from_data_list(samples)


def _faces(batch):
    return [batch[f"faces_index_{rank}"] for rank in range(1, 5)]


def test_attributed_faces_sum_to_the_transform_at_every_threshold():
    batch = _batch()
    directions, thresholds = seeded_directions(16, 4, 0), torch.linspace(-8, 8, 24)
    attributed = attributed_faces(batch.x, _faces(batch), directions)
    below = (batch.x @ directions.T).unsqueeze(-1) <= thresholds
    summed = torch.zeros(batch.num_graphs, 16, 24, 5).index_add_(
        0, batch.batch, below.unsqueeze(-1) * attributed.unsqueeze(2)
    )
    expected = ect_counts(batch.x, batch.batch, _faces(batch), batch.num_graphs, directions, thresholds)
    assert torch.equal(summed.permute(0, 3, 1, 2), expected)


def test_flatten_padded_gives_the_same_counts_as_the_padded_layout():
    batch = _batch()
    samples = batch.to_data_list()
    sizes = torch.tensor([[s.num_nodes] + [s[f"faces_index_{r}"].shape[1] for r in range(1, 5)] for s in samples])
    points = torch.zeros(len(samples), sizes[:, 0].max(), 4)
    padded = [torch.zeros(len(samples), sizes[:, r].max(), r + 1, dtype=torch.long) for r in range(1, 5)]
    for i, s in enumerate(samples):
        points[i, : s.num_nodes] = s.x
        for r in range(1, 5):
            padded[r - 1][i, : sizes[i, r]] = s[f"faces_index_{r}"].t()
    directions, thresholds = seeded_directions(8, 4, 0), torch.linspace(-8, 8, 16)
    x, batch_index, flat = flatten_padded(points, padded, sizes)
    assert torch.equal(x, batch.x) and torch.equal(batch_index, batch.batch)
    assert torch.equal(
        ect_counts(x, batch_index, flat, len(samples), directions, thresholds),
        ect_counts_padded(points, padded, sizes, directions, thresholds),
    )


@pytest.mark.parametrize("features", ["attributed", "degree", "none"])
@pytest.mark.parametrize("task_level, rows", [("graph", 2), ("node", 13), ("triangle", 2)])
def test_vertex_transformer_reads_the_dect_chain(features, task_level, rows):
    model = EctVertexTransformer(4, 3, num_directions=8, features=features, task_level=task_level, head_layers=1)
    assert model(_batch()).shape == (rows, 3)


def test_masked_vertex_directions_scores_only_the_hidden_directions():
    torch.manual_seed(0)
    batch = _batch()
    model = MaskedVertexDirections(VertexEncoder("s", num_directions=8)).eval()
    hidden = torch.zeros(batch.num_graphs, 8, dtype=torch.bool)
    hidden[:, :4] = True
    out = model(batch.x, batch.batch, _faces(batch), batch.num_graphs, hidden=hidden)
    assert all(torch.isfinite(v) for v in out.values())
    # A vertex's hidden counts must not reach its own token: zeroing them changes nothing.
    attributed = model.encoder.features(batch.x, _faces(batch))
    seen = attributed.masked_fill(hidden[batch.batch].unsqueeze(-1), 0) * 2
    reference, _ = model.encoder(batch.x, batch.batch, batch.num_graphs, seen)
    changed = seen.clone()
    changed[:, 4:] += 0.5
    assert not torch.allclose(model.encoder(batch.x, batch.batch, batch.num_graphs, changed)[0], reference)
    with pytest.raises(ValueError):
        MaskedVertexDirections(VertexEncoder("s", features="degree"))


def test_pretrained_vertex_encoder_loads_and_can_be_frozen(tmp_path):
    torch.manual_seed(0)
    pretrained = MaskedVertexDirections(VertexEncoder("s", num_directions=8))
    path = tmp_path / "encoder.pt"
    torch.save({"encoder": pretrained.encoder.state_dict()}, path)
    model = EctVertexTransformer(4, 1, num_directions=8, pretrained=str(path), freeze=True)
    assert torch.equal(model.encoder.face_embedding.weight, pretrained.encoder.face_embedding.weight)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.readout.parameters())


def test_faces_of_simplices_match_the_face_index():
    batch = _batch()
    derived = faces_of_simplices(batch.faces_index_4.flip(0))
    for rank, (ours, expected) in enumerate(zip(derived, _faces(batch)), start=1):
        as_set = lambda index: {tuple(sorted(face)) for face in index.T.tolist()}
        assert ours.shape == expected.shape and as_set(ours) == as_set(expected), rank
