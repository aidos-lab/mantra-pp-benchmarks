import pytest
import torch
from torch_geometric.data import Batch, Data

from src.models.ect_pretrain import SIZES, EctEncoder, MaskedDirections, QueryReconstruction, RunningStandardise, quadrature
from src.models.ect_transformer import EctTransformer
from src.transforms import FaceIndex


def _batch():
    torch.manual_seed(0)
    samples = []
    for triangulation in ([[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]], [[1, 2, 3, 4, 5]]):
        num_points = max(max(s) for s in triangulation)
        data = Data(x=torch.randint(-4, 5, (num_points, 4)).float(), triangulation=triangulation, num_nodes=num_points)
        data.simplex_index_2 = torch.tensor([[0], [1], [2]])
        samples.append(FaceIndex(4)(data))
    return Batch.from_data_list(samples)


def _encoder(tokens):
    return EctEncoder(tokens, "s", num_directions=8, resolution=16)


def test_running_standardise_floors_the_std_and_freezes_in_eval():
    layer = RunningStandardise((3,))
    x = torch.tensor([[0.0, 10.0, 5.0], [0.0, 30.0, 5.5]])
    out = layer(x)
    assert torch.allclose(out[:, 0], torch.zeros(2))
    assert torch.allclose(out[:, 1], torch.tensor([-1.0, 1.0]))
    assert torch.allclose(out[:, 2], torch.tensor([-0.25, 0.25]))
    layer.eval()
    assert torch.equal(layer(x + 100), (x + 100 - layer.mean) / torch.tensor([1.0, 10.0, 1.0]))


def test_masked_directions_returns_finite_losses_with_and_without_coarsening():
    torch.manual_seed(0)
    model = MaskedDirections(_encoder("slot"), decoder_width=32, decoder_layers=1, decoder_heads=4)
    counts = torch.randint(0, 20, (4, 5, 8, 16)).float().cumsum(-1)
    plain = model(counts)
    coarse = model(counts, strides=(2, 4))
    assert plain["loss"] == plain["hidden"]
    assert coarse["loss"] == coarse["hidden"] + coarse["visible"]
    assert all(torch.isfinite(v) for v in coarse.values())


def test_query_reconstruction_accepts_any_grid_on_both_sides():
    torch.manual_seed(0)
    model = QueryReconstruction(_encoder("operator"), decoder_width=32, decoder_layers=1, decoder_heads=4)
    directions = torch.nn.functional.normalize(torch.randn(5, 4), dim=1)
    counts = torch.randint(0, 20, (3, 5, 5, 9)).float()
    out = model(counts, directions, torch.linspace(-8, 8, 9), directions[:2], torch.linspace(-8, 8, 30))
    assert out.shape == (3, 5, 2, 30)


def test_operator_tokens_do_not_depend_on_the_threshold_resolution():
    torch.manual_seed(0)
    encoder = _encoder("operator").eval()
    directions = encoder.directions
    step = lambda t: (t[None, None, None] > 0).float().expand(2, 5, 8, -1)
    coarse, fine = torch.linspace(-8, 8, 65), torch.linspace(-8, 8, 1025)
    a = encoder.embed(step(coarse), directions, coarse)
    b = encoder.embed(step(fine), directions, fine)
    assert torch.allclose(a, b, atol=0.05)
    assert quadrature(fine).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("tokens", ["slot", "operator"])
@pytest.mark.parametrize("task_level, rows", [("graph", 2), ("node", 11), ("triangle", 2)])
def test_ect_transformer_reads_the_dect_chain(tokens, task_level, rows):
    model = EctTransformer(4, 3, tokens=tokens, num_directions=8, resolution=16, task_level=task_level, head_layers=1)
    assert model(_batch()).shape == (rows, 3)


def test_pretrained_encoder_loads_and_can_be_frozen(tmp_path):
    torch.manual_seed(0)
    pretrained = MaskedDirections(_encoder("slot"), decoder_width=32, decoder_layers=1, decoder_heads=4)
    path = tmp_path / "encoder.pt"
    torch.save({"encoder": pretrained.encoder.state_dict()}, path)
    model = EctTransformer(4, 1, num_directions=8, resolution=16, pretrained=str(path), freeze=True)
    assert torch.equal(model.encoder.tokens.embedding.weight, pretrained.encoder.tokens.embedding.weight)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.readout.parameters())


def test_sizes_grow_from_the_ect_vit_to_a_large_transformer():
    counts = {size: sum(p.numel() for p in EctEncoder("slot", size).parameters()) for size in SIZES}
    assert counts["s"] < 1e6 < counts["m"] < 6e6 < 30e6 < counts["b"] < 50e6 < 250e6 < counts["l"] < 350e6
