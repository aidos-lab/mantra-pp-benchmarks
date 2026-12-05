import pytest
import torch
from torch_geometric.data import Batch, Data

from src.models.graph.res_gcn import ResidualGatedGCN, rank_relations


def _hasse(simplices, seed):
    torch.manual_seed(seed)
    rank = torch.tensor([len(s) - 1 for s in simplices])
    pairs = [
        (i, j)
        for i, face in enumerate(simplices)
        for j, coface in enumerate(simplices)
        if len(coface) == len(face) + 1 and set(face) < set(coface)
    ]
    one_hot = torch.nn.functional.one_hot(rank, 3).float()
    return Data(
        x=torch.cat([torch.randn(len(simplices), 2), one_hot], dim=1),
        edge_index=torch.tensor(pairs + [(j, i) for i, j in pairs]).t(),
        vertex_mask=rank == 0,
    )


def _batch():
    triangle = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    two = [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
           (0, 1, 2), (1, 2, 3)]
    return Batch.from_data_list([_hasse(triangle, 0), _hasse(two, 1)])


def _model(max_rank):
    torch.manual_seed(0)
    return ResidualGatedGCN(
        hidden_channels=8, n_layers=3, in_channels=5, out_channels=2,
        dropout=0.0, task_level="node", max_rank=max_rank,
    )


def test_relations_number_the_boundary_maps_and_their_direction():
    rank = torch.tensor([0, 0, 1, 2])
    edge_index = torch.tensor([[0, 2, 2, 3], [2, 1, 3, 2]])
    assert rank_relations(rank, edge_index).tolist() == [0, 1, 2, 3]


def test_a_rank_cap_that_does_not_fit_the_diagram_is_rejected():
    with pytest.raises(ValueError):
        _model(max_rank=1)(_batch())


def test_tied_weights_give_the_untyped_model():
    plain, typed = _model(None), _model(2)
    state = plain.state_dict()
    typed.load_state_dict({
        key: state[".".join(p for i, p in enumerate(key.split(".")) if i != 3 or not p.isdigit())]
        for key in typed.state_dict()
    })
    batch = _batch()
    assert torch.allclose(plain(batch), typed(batch), atol=1e-6)


def test_every_relation_and_rank_has_weights_of_its_own():
    typed, batch = _model(2).eval(), _batch()
    reference = typed(batch)
    layer = typed.hidden_layers[0]
    for weights in (*layer.msg_lin, *layer.self_lin):
        kept = weights.weight.detach().clone()
        with torch.no_grad():
            weights.weight.add_(1.0)
        assert not torch.allclose(typed(batch), reference)
        with torch.no_grad():
            weights.weight.copy_(kept)
