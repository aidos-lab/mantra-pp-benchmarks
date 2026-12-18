import itertools
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch_geometric.data import Batch, Data

import main
from src.models.point_cloud.point_transformer import PointTransformer, knn_with_ties

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
# Lattice points at few distinct distances, so most neighbourhoods end in a tie.
LATTICE = torch.tensor(list(itertools.product((-1, 0, 1), repeat=4))).float()
SIZES = (5, 16, 30)
LEVELS = [("graph", 3), ("node", 51), ("candidate", 6)]


def _point_sets(perms=None):
    """Three sets of lattice points with two candidate triangles each;
    `perms` reorders the rows of every set."""
    generator = torch.Generator().manual_seed(0)
    sets = []
    for i, n in enumerate(SIZES):
        x = LATTICE[torch.randperm(81, generator=generator)[:n]]
        triangles = torch.tensor([[0, 1], [2, 3], [4, 0]])
        if perms is not None:
            x = x[perms[i]]
            triangles = perms[i].argsort()[triangles]
        sets.append(Data(x=x, candidate_index_2=triangles))
    return sets


def _model(task_level, k):
    torch.manual_seed(0)
    return PointTransformer(4, hidden_channels=16, k=k, task_level=task_level).eval()


def test_neighbours_are_the_k_nearest_with_ties_in_the_same_set():
    batch = Batch.from_data_list(_point_sets())
    same_set = batch.batch[:, None] == batch.batch[None]
    dist2 = (batch.x[:, None] - batch.x[None]).pow(2).sum(-1)
    dist2[~same_set] = float("inf")
    expected = (dist2 <= dist2.sort(dim=1).values[:, 7:8]) & same_set
    assert (expected.sum(1) > 8).any() and (expected.sum(1)[:5] == 5).all()

    src, dst = knn_with_ties(batch.x, batch.batch, 8)
    assert set(zip(dst.tolist(), src.tolist())) == set(map(tuple, expected.nonzero().tolist()))

    # Every third point as a query, as a transition down queries the kept points.
    query = torch.arange(0, 51, 3)
    src, dst = knn_with_ties(batch.x, batch.batch, 8, batch.x[query], batch.batch[query])
    kept = expected[query].nonzero().tolist()
    assert set(zip(dst.tolist(), src.tolist())) == set(map(tuple, kept))


@pytest.mark.parametrize("task_level, rows", LEVELS)
@pytest.mark.parametrize("k", [8, 16])
def test_batched_output_is_the_output_of_every_set(task_level, rows, k):
    """Covers a set with fewer points than `k`, one with exactly 16 and
    one with more; the sampling and the groups must stay in a set."""
    model = _model(task_level, k)
    sets = _point_sets()
    batched = model(Batch.from_data_list(sets))
    single = torch.cat([model(Batch.from_data_list([s])) for s in sets])
    assert batched.shape == (rows, 1)
    assert torch.allclose(batched, single, atol=1e-5)


@pytest.mark.parametrize("task_level, rows", LEVELS)
def test_output_does_not_depend_on_the_order_of_the_points(task_level, rows):
    model = _model(task_level, k=8)
    generator = torch.Generator().manual_seed(1)
    perms = [torch.randperm(n, generator=generator) for n in SIZES]
    out = model(Batch.from_data_list(_point_sets()))
    permuted = model(Batch.from_data_list(_point_sets(perms)))
    if task_level == "node":
        permuted = torch.cat([y[p.argsort()] for y, p in zip(permuted.split(SIZES), perms)])
    assert torch.allclose(permuted, out, atol=1e-4)


@pytest.mark.parametrize("task_level", ["graph", "node"])
def test_runs_on_tiny_and_on_large_sets(task_level):
    torch.manual_seed(0)
    sets = [Data(x=torch.randint(-9, 10, (n, 4)).float()) for n in (5, 2000, 1)]
    out = _model(task_level, k=16)(Batch.from_data_list(sets))
    assert out.shape == ((3, 1) if task_level == "graph" else (2006, 1))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    "experiment, task",
    [
        ("pointtransformer", "h21_reg"),
        ("pointtransformer_node", "chern_node"),
        ("pointtransformer_node", "kappa_candidate"),
    ],
)
def test_experiment_configs_have_about_two_million_parameters(experiment, task):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[f"+cy/experiment={experiment}", "+cy/chain=simp2", f"+cy/task={task}"],
        )
    # simp2 appends a one-hot of the three ranks to the four coordinates.
    model = main.create_model(cfg, 7, {})
    assert 1_800_000 <= main.count_parameters(model) <= 2_500_000
