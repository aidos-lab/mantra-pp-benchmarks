import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn import radius

from src.models.point_cloud.pointnet import PointNetPP, ball_groups


SIZES = torch.tensor([40, 25, 60])
STARTS = SIZES.cumsum(0) - SIZES
# Three point sets in one batch; the first six points of each are centres.
B = torch.arange(3).repeat_interleave(SIZES)
CENTRES = (STARTS[:, None] + torch.arange(6)).flatten()


def _pairs(row, col):
    return set(zip(row.tolist(), col.tolist()))


def _dist2(p, centres, b, b_centres):
    """Squared distance of every centre to every point, and whether the
    two are in the same set."""
    return (centres[:, None] - p[None]).pow(2).sum(-1), b_centres[:, None] == b[None]


def test_groups_below_the_cap_are_the_radius_groups():
    torch.manual_seed(0)
    # Lattice points, so some lie at exactly the radius.
    p, b = torch.randint(-2, 3, (125, 4)).float(), B
    centres, b_centres = p[CENTRES], b[CENTRES]
    uncapped = _pairs(*radius(p, centres, 2.0, b, b_centres, max_num_neighbors=512))
    dist2, same_set = _dist2(p, centres, b, b_centres)
    inside = (dist2 < 4.0) & same_set
    assert ((dist2 == 4.0) & same_set).any()
    assert uncapped == _pairs(*inside.nonzero().t())

    size = inside.sum(1)
    assert _pairs(*ball_groups(p, centres, 2.0, b, b_centres, int(size.max()))) == uncapped

    cap = int(size.median())
    small = size <= cap
    assert small.any() and not small.all()
    row, col = ball_groups(p, centres, 2.0, b, b_centres, cap)
    assert torch.equal(torch.bincount(row, minlength=len(centres)), size.clamp(max=cap))
    assert {pair for pair in _pairs(row, col) if small[pair[0]]} == {pair for pair in uncapped if small[pair[0]]}


def test_capped_groups_are_the_nearest_whatever_the_row_order():
    torch.manual_seed(0)
    # Random coordinates: no two points are equally far from a centre.
    p, b = torch.randn(125, 4), B
    centres, b_centres, cap = p[CENTRES], b[CENTRES], 8
    dist2, same_set = _dist2(p, centres, b, b_centres)
    dist2[~same_set | (dist2 >= 2.5**2)] = float("inf")
    assert (torch.isfinite(dist2).sum(1) > cap).any()
    nearest = dist2.sort(dim=1)
    expected = _pairs(*(torch.isfinite(nearest.values[:, :cap])).nonzero().t())
    expected = {(c, int(nearest.indices[c, k])) for c, k in expected}
    assert _pairs(*ball_groups(p, centres, 2.5, b, b_centres, cap)) == expected

    # Shuffle the rows inside every set; `b` stays sorted.
    perm = torch.cat([torch.randperm(n) + start for start, n in zip(STARTS.tolist(), SIZES.tolist())])
    row, col = ball_groups(p[perm], centres, 2.5, b, b_centres, cap)
    assert _pairs(row, perm[col]) == expected


@pytest.mark.parametrize("task_level, rows", [("graph", 2), ("node", 60)])
def test_pointnet_runs_with_truncated_groups(task_level, rows):
    torch.manual_seed(0)
    batch = Batch.from_data_list([Data(x=torch.randn(30, 4)) for _ in range(2)])
    model = PointNetPP(4, hidden_channels=8, max_num_neighbors=4, task_level=task_level)
    out = model(batch)
    assert out.shape == (rows, 1)
    assert torch.isfinite(out).all()
