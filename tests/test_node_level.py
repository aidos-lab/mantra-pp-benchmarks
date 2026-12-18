"""Tests for the node-level task path: the node-level heads of the
models, the training helpers on per-vertex targets, and the task_level
wiring of main.py."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

import main
from src.metrics.regression import RoundedAccuracy
from src.models.graph.gcn import GCN
from src.models.graph.gin import GIN
from src.models.utils import target_rows
from src.models.graph.graphormer import Graphormer
from src.models.point_cloud.pointnet import PointNetPP
from src.models.set.deep_sets import DeepSets
from src.models.set.inv_feature_mlp import InvariantFeatureMLP
from src.models.set.mlp import MLP
from src.models.graph.res_gcn import ResidualGatedGCN
from src.models.cells.cwn import CWN
from src.models.simplicial.sccnn import SCCNN
from src.utils.graphormer_spd import GraphormerSPDPreTransform
from mantra.transforms import (
    AttributeToNodeClassTransform,
    AttributeToNodeRegressionTransform,
)
from src.utils.train_utils import (
    test as _test_entrypoint,
    train,
    validate,
)



def _cycle(n):
    edges = [[i, (i + 1) % n] for i in range(n)]
    edges += [[j, i] for i, j in edges]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _node_graph(n, seed):
    """Graph on `n` nodes with one target per node."""
    torch.manual_seed(seed)
    return Data(
        x=torch.randn(n, 2),
        edge_index=_cycle(n),
        y=torch.arange(n, dtype=torch.float).view(-1, 1) + 10 * seed,
    )


def _graphs():
    return [_node_graph(3, seed=1), _node_graph(2, seed=2)]


def _batch(graphs=None, spd=False):
    graphs = _graphs() if graphs is None else graphs
    if spd:
        pre = GraphormerSPDPreTransform(max_distance=4, undirected=True)
        graphs = [pre(g) for g in graphs]
    return Batch.from_data_list(graphs)


def _gcn(task_level, out_channels=1):
    torch.manual_seed(0)
    return GCN(in_channels=2, hidden_channels=8, out_channels=out_channels,
               n_layers=1, residuals=False, batch_norm=False, dropout=0.0,
               task_level=task_level)


def _rgg(task_level, out_channels=1):
    torch.manual_seed(0)
    return ResidualGatedGCN(hidden_channels=8, n_layers=1, in_channels=2,
                            out_channels=out_channels, batch_norm=False,
                            dropout=0.0, task_level=task_level)


def _mlp(task_level, out_channels=1):
    torch.manual_seed(0)
    return MLP(2, 8, out_channels, n_layers=1, dropout=0.0, batch_norm=False,
               residuals=False, task_level=task_level)


def _graphormer(task_level, out_channels=1):
    torch.manual_seed(0)
    return Graphormer(hidden_channels=8, n_layers=1, in_channels=2,
                      out_channels=out_channels, num_heads=2, dropout=0.0,
                      max_degree=4, max_distance=4, task_level=task_level)


GRAPH_MODELS = [
    pytest.param(_gcn, False, id="gcn"),
    pytest.param(_rgg, False, id="residual_gated_gcn"),
    pytest.param(_mlp, False, id="mlp"),
    pytest.param(_graphormer, True, id="graphormer"),
]


def _cwn_batch(seed=0):
    """Two simplicial complexes (3 + 4 nodes), as in tests/test_values.py."""
    torch.manual_seed(seed)
    batch = Data()
    batch.x_0 = torch.randn(7, 3)
    batch.x_1 = torch.randn(8, 3)
    batch.x_2 = torch.randn(3, 3)
    batch.batch_0 = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    batch.batch_1 = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1])
    batch.batch_2 = torch.tensor([0, 0, 1])
    batch.adjacency_1_idx = torch.tensor([[0, 1], [1, 0]])
    batch.adjacency_1_val = torch.tensor([1.0, 1.0])
    batch.incidence_1_idx = torch.tensor([[0, 1], [0, 1]])
    batch.incidence_1_val = torch.tensor([1.0, -1.0])
    batch.incidence_2_idx = torch.tensor([[0, 1], [0, 1]])
    batch.incidence_2_val = torch.tensor([1.0, -1.0])
    batch.triangle_mask = torch.tensor([True, False, True])
    return batch


def _sccnn_batch(seed=0):
    """Two simplicial complexes (3 + 4 nodes), as in tests/test_values.py."""
    torch.manual_seed(seed)
    batch = Data()
    batch.x_0 = torch.randn(7, 3)
    batch.x_1 = torch.randn(7, 3)
    batch.x_2 = torch.randn(3, 3)
    batch.batch_0 = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    batch.batch_1 = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    batch.batch_2 = torch.tensor([0, 0, 1])
    for name in ("hodge_laplacian_0", "down_laplacian_1", "up_laplacian_1",
                 "down_laplacian_2"):
        batch[f"{name}_idx"] = torch.tensor([[0, 1], [1, 0]])
        batch[f"{name}_val"] = torch.tensor([1.0, 1.0])
    batch.incidence_1_idx = torch.tensor([[0, 1], [0, 1]])
    batch.incidence_1_val = torch.tensor([1.0, -1.0])
    batch.incidence_2_idx = torch.tensor([[0, 1], [0, 1]])
    batch.incidence_2_val = torch.tensor([1.0, -1.0])
    batch.triangle_mask = torch.tensor([True, False, True])
    return batch


def _complex(n0, n1, n2, seed):
    """Random 2-complex with sparse connectivity, for collate_simplicial."""
    torch.manual_seed(seed)
    data = Data(x_0=torch.randn(n0, 3), x_1=torch.randn(n1, 3),
                x_2=torch.randn(n2, 3), dimension=torch.tensor(2))
    shapes = {
        "incidence_1": (n0, n1), "incidence_2": (n1, n2),
        "adjacency_1": (n1, n1), "hodge_laplacian_0": (n0, n0),
        "down_laplacian_1": (n1, n1), "up_laplacian_1": (n1, n1),
        "down_laplacian_2": (n2, n2),
    }
    for name, shape in shapes.items():
        dense = torch.randn(shape) * (torch.rand(shape) < 0.5)
        data[name] = dense.to_sparse()
    return data


def _cwn(task_level, out_channels=1):
    torch.manual_seed(7)
    return CWN(in_channels=[3, 3, 3], hidden_channels=[4, 4, 4], n_layers=1,
               out_channels=out_channels, task_level=task_level)


def _sccnn(task_level, out_channels=1):
    torch.manual_seed(7)
    return SCCNN(in_channels=[3, 3, 3], hidden_channels=[4, 4, 4],
                 out_channels=out_channels, conv_order=1, sc_order=2,
                 n_layers=2, task_level=task_level)


class _FakeRun:
    name = "test-run"
    id = "test-run"

    def __init__(self):
        self.logged = []

    def log(self, payload):
        self.logged.append(payload)



class TestGraphModelNodeHeads:
    @pytest.mark.parametrize(("build", "spd"), GRAPH_MODELS)
    def test_node_level_emits_one_row_per_node(self, build, spd):
        model = build("node", out_channels=3)
        model.eval()
        out = model(_batch(spd=spd))
        assert out.shape == (5, 3)
        assert torch.isfinite(out).all()

    @pytest.mark.parametrize(("build", "spd"), GRAPH_MODELS)
    def test_graph_output_is_mean_of_node_outputs(self, build, spd):
        """With mean pooling the readout is linear, so pooling before or
        after the final layer agrees: the graph-level prediction equals
        the per-graph mean of the node-level predictions."""
        node_model = build("node", out_channels=2)
        graph_model = build("graph", out_channels=2)
        graph_model.load_state_dict(node_model.state_dict())
        node_model.eval()
        graph_model.eval()

        batch = _batch(spd=spd)
        node_out = node_model(batch)
        graph_out = graph_model(batch)

        pooled = scatter(node_out, batch.batch, dim=0, reduce="mean")
        assert torch.allclose(graph_out, pooled, atol=1e-5)

    @pytest.mark.parametrize(("build", "spd"), GRAPH_MODELS)
    def test_node_outputs_equal_per_graph_outputs(self, build, spd):
        """Batching must neither mix graphs nor reorder nodes: the rows
        of the batched output are the per-graph outputs, in order."""
        model = build("node", out_channels=2)
        model.eval()

        graphs = _graphs()
        batched = model(_batch(graphs, spd=spd))
        single = torch.cat([model(_batch([g], spd=spd)) for g in graphs])

        assert batched.shape == (5, 2)
        assert torch.allclose(batched, single, atol=1e-5)

    @pytest.mark.parametrize("build", [_gcn, _rgg])
    def test_vertex_mask_selects_the_target_rows(self, build):
        model = build("node", out_channels=2)
        model.eval()
        graphs = _graphs()
        mask = torch.tensor([True, False, True, True, True])
        unmasked = model(_batch(graphs))
        for g, m in zip(graphs, (mask[:3], mask[3:])):
            g.vertex_mask = m
        assert torch.allclose(model(_batch(graphs)), unmasked[mask], atol=1e-6)



class TestCWNNodeHead:
    def test_graph_output_is_scatter_add_of_node_output(self):
        """The graph path is exactly scatter_add over the node path."""
        model = _cwn("node", out_channels=2)
        model.eval()

        node_out = model(_cwn_batch(seed=3))
        assert node_out.shape == (7, 2)

        model.task_level = "graph"
        graph_out = model(_cwn_batch(seed=3))
        assert graph_out.shape == (2, 2)

        pooled = scatter(node_out, torch.tensor([0, 0, 0, 1, 1, 1, 1]),
                         dim=0, reduce="sum")
        assert torch.allclose(graph_out, pooled, atol=1e-6)

    def test_node_head_gradient_flow(self):
        model = _cwn("node")
        out = model(_cwn_batch(seed=1))
        nn.MSELoss()(out, torch.zeros_like(out)).backward()
        assert model.proj_0.weight.grad is not None
        assert model.proj_0.weight.grad.abs().sum() > 0


def _point_sets():
    """Two point sets (4 + 6 points) with one and two triangles."""
    torch.manual_seed(0)
    sets = []
    for n, triangles in ((4, [[0], [1], [2]]), (6, [[0, 1], [2, 3], [4, 5]])):
        sets.append(Data(
            x=torch.randint(-3, 4, (n, 4)).float(),
            ect=torch.randint(-50, 2, (1, 8, 6), dtype=torch.int16),
            simplex_index_2=torch.tensor(triangles),
        ))
    return sets


def _triangle_graphs():
    graphs = [_node_graph(3, seed=1), _node_graph(3, seed=2)]
    for g in graphs:
        g.simplex_index_2 = torch.tensor([[0], [1], [2]])
    return graphs


class TestTriangleHeads:
    def test_target_rows_sums_the_vertex_rows_of_each_graph(self):
        batch = _batch(_triangle_graphs())
        out = target_rows(batch.x, batch, "triangle")
        assert torch.allclose(out, torch.stack([batch.x[:3].sum(0), batch.x[3:].sum(0)]))

    @pytest.mark.parametrize("build,spd", GRAPH_MODELS)
    def test_graph_models_are_symmetric_in_the_triangle_vertices(self, build, spd):
        model = build("triangle")
        model.eval()
        graphs = _triangle_graphs()
        out = model(_batch(graphs, spd=spd))
        assert out.shape == (2, 1)
        graphs[1].simplex_index_2 = torch.tensor([[2], [0], [1]])
        assert torch.allclose(model(_batch(graphs, spd=spd)), out, atol=1e-6)

    @pytest.mark.parametrize("build", [
        lambda: DeepSets(4, hidden_channels=8, n_layers=1, task_level="triangle"),
        lambda: PointNetPP(4, hidden_channels=8, sa_ratios=[0.5], sa_radii=[4.0], task_level="triangle"),
        lambda: InvariantFeatureMLP(4, 1, max_points=6, hidden_channels=8, task_level="triangle"),
    ], ids=["deepsets", "pointnetpp", "inv_feature_mlp"])
    def test_point_models_emit_one_symmetric_row_per_triangle(self, build):
        torch.manual_seed(0)
        model = build()
        model.eval()
        sets = _point_sets()
        out = model(Batch.from_data_list(sets))
        assert out.shape == (3, 1)
        sets[1].simplex_index_2 = torch.tensor([[4, 5], [0, 1], [2, 3]])
        assert torch.allclose(model(Batch.from_data_list(sets)), out, atol=1e-5)

    @pytest.mark.parametrize("build,batch", [(_sccnn, _sccnn_batch), (_cwn, _cwn_batch)],
                             ids=["sccnn", "cwn"])
    def test_simplicial_models_emit_the_masked_triangle_rows(self, build, batch):
        model = build("triangle", out_channels=3)
        model.eval()
        masked = model(batch())
        assert masked.shape == (2, 3)
        every = batch()
        every.triangle_mask = torch.ones(3, dtype=torch.bool)
        assert torch.allclose(masked, model(every)[batch().triangle_mask], atol=1e-6)
        no_mask = batch()
        del no_mask.triangle_mask
        with pytest.raises(ValueError, match="triangle_mask"):
            model(no_mask)

    @pytest.mark.parametrize("build,batch,readout,rows", [
        (lambda: GCN(in_channels=2, hidden_channels=8, out_channels=1, n_layers=1, residuals=False,
                     batch_norm=False, dropout=0.0, task_level="triangle", head_layers=2),
         lambda: _batch(_triangle_graphs()), lambda m: m.final_linear, 2),
        (lambda: GIN(2, 8, 1, 1, False, False, 0.0, task_level="triangle", head_layers=2),
         lambda: _batch(_triangle_graphs()), lambda m: m.final_linear, 2),
        (lambda: ResidualGatedGCN(hidden_channels=8, n_layers=1, in_channels=2, out_channels=1,
                                  batch_norm=False, dropout=0.0, task_level="triangle", head_layers=2),
         lambda: _batch(_triangle_graphs()), lambda m: m.final_linear, 2),
        (lambda: MLP(2, 8, 1, n_layers=1, dropout=0.0, batch_norm=False, residuals=False,
                     task_level="triangle", head_layers=2),
         lambda: _batch(_triangle_graphs()), lambda m: m.readout, 2),
        (lambda: Graphormer(hidden_channels=8, n_layers=1, in_channels=2, out_channels=1, num_heads=2,
                            dropout=0.0, max_degree=4, max_distance=4, task_level="triangle", head_layers=2),
         lambda: _batch(_triangle_graphs(), spd=True), lambda m: m.final_linear, 2),
        (lambda: DeepSets(4, hidden_channels=8, n_layers=1, task_level="triangle", head_layers=2),
         lambda: Batch.from_data_list(_point_sets()), lambda m: m.rho[1], 3),
        (lambda: PointNetPP(4, hidden_channels=8, sa_ratios=[0.5], sa_radii=[4.0], task_level="triangle",
                            head_layers=2),
         lambda: Batch.from_data_list(_point_sets()), lambda m: m.final_linear, 3),
        (lambda: InvariantFeatureMLP(4, 1, max_points=6, hidden_channels=8, task_level="triangle",
                                     head_layers=2),
         lambda: Batch.from_data_list(_point_sets()), lambda m: m.decoder[-1], 3),
        (lambda: CWN(in_channels=[3, 3, 3], hidden_channels=[4, 4, 4], n_layers=1, out_channels=1,
                     task_level="triangle", head_layers=2),
         _cwn_batch, lambda m: m.triangle_readout, 2),
        (lambda: SCCNN(in_channels=[3, 3, 3], hidden_channels=[4, 4, 4], n_layers=1, out_channels=1,
                       task_level="triangle", head_layers=2, conv_order=1, sc_order=2),
         _sccnn_batch, lambda m: m.triangle_readout, 2),
    ], ids=["gcn", "gin", "residual_gated_gcn", "mlp", "graphormer", "deepsets", "pointnetpp",
            "inv_feature_mlp", "cwn", "sccnn"])
    def test_every_model_takes_head_layers(self, build, batch, readout, rows):
        """`head_layers=2` turns the readout into an MLP before the linear layer."""
        torch.manual_seed(0)
        model = build()
        model.eval()
        assert [type(m) for m in readout(model)] == [nn.Sequential, nn.Linear]
        assert model(batch()).shape == (rows, 1)

    @pytest.mark.parametrize("task_level,rows", [("graph", 2), ("node", 7)])
    @pytest.mark.parametrize("build,batch", [
        (lambda level: CWN(in_channels=[3, 3, 3], hidden_channels=[4, 4, 4], n_layers=1, out_channels=1,
                           task_level=level, head_layers=2), _cwn_batch),
        (lambda level: SCCNN(in_channels=[3, 3, 3], hidden_channels=[4, 4, 4], n_layers=1, out_channels=1,
                             task_level=level, head_layers=2, conv_order=1, sc_order=2), _sccnn_batch),
    ], ids=["cwn", "sccnn"])
    def test_simplicial_models_take_head_layers_on_graph_and_node_tasks(self, build, batch, task_level, rows):
        torch.manual_seed(0)
        model = build(task_level)
        model.eval()
        readout = model.node_readout if hasattr(model, "node_readout") else model.graph_readout
        assert [type(m) for m in readout] == [nn.Sequential, nn.Linear]
        out = model(batch())
        assert out.shape == (rows, 1)
        if task_level == "graph":
            # The head reads the sum, so the output is no sum over cells.
            pooled = []
            readout.register_forward_hook(lambda _, args, __: pooled.append(args[0]))
            model(batch())
            assert pooled[0].shape == (2, 4)


class TestSCCNNNodeHead:
    def test_node_output_shape(self):
        model = _sccnn("node", out_channels=3)
        model.eval()
        out = model(_sccnn_batch(seed=3))
        assert out.shape == (7, 3)
        assert torch.isfinite(out).all()

    def test_node_head_is_linear_on_rank0(self):
        """Node mode swaps the three SumReadouts for one Linear head."""
        model = _sccnn("node", out_channels=3)
        assert isinstance(model.node_readout, nn.Linear)
        assert model.node_readout.in_features == 4
        assert model.node_readout.out_features == 3
        assert not hasattr(model, "readout_0")

        graph_model = _sccnn("graph", out_channels=3)
        assert not hasattr(graph_model, "node_readout")
        assert hasattr(graph_model, "readout_0")

    def test_node_head_gradient_flow(self):
        model = _sccnn("node")
        out = model(_sccnn_batch(seed=1))
        nn.MSELoss()(out, torch.zeros_like(out)).backward()
        assert model.node_readout.weight.grad.abs().sum() > 0



class TestTrainingHelpersNodeLevel:
    cfg = SimpleNamespace(trainer=SimpleNamespace(device="cpu"))

    def _expected(self, model, batch):
        y_hat = model(batch)
        y = batch.y
        return nn.MSELoss()(y_hat, y).item(), (y_hat - y).abs().mean().item()

    def test_train_loss_and_metric_cover_every_node(self):
        import torchmetrics

        model = _gcn("node")
        reference = copy.deepcopy(model)
        batch = _batch()
        expected_loss, expected_mae = self._expected(reference, batch)

        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        metrics = train(
            model, optimizer, [batch], nn.MSELoss(),
            [("mae", torchmetrics.MeanAbsoluteError())], self.cfg,
        )

        assert metrics["train/loss"] == pytest.approx(expected_loss, rel=1e-5)
        assert metrics["train/mae"] == pytest.approx(expected_mae, rel=1e-5)

    def test_validate_covers_every_node(self):
        import torchmetrics

        model = _gcn("node")
        model.eval()
        batch = _batch()
        expected_loss, expected_mae = self._expected(model, batch)

        metrics = validate(
            model, [batch], nn.MSELoss(),
            [("mae", torchmetrics.MeanAbsoluteError())], self.cfg,
        )

        assert metrics["val/loss"] == pytest.approx(expected_loss, rel=1e-5)
        assert metrics["val/mae"] == pytest.approx(expected_mae, rel=1e-5)

    def test_regression_test_scores_every_row(self):
        """A model echoing the targets is perfect on per-vertex batches."""

        class Echo(nn.Module):
            def forward(self, batch):
                return batch.y

        run = _FakeRun()
        cfg = SimpleNamespace(
            task=SimpleNamespace(task_type="regression", task_level="node"),
            trainer=SimpleNamespace(device="cpu"),
        )
        batches = [
            Data(y=torch.tensor([[2.0], [4.0]])),
            Data(y=torch.tensor([[-20.0], [6.0], [8.0]])),
        ]
        _test_entrypoint(
            Echo(), batches, [("rounded_accuracy", RoundedAccuracy())], {},
            run, cfg, epoch=0,
        )
        assert run.logged[0]["test/rounded_accuracy"] == pytest.approx(1.0)

    def test_classification_test_names_classes_from_the_mapping(
        self, monkeypatch
    ):
        """Per-vertex `label` rows name the confusion-matrix classes,
        as the per-sample `label` does at graph level."""
        captured = {}

        def fake_confusion_matrix(**kwargs):
            captured.update(kwargs)
            return None

        monkeypatch.setattr(
            "src.utils.train_utils.wandb.plot.confusion_matrix",
            fake_confusion_matrix,
        )

        class Logits(nn.Module):
            def forward(self, batch):
                return nn.functional.one_hot(batch.y, 3).float()

        batch = Data(
            y=torch.tensor([2, 0, 1, 1]), label=torch.tensor([4, -20, 2, 2])
        )
        run = _FakeRun()
        cfg = SimpleNamespace(
            task=SimpleNamespace(task_type="classification", task_level="node"),
            trainer=SimpleNamespace(device="cpu"),
        )

        _test_entrypoint(
            Logits(), [batch], [], {-20: 0, 2: 1, 4: 2}, run, cfg, epoch=0
        )

        assert captured["class_names"] == ["-20", "2", "4"]
        assert captured["y_true"] == [2, 0, 1, 1]
        assert captured["preds"] == [2, 0, 1, 1]


class TestSimplicialModelsBatching:
    @pytest.mark.parametrize("build", [_cwn, _sccnn], ids=["cwn", "sccnn"])
    def test_node_outputs_equal_per_complex_outputs(self, build):
        """collate_simplicial offsets every connectivity by its own rank
        counts; the batched rows must equal the per-complex outputs."""
        from src.utils.data_loading import collate_simplicial

        model = build("node", out_channels=2)
        model.eval()
        complexes = [_complex(3, 5, 2, seed=1), _complex(4, 3, 1, seed=2)]

        batched = model(collate_simplicial(complexes))
        single = torch.cat([model(collate_simplicial([c])) for c in complexes])

        assert batched.shape == (7, 2)
        assert torch.allclose(batched, single, atol=1e-5)


class TestCollateSimplicialNodeLevel:
    def test_node_targets_are_concatenated(self):
        """The simplicial collate must carry the per-vertex `y` through
        like `x_0`, aligned with `batch_0`."""
        from src.utils.data_loading import collate_simplicial

        def complex_(n_vertices, offset):
            n_edges = n_vertices
            incidence = torch.sparse_coo_tensor(
                torch.tensor([[0, 1], [0, 0]]), torch.tensor([1.0, -1.0]),
                (n_vertices, n_edges),
            )
            return Data(
                x_0=torch.randn(n_vertices, 2),
                x_1=torch.randn(n_edges, 2),
                incidence_1=incidence,
                dimension=torch.tensor(1),
                y=(torch.arange(n_vertices, dtype=torch.float) + offset)
                .view(-1, 1),
            )

        batch = collate_simplicial([complex_(3, 10), complex_(4, 20)])

        assert batch.y.shape == (7, 1)
        assert batch.y.flatten().tolist() == [10, 11, 12, 20, 21, 22, 23]
        assert batch.batch_0.tolist() == [0, 0, 0, 1, 1, 1, 1]
        assert batch.x_0.shape == (7, 2)

    def test_triangle_index_is_concatenated_with_vertex_offsets(self):
        from src.utils.data_loading import collate_simplicial

        first = Data(x_0=torch.randn(3, 2), dimension=torch.tensor(0),
                     simplex_index_2=torch.tensor([[0], [1], [2]]),
                     triangle_mask=torch.tensor([False, True]))
        second = Data(x_0=torch.randn(4, 2), dimension=torch.tensor(0),
                      simplex_index_2=torch.tensor([[0, 1], [1, 2], [2, 3]]),
                      triangle_mask=torch.tensor([True, False, True]))

        batch = collate_simplicial([first, second])

        assert batch.simplex_index_2.tolist() == [[0, 3, 4], [1, 4, 5], [2, 5, 6]]
        assert batch.triangle_mask.tolist() == [False, True, True, False, True]



def _create_model_cfg(model, task_level):
    return SimpleNamespace(
        model=model,
        task=SimpleNamespace(task_type="regression", task_level=task_level),
        dataset=SimpleNamespace(),
        trainer=SimpleNamespace(device="cpu"),
        compile=False,
    )


class TestCreateModelTaskLevel:
    @pytest.fixture(autouse=True)
    def _fake_instantiate(self, monkeypatch):
        def fake(model_cfg, **kwargs):
            return nn.Linear(1, model_cfg.out_channels)

        monkeypatch.setattr("main.hydra.utils.instantiate", fake)

    def test_task_level_is_set_from_the_task(self):
        cfg = _create_model_cfg(
            SimpleNamespace(in_channels=1, out_channels=1, task_level="graph"),
            "node",
        )
        main.create_model(cfg, num_features=1, label_to_index={})
        assert cfg.model.task_level == "node"
        assert cfg.model.out_channels == 1

    def test_graph_level_is_set_too(self):
        cfg = _create_model_cfg(
            SimpleNamespace(in_channels=1, out_channels=1), "graph"
        )
        main.create_model(cfg, num_features=1, label_to_index={})
        assert cfg.model.task_level == "graph"

    def test_unknown_task_level_rejected(self):
        """A typo must not silently select the node-level head."""
        cfg = _create_model_cfg(
            SimpleNamespace(in_channels=1, out_channels=1, task_level="graph"),
            "edge",
        )
        with pytest.raises(ValueError, match="task_level"):
            main.create_model(cfg, num_features=1, label_to_index={})


class TestTaskToTransformNodeLevel:
    @staticmethod
    def _cfg(task_type):
        return SimpleNamespace(
            task=SimpleNamespace(
                name="ChernNode", task_type=task_type, task_level="node",
                target="c2",
            ),
            dataset=SimpleNamespace(dimension=4),
        )

    def test_node_regression(self):
        transform = main.task_to_transform(self._cfg("regression"))
        assert isinstance(transform, AttributeToNodeRegressionTransform)
        assert transform.source == "c2"

        data = transform(Data(c2=[-20, 2, 4]))
        assert data.y.flatten().tolist() == [-20.0, 2.0, 4.0]

    def test_node_classification_stores_raw_values(self):
        """Like graph-level: raw values in `y` and `label`, remapped over
        the train split by `create_dataset`."""
        transform = main.task_to_transform(self._cfg("classification"))
        assert isinstance(transform, AttributeToNodeClassTransform)
        assert transform.mapping is None

        data = transform(Data(c2=[4, 2, -20]))
        assert data.y.tolist() == [4, 2, -20]
        assert data.label.tolist() == [4, 2, -20]
