import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Data

import main
from main import create_loaders, create_model, training_loop
from src.utils.data_loading import PointBudgetBatchSampler


@pytest.mark.parametrize("num_workers", [0, 1])
def test_create_loaders_keeps_workers_resident_only_for_train_and_val(num_workers):
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            batch_size=1, num_workers=num_workers, pin_memory=False
        ),
        dataset=SimpleNamespace(
            transform=SimpleNamespace(
                select_features=SimpleNamespace(representation="graph")
            )
        ),
    )
    dataset = [
        Data(
            x=torch.ones(1, 1),
            y=torch.tensor(0),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        )
    ]

    train, val, test, ood_loaders = create_loaders(
        cfg, dataset, dataset, dataset, {"ood_bary1": dataset}
    )

    resident = num_workers > 0
    assert train.persistent_workers == resident
    assert val.persistent_workers == resident
    assert not test.persistent_workers
    assert list(ood_loaders) == ["ood_bary1"]
    assert not any(loader.persistent_workers for loader in ood_loaders.values())


def test_create_model_updates_runtime_output_channels(monkeypatch):
    captured = {}

    def fake_instantiate(model_cfg, **kwargs):
        captured["configured_out_channels"] = model_cfg.out_channels
        captured.update(kwargs)
        return torch.nn.Linear(1, model_cfg.out_channels)

    monkeypatch.setattr("main.hydra.utils.instantiate", fake_instantiate)
    cfg = SimpleNamespace(
        model=SimpleNamespace(in_channels=1, out_channels=1),
        task=SimpleNamespace(task_type="classification", task_level="graph"),
        dataset=SimpleNamespace(
            transform=SimpleNamespace(
                select_features=SimpleNamespace(representation="graph")
            )
        ),
        trainer=SimpleNamespace(device="cpu"),
        compile=False,
    )

    create_model(cfg, num_features=1, label_to_index={4: 0, 12: 1, 20: 2})

    assert cfg.model.out_channels == 3
    assert captured == {"configured_out_channels": 3, "in_channels": 1}


@pytest.mark.parametrize(
    ("max_epoch", "early_stopping", "message"),
    [(0, 1, "max_epoch"), (1, 0, "early_stopping")],
)
def test_training_loop_rejects_configuration_without_an_epoch(
    max_epoch, early_stopping, message
):
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            max_epoch=max_epoch,
            early_stopping=early_stopping,
        )
    )

    with pytest.raises(ValueError, match=message):
        training_loop(None, None, None, None, None, cfg, {})


class BatchLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 2)

    def forward(self, batch):
        return self.linear(batch.x)


class FakeRun:
    name = "test-run"
    id = "test-run"
    summary = {}

    def log(self, values):
        pass


def test_training_loop_saves_typed_label_mapping(tmp_path):
    cfg = OmegaConf.create(
        {
            "checkpoint_path": str(tmp_path),
            "trainer": {
                "max_epoch": 1,
                "early_stopping": 1,
                "max_hours": None,
                "device": "cpu",
                "scheduler_patience": 10,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
            },
            "task": {"loss": {"_target_": "torch.nn.CrossEntropyLoss"}},
        }
    )
    batch = Data(
        x=torch.tensor([[0.0], [1.0]]),
        y=torch.tensor([0, 1]),
    )

    run = FakeRun()
    training_loop(
        [batch], [batch], BatchLinear(), [], run, cfg, {4: 0, 12: 1}
    )

    with open(tmp_path / "test-run" / "label_to_index.json") as file:
        records = json.load(file)
    assert records == [{"label": 4, "index": 0}, {"label": 12, "index": 1}]
    assert {"val/loss", "train_eval/loss"} <= set(run.summary)


class EpochRun(FakeRun):
    def __init__(self):
        self.summary = {}
        self.epochs = []

    def log(self, values):
        self.epochs.append(values["epoch"])


class KilledRun(EpochRun):
    """Dies while logging epoch 1, after the state of epoch 0 was saved."""

    def log(self, values):
        if values["epoch"] == 1:
            raise KeyboardInterrupt


def test_training_loop_resume_matches_an_uninterrupted_run(tmp_path):
    def cfg(max_epoch, resume_dir):
        return OmegaConf.create({
            "checkpoint_path": str(tmp_path / "plain"),
            "resume_dir": resume_dir,
            "trainer": {"max_epoch": max_epoch, "early_stopping": 10, "device": "cpu", "scheduler_patience": 10,
                        "learning_rate": 0.1, "weight_decay": 0.0, "max_hours": None},
            "task": {"loss": {"_target_": "torch.nn.CrossEntropyLoss"}},
        })

    batch = Data(x=torch.tensor([[0.0], [1.0], [2.0]]), y=torch.tensor([0, 1, 1]))
    torch.manual_seed(0)
    full, _ = training_loop([batch], [batch], BatchLinear(), [], EpochRun(), cfg(3, None), {0: 0, 1: 1})

    resume_dir = str(tmp_path / "resume")
    torch.manual_seed(0)
    with pytest.raises(KeyboardInterrupt):
        training_loop([batch], [batch], BatchLinear(), [], KilledRun(), cfg(3, resume_dir), {0: 0, 1: 1})
    # A requeued job builds a fresh model; the saved state must replace its weights.
    torch.manual_seed(1)
    run = EpochRun()
    resumed, last_epoch = training_loop([batch], [batch], BatchLinear(), [], run, cfg(3, resume_dir), {0: 0, 1: 1})

    assert run.epochs == [1, 2]
    assert last_epoch == 2
    for a, b in zip(full.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)

    with pytest.raises(ValueError, match="another config"):
        training_loop([batch], [batch], BatchLinear(), [], EpochRun(), cfg(4, resume_dir), {0: 0, 1: 1})


class FakeMantraDataset:
    """Stands in for MantraDataset: records kwargs, applies `transform` on access."""

    instances = []

    def __init__(self, split_type, transform=None, pre_transform=None, **kwargs):
        self.split_type = split_type
        self.transform = transform
        self.pre_transform = pre_transform
        self.kwargs = kwargs
        self.items = [
            Data(x=torch.ones(1, 1), betti_numbers=[1, 0, 1]),
            Data(x=torch.ones(1, 1), betti_numbers=[1, 1, 0]),
        ]
        FakeMantraDataset.instances.append(self)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        data = self.items[index].clone()
        return data if self.transform is None else self.transform(data)


def test_create_dataset_keeps_task_transform_out_of_the_cache(monkeypatch):
    import main as main_module

    FakeMantraDataset.instances.clear()
    monkeypatch.setattr(main_module, "MantraDataset", FakeMantraDataset)
    cfg = OmegaConf.create(
        {
            "torch_seed": 0,
            "task": {
                "name": "Orientability",
                "task_type": "classification",
                "task_level": "graph",
            },
            "dataset": {
                "type": "mantra",
                "transform": {},
                "transform_order": [],
                "root": "unused",
                "dimension": 2,
                "version": "latest",
                "balanced": False,
                "local_path": None,
                "seed": 0,
                "reload": False,
                "train_parameters": {"split": {"train": 0.6, "val": 0.2, "test": 0.2}},
                "min_sample_per_class": 0,
                "use_stratified": False,
                "max_vertices": None,
                "n_moves": 1,
                "target_count": None,
                "use_surgery": False,
                "max_ood_size_per_class": 100,
                "ood_evaluations": {"bary1": {"division_type": "barycentric"}},
            },
        }
    )

    train, val, test_ds, ood, label_to_index = main_module.create_dataset(cfg)

    assert label_to_index == {0: 0, 1: 1}
    assert list(ood) == ["ood_bary1"]
    for dataset in (train, val, test_ds, *ood.values()):
        assert len(dataset.pre_transform.transforms) == 0
        assert [int(dataset[i].y) for i in range(2)] == [1, 0]
    assert ood["ood_bary1"].kwargs["division_type"] == "barycentric"


def test_create_dataset_follows_transform_order_with_gaps(monkeypatch):
    import main as main_module

    FakeMantraDataset.instances.clear()
    monkeypatch.setattr(main_module, "MantraDataset", FakeMantraDataset)
    cfg = OmegaConf.create(
        {
            "torch_seed": 0,
            "task": {
                "name": "Orientability",
                "task_type": "classification",
                "task_level": "graph",
            },
            "dataset": {
                "type": "mantra",
                "transform": {
                    "second": {"_target_": "torch_geometric.transforms.ToUndirected"},
                    "first": {"_target_": "torch_geometric.transforms.ToUndirected"},
                },
                "transform_order": ["first", "unused", "second"],
                "root": "unused",
                "dimension": 2,
                "version": "latest",
                "balanced": False,
                "local_path": None,
                "seed": 0,
                "reload": False,
                "train_parameters": {"split": {"train": 0.6, "val": 0.2, "test": 0.2}},
                "min_sample_per_class": 0,
                "use_stratified": False,
                "max_vertices": None,
                "n_moves": 1,
                "target_count": None,
                "use_surgery": False,
                "max_ood_size_per_class": 100,
                "ood_evaluations": {},
            },
        }
    )

    train, *_ = main_module.create_dataset(cfg)

    assert len(train.pre_transform.transforms) == 2
    assert all(t is not None for t in train.pre_transform.transforms)

    cfg.dataset.transform_order = ["first"]
    with pytest.raises(ValueError, match="second"):
        main_module.create_dataset(cfg)


def test_mantra_commit_names_the_imported_checkout(tmp_path, monkeypatch):
    import subprocess

    import mantra

    root = Path(mantra.__file__).parent.parent
    if (root / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        assert main.mantra_commit().removesuffix("-dirty") == head
    # A package outside a checkout has no commit, also inside another repository.
    (tmp_path / "mantra").mkdir()
    monkeypatch.setattr(mantra, "__file__", str(tmp_path / "mantra" / "__init__.py"))
    assert main.mantra_commit() == ""



def _sized(sizes):
    ends = torch.tensor([0, *sizes]).cumsum(0)
    return SimpleNamespace(
        slices={"coords": ends}, indices=lambda: range(len(sizes))
    )


def test_point_budget_batches_cover_every_sample_in_order():
    sizes = [5, 5, 5, 9, 2, 40, 12]
    batches = list(PointBudgetBatchSampler(_sized(sizes), 12, train=False))
    assert batches == [[0, 1], [2], [3, 4], [5], [6]]


def test_point_budget_training_batches_are_shuffled_without_the_leftover():
    torch.manual_seed(0)
    sampler = PointBudgetBatchSampler(_sized([5] * 11), 10, train=True)
    first, second = list(sampler), list(sampler)
    assert first != second
    for batches in (first, second):
        assert [len(batch) for batch in batches] == [2] * 5
        assert len({i for batch in batches for i in batch}) == 10
