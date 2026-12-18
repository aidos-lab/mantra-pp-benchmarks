import hashlib
import json
import math
import subprocess
import time
import uuid

import wandb
from omegaconf import OmegaConf

import hydra
from hydra.core.config_store import ConfigStore

import mantra
import torch
import os
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.transforms import Compose


from mantra.datasets import CalabiYau, MantraDataset, CalabiYauDataset
from mantra.representations.internal import SimplexTrie
from mantra.representations.internal.simplex_trie import SimplexNode
from mantra.transforms.task_transforms import (
    AttributeToClassTransform,
    AttributeToNodeClassTransform,
    AttributeToNodeRegressionTransform,
    AttributeToRegressionTransform,
    BettiToClassTransform,
    NameToClass2MTransform,
    NameToClass3MTransform,
    OrientableToClassTransform,
)

from src.schema import RootConfig
from src.transforms import RemapLabels
from src.utils.logging import log_metrics
from src.utils.data_loading import PointBudgetBatchSampler, collate_simplicial
from src.utils.train_utils import train, validate, test, init_metrics
from src.utils.gpu_utils import is_blackwell_gpu, set_gpu_configs

from tqdm import tqdm
from torch_geometric.profile import count_parameters

torch.serialization.add_safe_globals([SimplexNode, SimplexTrie])


cs = ConfigStore().instance()
cs.store(name="main_conf", node=RootConfig)


torch._dynamo.config.capture_scalar_outputs = True

def task_to_transform(cfg):
    """Label transform of the task, i.e. the transform writing `data.y`.

    The MANTRA tasks are keyed by name. Every other task reads the raw
    attribute `task.target`; classification stores the raw value, which
    `create_dataset` remaps over the train split. `task.task_level=node`,
    `triangle` or `candidate` selects the per-simplex variants, which read
    one value per vertex, per triangle or per candidate triangle.
    """
    task_level = cfg.task.task_level

    if cfg.task.name == "BettiNumbers":
        return BettiToClassTransform(cfg.dataset.dimension)
    elif cfg.task.name == "Orientability":
        return OrientableToClassTransform()
    elif cfg.task.name == "Name":
        if cfg.dataset.dimension == 2:
            return NameToClass2MTransform()
        elif cfg.dataset.dimension == 3:
            return NameToClass3MTransform()
        else:
            raise ValueError("Invalid dimension")
    elif cfg.task.task_type == "regression":
        if task_level in ("node", "triangle", "candidate"):
            return AttributeToNodeRegressionTransform(cfg.task.target)
        return AttributeToRegressionTransform(cfg.task.target)
    elif cfg.task.task_type == "classification":
        if task_level in ("node", "triangle", "candidate"):
            return AttributeToNodeClassTransform(cfg.task.target, None)
        return AttributeToClassTransform(cfg.task.target, None)
    else:
        raise ValueError("Invalid task")


def mantra_commit() -> str:
    """Commit of the mantra checkout a run imports, `-dirty` with local changes.

    mantra is an editable path dependency, so no lock file records its
    code. Empty when mantra is not installed from a git checkout.
    """
    root = os.path.dirname(os.path.dirname(mantra.__file__))
    if not os.path.exists(os.path.join(root, ".git")):
        return ""
    describe = ["git", "-C", root, "describe", "--always", "--dirty", "--abbrev=40", "--exclude", "*"]
    return subprocess.run(describe, capture_output=True, text=True).stdout.strip()


def cache_name(dataset_cfg):
    """Name of the cached variant: a hash of its transform config.

    `MantraDataset` and `CalabiYau` key their processed directory on this
    name, so a root can hold several transform stacks side by side and a
    changed stack never reads a stale cache.
    """
    chain = OmegaConf.to_container(dataset_cfg.transform, resolve=True)
    order = list(dataset_cfg.transform_order)
    digest = hashlib.sha1(repr((chain, order)).encode()).hexdigest()
    return f"t{digest[:10]}"


def _target_values(dataset):
    """Set of the raw class labels in `dataset`, scalar or per vertex."""
    return {
        int(value)
        for data in dataset
        for value in data.y.reshape(-1).tolist()
    }


def create_dataset(cfg):
    """Build the train/val/test datasets and one OOD dataset per table entry.

    The representation and encoding transforms run once as the
    `pre_transform` of the cache named by `cache_name`; only the task
    transform (and the label remap for classification) runs on access.
    `dataset.ood_evaluations` maps a name to the subdivision arguments of
    `MantraDataset` (`division_type` plus `graded_vertex_number`,
    `fraction` or `round`); each entry becomes an `ood` split built from
    the same cached test entries and logged under `ood_<name>/`. The
    `ood` config group fills the table, and it is empty by default.
    `dataset.reload` rebuilds the splits once and every OOD split of the
    run.
    The `cy` dataset uses the same cache layout through `CalabiYauDataset`;
    its OOD splits are the parquet files of `dataset.ood_paths`, each
    evaluated whole. `dataset.test_by` adds the test split by the values
    of an attribute, named `<prefix><value>`.

    Returns
    -------
    tuple
        Train, val and test datasets, the dict of OOD datasets keyed
        `ood_<name>`, and the label-to-index map (empty for regression).
    """
    torch.manual_seed(cfg.torch_seed)

    dataset_cfg = cfg.dataset
    transform_cfg = dataset_cfg.transform
    transform_order = dataset_cfg.transform_order
    is_cy = dataset_cfg.type == "cy"


    missing = [name for name in transform_cfg if name not in transform_order]
    if missing:
        raise ValueError(f"Transforms {missing} are not in dataset.transform_order")
    transforms = [
        hydra.utils.instantiate(transform_cfg[name])
        for name in transform_order
        if name in transform_cfg
    ]

    task_transform = task_to_transform(cfg)

    split = dataset_cfg.train_parameters.split

    if is_cy:
        pre_transform = Compose(transforms)
        dataset_parameters = {
            "root": dataset_cfg.root,
            "name": cache_name(dataset_cfg),
            "version": dataset_cfg.version,
            "local_path": dataset_cfg.local_path,
            "limit": dataset_cfg.limit,
            "seed": dataset_cfg.seed,
            "split_proportions": [split.train, split.val, split.test],
            "stratified": dataset_cfg.use_stratified,
            "label_source": dataset_cfg.label_source,
            "min_sample_per_class": dataset_cfg.min_sample_per_class,
            "pre_transform": pre_transform,
            "pre_transform_workers": dataset_cfg.pre_transform_workers,
            "transform": task_transform,
        }

        if dataset_cfg.group_by:  # needs mantra's grouped split (cy-experiments)
            dataset_parameters["group_by"] = dataset_cfg.group_by

        train_dataset = CalabiYauDataset(
            split_type="train", force_reload=dataset_cfg.reload, **dataset_parameters
        )
        if dataset_cfg.train_fraction is not None:
            if not 0 < dataset_cfg.train_fraction <= 1:
                raise ValueError("dataset.train_fraction must be in (0, 1]")
            # Fractions are nested, and cycling keeps the steps per epoch.
            order = torch.randperm(
                len(train_dataset),
                generator=torch.Generator().manual_seed(dataset_cfg.seed),
            )
            kept = order[: max(1, round(dataset_cfg.train_fraction * len(order)))]
            train_dataset = train_dataset[kept[torch.arange(len(order)) % len(kept)]]
        val_dataset = CalabiYauDataset(split_type="val", **dataset_parameters)
        test_dataset = CalabiYauDataset(split_type="test", **dataset_parameters)
        ood_datasets = {}
        for name, path in dataset_cfg.ood_paths.items():
            if dataset_cfg.ood_split:
                # The split a run trained on the whole of this file gets.
                ood_datasets[f"ood_{name}"] = CalabiYauDataset(
                    split_type=dataset_cfg.ood_split,
                    force_reload=dataset_cfg.reload,
                    **{**dataset_parameters, "local_path": path, "limit": None},
                )
            else:
                ood_datasets[f"ood_{name}"] = CalabiYau(
                    root=dataset_cfg.root,
                    name=cache_name(dataset_cfg),
                    version=dataset_cfg.version,
                    local_path=path,
                    pre_transform=pre_transform,
                    pre_transform_workers=dataset_cfg.pre_transform_workers,
                    transform=task_transform,
                    force_reload=dataset_cfg.reload,
                )
        for prefix, key in dataset_cfg.test_by.items():
            values = torch.tensor([int(data[key]) for data in test_dataset])
            for value in values.unique().tolist():
                ood_datasets[f"{prefix}{value}"] = test_dataset[values == value]
    else:
        dataset_parameters = {
            "root": dataset_cfg.root,
            "name": cache_name(dataset_cfg),
            "dimension": dataset_cfg.dimension,
            "version": dataset_cfg.version,
            "balanced": dataset_cfg.balanced,
            "local_path": dataset_cfg.local_path,
            "seed": dataset_cfg.seed,
            "split_proportions": [split.train, split.val, split.test],
            "min_sample_per_class": dataset_cfg.min_sample_per_class,
            "stratified": dataset_cfg.use_stratified,
            "max_vertices": dataset_cfg.max_vertices,
            "n_moves": dataset_cfg.n_moves,
            "target_count": dataset_cfg.target_count,
            "use_surgery": dataset_cfg.use_surgery,
            "max_ood_size_per_class": dataset_cfg.max_ood_size_per_class,
            "pre_transform": Compose(transforms),
            "transform": task_transform,
        }

        # force_reload removes every cached file, so only the train split sets it.
        train_dataset = MantraDataset(
            split_type="train", force_reload=dataset_cfg.reload, **dataset_parameters
        )
        val_dataset = MantraDataset(split_type="val", **dataset_parameters)
        test_dataset = MantraDataset(split_type="test", **dataset_parameters)

        ood_evaluations = OmegaConf.to_container(dataset_cfg.ood_evaluations, resolve=True)
        ood_datasets = {
            f"ood_{name}": MantraDataset(split_type="ood", **dataset_parameters, **kwargs)
            for name, kwargs in ood_evaluations.items()
        }

    label_to_index = {}

    if cfg.task.task_type == "classification":
        labels = sorted(_target_values(train_dataset))
        label_to_index = {label: index for index, label in enumerate(labels)}
        held_out = [val_dataset, test_dataset]
        if is_cy:
            held_out += ood_datasets.values()
        unseen = set().union(*map(_target_values, held_out)) - set(labels)
        if unseen:
            raise ValueError(
                f"Classes {sorted(unseen)} occur in val/test or an OOD file "
                "but not in train; change dataset.seed, raise "
                "dataset.min_sample_per_class or run the task as regression"
            )
        remap_labels = RemapLabels(label_to_index)

        for dataset in (train_dataset, val_dataset, test_dataset, *ood_datasets.values()):
            dataset.transform = Compose([dataset.transform, remap_labels])

    return train_dataset, val_dataset, test_dataset, ood_datasets, label_to_index


def create_loaders(cfg, train_dataset, val_dataset, test_dataset, ood_datasets=None):
    trainer_cfg = cfg.trainer
    persistent_workers = trainer_cfg.num_workers > 0

    is_graph_representation = "x_0" not in train_dataset[0]

    loader_kwargs = dict(
        batch_size=trainer_cfg.batch_size,
        num_workers=trainer_cfg.num_workers,
        pin_memory=trainer_cfg.pin_memory,
    )
    if is_graph_representation:
        loader_cls = PyGDataLoader
    else:
        loader_cls = DataLoader
        loader_kwargs["collate_fn"] = collate_simplicial

    budget = getattr(trainer_cfg, "points_per_batch", None)
    if budget is not None:
        del loader_kwargs["batch_size"]

        def capped(dataset, train=False, **kwargs):
            sampler = PointBudgetBatchSampler(dataset, budget, train)
            return loader_cls(dataset, batch_sampler=sampler, **loader_kwargs, **kwargs)

        resident = dict(persistent_workers=persistent_workers)
        return (
            capped(train_dataset, train=True, **resident),
            capped(val_dataset, **resident),
            capped(test_dataset),
            {name: capped(dataset) for name, dataset in (ood_datasets or {}).items()},
        )

    train_loader = loader_cls(
        train_dataset, shuffle=True, persistent_workers=persistent_workers, **loader_kwargs
    )
    val_loader = loader_cls(
        val_dataset, shuffle=False, persistent_workers=persistent_workers, **loader_kwargs
    )
    eval_kwargs = dict(loader_kwargs)
    if getattr(trainer_cfg, "eval_batch_size", None):
        eval_kwargs["batch_size"] = trainer_cfg.eval_batch_size

    test_loader = loader_cls(test_dataset, shuffle=False, **eval_kwargs)
    ood_loaders = {
        name: loader_cls(dataset, shuffle=False, **eval_kwargs)
        for name, dataset in (ood_datasets or {}).items()
    }

    return train_loader, val_loader, test_loader, ood_loaders

class RescaleOutput(torch.nn.Module):
    """Map a model's output from standardised to target units.

    The wrapped model predicts a zero-mean, unit-variance quantity;
    `mean + std * f(x)` is what the loss and the metrics see.
    """

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, batch):
        return self.mean + self.std * self.model(batch)


def create_model(cfg, num_features, label_to_index, target_mean_std=None):
    """Instantiate the configured model; for regression, `target_mean_std`
    of the train split rescales its output to target units."""
    cfg.model.out_channels = (
        len(label_to_index) if cfg.task.task_type == "classification" else 1
    )

    # Models branch on the string, so a typo must not pick a head silently.
    task_level = cfg.task.task_level
    if task_level not in ("graph", "node", "triangle", "candidate"):
        raise ValueError(
            f"task.task_level must be 'graph', 'node', 'triangle' or 'candidate', got {task_level!r}"
        )
    cfg.model.task_level = task_level

    in_channels = num_features

    #NOTE: Model initialization
    model = hydra.utils.instantiate(cfg.model, in_channels=in_channels)
    if target_mean_std is not None and cfg.task.task_type == "regression":
        model = RescaleOutput(model, *target_mean_std)
    model = model.to(cfg.trainer.device)

    # Only compile on GPU
    if is_blackwell_gpu(cfg) and cfg.compile:
        model = torch.compile(model, dynamic=True)

    return model


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: RootConfig):

    OmegaConf.resolve(cfg)

    set_gpu_configs(cfg)

    # ---- Dataset -----

    train_ds, val_ds, test_ds, ood_ds, label_to_index = create_dataset(cfg)
    train_dl, val_dl, test_dl, ood_dls = create_loaders(cfg, train_ds, val_ds, test_ds, ood_ds)

    sample = train_ds[0]
    is_graph_representation = "x_0" not in sample

    if is_graph_representation:
        num_features = sample.x.shape[1]
    else:
        num_features = [
            sample[f"x_{dim}"].shape[1]
            for dim in range(int(sample.dimension.item()) + 1)
            if f"x_{dim}" in sample
        ]

    # ----- Model ----
    target_mean_std = None
    if cfg.task.task_type == "regression":
        # Raw train-split target column; one entry per vertex or triangle below graph level.
        values = train_ds._data[cfg.task.target]
        if cfg.dataset.train_fraction is not None:
            # The labels outside the kept share count as unknown.
            ends = train_ds.slices[cfg.task.target]
            values = torch.cat(
                [values[ends[i] : ends[i + 1]] for i in sorted(set(train_ds.indices()))]
            )
        values = values.reshape(-1).float()
        target_mean_std = values.mean().item(), values.std().clamp_min(1e-6).item()
    model = create_model(cfg, num_features, label_to_index, target_mean_std)

    print(f"Model parameters: {count_parameters(model)}")

    os.makedirs(cfg.checkpoint_path, exist_ok=True)

    conf_dict = OmegaConf.to_container(cfg, resolve=True)
    conf_dict["mantra_commit"] = mantra_commit()

    # A requeued job reattaches to its W&B run; the id is written before init so a kill during init keeps it.
    run_id = None
    if cfg.resume_dir:
        os.makedirs(cfg.resume_dir, exist_ok=True)
        id_file = os.path.join(cfg.resume_dir, "wandb_id")
        if os.path.exists(id_file):
            with open(id_file) as f:
                run_id = f.read().strip()
        if not run_id:
            run_id = uuid.uuid4().hex[:8]
            with open(id_file, "w") as f:
                f.write(run_id)

    with wandb.init(entity=cfg.logger.entity, project=cfg.logger.project, config=conf_dict,
                    id=run_id, resume="allow" if run_id else None) as run:
        run.log({"model_parameters": count_parameters(model)})
        accuracies = init_metrics(cfg)
        last_epoch = 0
        if cfg.train:
            model, last_epoch = training_loop(train_dl, val_dl, model, accuracies, run, cfg, label_to_index)

        test(model, test_dl, accuracies, label_to_index, run, cfg, epoch=last_epoch)

        for name, loader in ood_dls.items():
            test(model, loader, accuracies, label_to_index, run, cfg, epoch=last_epoch, split=name)
        run.summary.update({f"{name}/size": len(loader.dataset) for name, loader in ood_dls.items()})


def training_loop(train_dataloader, val_dataloader, model, accuracies, run, cfg, label_to_index):
    MAX_EPOCH = cfg.trainer.max_epoch
    if MAX_EPOCH <= 0:
        raise ValueError("trainer.max_epoch must be greater than zero")
    if cfg.trainer.early_stopping <= 0:
        raise ValueError("trainer.early_stopping must be greater than zero")

    if is_blackwell_gpu(cfg):
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(cfg.trainer.learning_rate), weight_decay=cfg.trainer.weight_decay,
            fused=True
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(cfg.trainer.learning_rate), weight_decay=cfg.trainer.weight_decay,
        )


    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=cfg.trainer.scheduler_patience
    )
    loss_fn = hydra.utils.instantiate(cfg.task.loss)

    early_stopping_cnt = cfg.trainer.early_stopping
    last_val_loss = None
    last_epoch = 0
    start_epoch = 0

    resume_dir = cfg.get("resume_dir")
    checkpoint_dir = resume_dir or os.path.join(cfg.checkpoint_path, run.name or run.id)
    os.makedirs(checkpoint_dir, exist_ok=True)
    state_path = os.path.join(checkpoint_dir, "state.pt")
    if resume_dir and os.path.exists(state_path):
        state = torch.load(state_path, weights_only=False)
        if state["config"] != OmegaConf.to_yaml(cfg):
            raise ValueError(f"{state_path} was written by a run with another config")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if torch.cuda.is_available() and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        early_stopping_cnt = state["early_stopping_cnt"]
        last_val_loss = state["last_val_loss"]
        best_val_metrics = state["best_val_metrics"]
        last_epoch = state["epoch"]
        start_epoch = state["epoch"] + 1
        print(f"Resuming after epoch {last_epoch} from {state_path}")

    with open(os.path.join(checkpoint_dir, "label_to_index.json"), "w") as f:
        json.dump(
            [
                {"label": label, "index": index}
                for label, index in label_to_index.items()
            ],
            f,
        )
    with open(os.path.join(checkpoint_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    # Go over each epoch
    training_start = time.perf_counter()
    for epoch in (pbar := tqdm(range(start_epoch, MAX_EPOCH))):

        if early_stopping_cnt == 0:
            print("Early stopping...")
            break
        if cfg.trainer.max_hours and time.perf_counter() - training_start > 3600 * cfg.trainer.max_hours:
            print(f"Stopping after {cfg.trainer.max_hours} hours...")
            break

        last_epoch = epoch

        # Train
        epoch_start = time.perf_counter()
        train_metrics = train(model, optimizer, train_dataloader, loss_fn, accuracies, cfg)
        train_metrics['train/epoch_time_s'] = time.perf_counter() - epoch_start

        # Validation
        val_metrics = validate(model, val_dataloader, loss_fn, accuracies, cfg)

        # Construct the progress bar
        pbar_str = ""
        for k,v in {**train_metrics, **val_metrics}.items():
            if 'loss' in k:
                pbar_str += f"{k}: {v:.5f},"
            else:
                pbar_str += f"{k}: {v:.2f},"

        pbar.set_description(pbar_str)

        log_metrics({**train_metrics, **val_metrics}, epoch=epoch, step=None, run=run, cfg=cfg)

        if not math.isfinite(val_metrics['val/loss']):
            raise ValueError(f"validation loss {val_metrics['val/loss']} in epoch {epoch}")

        scheduler.step(val_metrics['val/loss'])

        if last_val_loss is None or val_metrics['val/loss'] < last_val_loss:
            last_val_loss = val_metrics['val/loss']
            early_stopping_cnt = cfg.trainer.early_stopping

            # Save weights and config of the best model
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_val.pt"))
            best_val_metrics = val_metrics
        else:
            early_stopping_cnt -= 1

        if resume_dir:
            # Write then rename, so a kill during the save leaves the previous state intact.
            torch.save({
                "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "early_stopping_cnt": early_stopping_cnt, "last_val_loss": last_val_loss,
                "best_val_metrics": best_val_metrics, "config": OmegaConf.to_yaml(cfg),
            }, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)

    # Save model with best validation
    state_dict = torch.load(os.path.join(checkpoint_dir, "best_val.pt"), weights_only=True)

    model.load_state_dict(state_dict)
    # best checkpoint on the train split in eval mode, like `val/*`.
    train_eval_metrics = validate(
        model, train_dataloader, loss_fn, accuracies, cfg, prefix="train_eval"
    )
    run.summary.update({**best_val_metrics, **train_eval_metrics})
    return model, last_epoch

if __name__ == "__main__":
    main()
