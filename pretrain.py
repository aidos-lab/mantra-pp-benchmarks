"""Self-supervised pretraining of an ECT encoder on unlabelled polytopes.

    python pretrain.py objective=multires size=b data.sources=[/path/to/geometry_dir]

Reads geometry folders (per source `points.npy`, `counts.npy` and either
`faces_<rank>.npy` or `simplices.npy`, padded per source), keeps them on
the device, in host memory or, with `data.mmap`, on disk, and computes the
exact per-rank ECT of every batch on the device, so no transform is
cached. Objectives (`src.models.ect_pretrain`):

- `masked`: hide half of the direction slots, predict their curves.
- `multires`: the same with the visible curves coarsened along the
  thresholds by a factor drawn per sample.
- `operator`: fresh random directions and threshold grids per step; a
  query decoder predicts the counts of unseen directions on another grid.
- `vertex`: per-vertex tokens (`src.models.ect_vertex`); half of the
  directions are hidden and every vertex predicts the faces attributed
  to it in them.

The run is step-based, checkpoints to `out` and resumes from there, and
stops cleanly after `max_hours` or on SIGTERM (a preempted or cancelled
SLURM job), so a job can be resubmitted or requeued until `max_steps` is
reached. `<out>/encoder.pt` is what
`src.models.ect_transformer.EctTransformer` loads, or
`src.models.ect_vertex.EctVertexTransformer` for `vertex`;
`<out>/encoder_best.pt` is the encoder at the lowest held-out loss, averaged
over the sources.
"""

import math
import os
import shutil
import signal
import threading
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf

from src.models.ect_counts import ect_counts_padded, faces_of_simplices, flatten_padded
from src.models.ect_pretrain import EctEncoder, MaskedDirections, QueryReconstruction
from src.models.ect_vertex import MaskedVertexDirections, VertexEncoder

NUM_FACE_RANKS = 4


class Source:
    """One geometry folder; `num_val` polytopes, drawn with a fixed seed, are held out.

    The files are not shuffled (the h12 < 10 file starts with its
    smallest polytopes), so the first rows would not be a fair sample. A
    folder with `simplices.npy` instead of the faces is read by the vertex
    objective only; the lower faces are derived per batch on the device.

    Parameters
    ----------
    path : str
        Geometry folder of `cluster/make_pretrain_geometry.py`.
    num_val : int
        Held-out polytopes, at most a tenth of the folder.
    device : torch.device
        Where the batches go.
    on_device : bool
        Keep the arrays on `device`; otherwise in host memory.
    mmap : bool
        Read the rows of each batch from disk instead (a corpus larger
        than the host memory); overrides `on_device`.
    stage : str or None
        Copy the folder here first, e.g. a node-local disk.
    """

    def __init__(
        self, path: str, num_val: int, device: torch.device, on_device: bool, mmap: bool = False, stage: str | None = None
    ):
        folder = Path(path)
        if stage:
            folder = staged(folder, Path(stage))
        self.name = folder.name
        self.device = device
        self.simplices = (folder / "simplices.npy").exists()
        store = device if on_device else torch.device("cpu")
        if mmap:
            load = lambda name: np.load(folder / f"{name}.npy", mmap_mode="r")
        else:
            load = lambda name: torch.from_numpy(np.load(folder / f"{name}.npy")).to(store)
        self.mmap = mmap
        self.points = load("points")
        self.counts = torch.from_numpy(np.load(folder / "counts.npy"))
        self.faces = [load("simplices")] if self.simplices else [load(f"faces_{rank}") for rank in range(1, NUM_FACE_RANKS + 1)]
        order = torch.randperm(len(self.points), generator=torch.Generator().manual_seed(0))
        num_val = min(num_val, len(order) // 10)
        self.val_index, self.train_index = order[:num_val], order[num_val:]
        self.width = self.points.shape[1]
        self.batch_size = self.eval_batch_size = None

    def __len__(self) -> int:
        return len(self.points)

    def batch(self, index: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Padded points, faces (or simplices) and counts of the rows `index`."""
        if self.mmap:
            # Sorted rows read the memory map in file order.
            index = index.sort().values
            rows = index.numpy()
            move = lambda array: torch.from_numpy(np.ascontiguousarray(array[rows])).to(self.device, non_blocking=True)
        else:
            stored = index.to(self.points.device)
            move = lambda tensor: tensor[stored].to(self.device, non_blocking=True)
        counts = self.counts[index].to(self.device)
        return move(self.points).float(), [move(f).long() for f in self.faces], counts.long()

    def flat(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], int]:
        """Coordinates, sample index and faces of every rank of the rows `index`, as `ect_counts` reads them."""
        x, batch_index, faces = flatten_padded(*self.batch(index))
        if self.simplices:
            faces = faces_of_simplices(faces[0])
        return x, batch_index, faces, len(index)


def staged(folder: Path, stage: Path) -> Path:
    """`folder` copied into `stage` unless a complete copy is there (a requeued job may land on another node)."""
    target = stage / folder.name
    if not target.exists():
        partial = stage / f"{folder.name}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(folder, partial)
        partial.rename(target)
    return target


def build_model(cfg) -> torch.nn.Module:
    if cfg.objective == "vertex":
        return MaskedVertexDirections(
            VertexEncoder(cfg.size, cfg.dim, cfg.num_directions, NUM_FACE_RANKS, cfg.direction_seed)
        )
    tokens = "operator" if cfg.objective == "operator" else "slot"
    encoder = EctEncoder(
        tokens, cfg.size, NUM_FACE_RANKS + 1, cfg.num_directions, cfg.resolution, cfg.radius, cfg.dim, cfg.direction_seed
    )
    decoder = (cfg.decoder.width, cfg.decoder.layers, cfg.decoder.heads)
    return (QueryReconstruction if tokens == "operator" else MaskedDirections)(encoder, *decoder)


def grid(num: int, radius: float, device: torch.device) -> torch.Tensor:
    """`num` sorted thresholds in `[-radius, radius]`, uniform or random with equal odds."""
    if torch.rand(()).item() < 0.5:
        return torch.linspace(-radius, radius, num, device=device)
    return (torch.rand(num, device=device) * 2 * radius - radius).sort().values


def losses(
    model: torch.nn.Module, source: Source, index: torch.Tensor, cfg, autocast, setting: tuple | None = None
) -> dict[str, torch.Tensor]:
    """Loss of the rows `index` of `source` and its reference values.

    `setting` fixes the operator's (visible directions, input thresholds,
    query thresholds); training draws it from `cfg.operator`.
    """
    if cfg.objective == "vertex":
        x, batch_index, faces, num_graphs = source.flat(index)
        with autocast():
            return model(x, batch_index, faces, num_graphs, cfg.mask_ratio)
    if source.simplices:
        raise ValueError(f"{source.name} stores simplices only, which objective {cfg.objective} cannot read")
    points, faces, counts = source.batch(index)
    encoder = model.encoder
    if cfg.objective != "operator":
        image = ect_counts_padded(points, faces, counts, encoder.directions, encoder.thresholds)
        strides = tuple(cfg.strides) if cfg.objective == "multires" else (1,)
        with autocast():
            return model(image, cfg.mask_ratio, strides)

    pick = lambda choices: choices[torch.randint(len(choices), ()).item()]
    op = cfg.operator
    num_visible, num_in, num_out = setting or (pick(op.visible), pick(op.input_thresholds), pick(op.query_thresholds))
    directions = F.normalize(torch.randn(num_visible + op.query_directions, cfg.dim, device=points.device), dim=1)
    visible, hidden = directions[:num_visible], directions[num_visible:]
    t_in, t_out = grid(num_in, cfg.radius, points.device), grid(num_out, cfg.radius, points.device)
    target = ect_counts_padded(points, faces, counts, hidden, t_out).log1p()
    with autocast():
        prediction = model(ect_counts_padded(points, faces, counts, visible, t_in), visible, t_in, hidden, t_out)
    out = {"loss": F.mse_loss(prediction, target), "variance": target.var()}
    if setting is not None:
        reference = ect_counts_padded(points, faces, counts, visible, t_out).log1p().mean(2, keepdim=True)
        out["mean_visible"] = F.mse_loss(reference.expand_as(target), target)
    return out


@torch.no_grad()
def evaluate(model: torch.nn.Module, sources: list[Source], cfg, autocast) -> dict[str, float]:
    """Held-out errors per source; for the operator also at unseen direction counts and resolutions."""
    model.eval()
    state = torch.random.get_rng_state()
    torch.manual_seed(1)
    settings = {"": None}
    if cfg.objective == "operator":
        settings = {f"/{name}": tuple(setting) for name, setting in cfg.operator.tests.items()}
    scores: dict[str, float] = {}
    for source in filter(lambda s: len(s.val_index), sources):
        for suffix, setting in settings.items():
            parts = [
                losses(model, source, index, cfg, autocast, setting)
                for index in source.val_index.split(source.eval_batch_size)
            ]
            for key in parts[0]:
                scores[f"val/{source.name}{suffix}/{key}"] = float(np.mean([p[key].item() for p in parts]))
    torch.random.set_rng_state(state)
    model.train()
    return scores


def save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@hydra.main(version_base=None, config_path="config", config_name="pretrain")
def main(cfg) -> None:
    OmegaConf.resolve(cfg)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg.amp) and cuda)

    # A folder without points.npy stands for its subfolders, e.g. the size buckets of a corpus.
    paths = [
        folder
        for path in map(Path, cfg.data.sources)
        for folder in ([path] if (path / "points.npy").exists() else sorted(p for p in path.iterdir() if p.is_dir()))
    ]
    sources = [Source(str(path), cfg.data.num_val, device, cfg.data.on_device, cfg.data.mmap, cfg.data.stage) for path in paths]
    tokens = cfg.data.tokens_per_batch
    for source in sources:
        per_batch = tokens // source.width if tokens else cfg.batch_size
        source.batch_size = max(1, min(cfg.batch_size, per_batch))
        source.eval_batch_size = max(1, min(cfg.eval_batch_size, per_batch))
    weights = cfg.data.weights or [len(s.train_index) for s in sources]
    if len(weights) != len(sources):
        raise ValueError(f"data.weights has {len(weights)} entries for {len(sources)} sources")
    weights = torch.tensor(list(weights), dtype=torch.float)
    print({s.name: (len(s), s.batch_size) for s in sources}, flush=True)

    model = build_model(cfg).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95), weight_decay=cfg.weight_decay
    )

    def learning_rate(step: int) -> float:
        if step < cfg.warmup_steps:
            return cfg.learning_rate * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
        return cfg.learning_rate * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    step, run_id, hours_before, best = 0, None, 0.0, math.inf
    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        step, run_id, hours_before = state["step"], state["run_id"], state["hours"]
        best = state.get("best", math.inf)
        print(f"resumed at step {step}", flush=True)
    trained = torch.compile(model) if cfg.compile else model

    run = wandb.init(
        entity=cfg.logger.entity,
        project=cfg.logger.project,
        name=cfg.name,
        id=run_id,
        resume="allow",
        config=OmegaConf.to_container(cfg),
    )
    run.summary["parameters"] = sum(p.numel() for p in model.encoder.parameters())

    def checkpoint() -> None:
        hours = hours_before + (time.time() - start) / 3600
        save(out / "last.pt", {"model": model.state_dict(), "optimiser": optimiser.state_dict(), "step": step, "run_id": run.id, "hours": hours, "best": best})
        save(out / "encoder.pt", {"encoder": model.encoder.state_dict(), "config": OmegaConf.to_container(cfg), "step": step})

    terminated = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: terminated.set())
    start = last_checkpoint = last_log = time.time()
    samples_since_log = 0
    model.train()
    while step < cfg.max_steps:
        source = sources[torch.multinomial(weights, 1).item()]
        index = source.train_index[torch.randint(len(source.train_index), (source.batch_size,))]
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step)
        loss = losses(trained, source, index, cfg, autocast)["loss"]
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimiser.step()
        step += 1
        samples_since_log += len(index)

        if step % cfg.log_every == 0:
            row = {
                "train/loss": loss.item(),
                "train/lr": learning_rate(step),
                "train/samples_per_s": samples_since_log / (time.time() - last_log),
                "train/hours": hours_before + (time.time() - start) / 3600,
            }
            if cuda:
                row["train/gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
            last_log, samples_since_log = time.time(), 0
            if step % cfg.eval_every == 0:
                scores = evaluate(model, sources, cfg, autocast)
                row |= scores
                held_out = [value for key, value in scores.items() if key.endswith("/loss")]
                if held_out and np.mean(held_out) < best:
                    best = float(np.mean(held_out))
                    save(out / "encoder_best.pt", {"encoder": model.encoder.state_dict(), "config": OmegaConf.to_container(cfg), "step": step, "val_loss": best})
            run.log(row, step=step)
            print(f"step {step}  " + "  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
            if not math.isfinite(row["train/loss"]):
                raise RuntimeError(f"loss is not finite at step {step}")
        if time.time() - last_checkpoint > 60 * cfg.checkpoint_minutes:
            checkpoint()
            last_checkpoint = time.time()
        if terminated.is_set() or time.time() - start > 3600 * cfg.max_hours:
            reason = "SIGTERM" if terminated.is_set() else "time budget reached"
            print(f"{reason} at step {step}; resubmit to continue", flush=True)
            break
    checkpoint()
    run.finish()


if __name__ == "__main__":
    main()
