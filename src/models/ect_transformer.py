"""Transformer over the per-rank ECT, computed in the model from points and faces.

The benchmark's `ECTViT` reads a cached transform. This model reads the
`dect` chain (coordinates in `x`, `faces_index_<rank>` of
`src.transforms.FaceIndex`) and computes the same counts per batch with
`src.models.ect_counts`, so no transform cache is built. Its encoder is
`src.models.ect_pretrain.EctEncoder` in one of three sizes and can start
from a checkpoint of `pretrain.py`. Graph level reads the class token; at
node, triangle and candidate level the lattice points join the sequence
as tokens of their coordinates, as in `ECTViT`.
"""

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

from src.models.ect_counts import ect_counts
from src.models.ect_pretrain import EctEncoder
from src.models.utils import head, target_rows


class EctTransformer(nn.Module):
    """ECT encoder with a readout per task level.

    Parameters
    ----------
    in_channels : int
        Dimension of the coordinates in `batch.x`.
    out_channels : int
        Prediction width; set from the task by `main.py`.
    tokens : str
        `'slot'` (linear embedding per direction slot) or `'operator'`
        (grid-free tokens).
    size : str
        `'s'`, `'m'`, `'b'` or `'l'`: 128, 256, 512 or 1024 wide with 3,
        6, 12 or 24 layers.
    num_directions, resolution, radius, seed
        Grid of the transform: the directions
        `EulerCharacteristicTransform` draws from `seed` and `resolution`
        thresholds in `[-radius, radius]`.
    max_rank : int
        Highest rank counted; the faces are read up to it.
    dropout : float
        Dropout inside the transformer.
    task_level : str
        `'graph'`, `'node'`, `'triangle'` or `'candidate'`.
    head_layers : int
        Hidden layers of the readout (`head`).
    pretrained : str or None
        Encoder checkpoint of `pretrain.py`.
    freeze : bool
        Keep the pretrained encoder fixed and train only what is new.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        tokens: str = "slot",
        size: str = "s",
        num_directions: int = 64,
        resolution: int = 64,
        radius: float = 8.0,
        seed: int = 0,
        max_rank: int = 4,
        dropout: float = 0.0,
        task_level: str = "graph",
        head_layers: int = 0,
        pretrained: str | None = None,
        freeze: bool = False,
    ):
        super().__init__()
        if task_level not in ("graph", "node", "triangle", "candidate"):
            raise ValueError(f"task_level must be 'graph', 'node', 'triangle' or 'candidate', got {task_level!r}")
        self.max_rank = max_rank
        self.task_level = task_level
        self.encoder = EctEncoder(
            tokens, size, max_rank + 1, num_directions, resolution, radius, in_channels, seed, dropout
        )
        if pretrained is not None:
            self.encoder.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=False)["encoder"])
            self.encoder.requires_grad_(not freeze)
        width = self.encoder.width
        if task_level != "graph":
            self.point_embedding = nn.Linear(in_channels, width)
            self.point_type = nn.Parameter(0.02 * torch.randn(1, 1, width))
        self.readout = head(width, out_channels, head_layers)

    def forward(self, batch) -> torch.Tensor:
        faces = [batch[f"faces_index_{rank}"] for rank in range(1, self.max_rank + 1)]
        counts = ect_counts(
            batch.x.float(), batch.batch, faces, batch.num_graphs, self.encoder.directions, self.encoder.thresholds
        )
        tokens = self.encoder.embed(counts)
        if self.task_level == "graph":
            return self.readout(self.encoder(tokens)[:, 0])
        points, present = to_dense_batch(batch.x.float(), batch.batch)
        h = self.encoder(tokens, self.point_embedding(points) + self.point_type, ~present)
        rows = h[:, tokens.shape[1] + 1 :][present]
        return self.readout(target_rows(rows, batch, self.task_level))
