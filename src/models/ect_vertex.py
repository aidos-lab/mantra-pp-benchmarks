"""Transformer with one token per vertex that holds the ECT without a grid.

A face enters the sublevel complex of a direction with its highest
vertex. Counting, for every vertex and direction, the faces of each rank
it is the highest vertex of (`src.models.ect_counts.attributed_faces`)
therefore stores the per-rank transform of the directions exactly, with
no thresholds: one token per vertex made of its coordinates and these
counts. The jumps of the Euler characteristic curves as tokens are due
to Blaser et al., "Encoding the Euler Characteristic Transform"
(arXiv:2606.10824), who give every direction its own sequence; here a
vertex carries all directions and the sequence is the vertices.

`MaskedVertexDirections` pretrains the encoder without labels: half of
the directions are hidden for a whole sample and every vertex predicts
its counts in them. A vertex's own visible directions do not fix those;
the positions of its neighbours do, so the task needs attention between
vertices.
"""

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

from src.models.ect_counts import attributed_faces, seeded_directions
from src.models.ect_pretrain import SIZES, _transformer
from src.models.utils import head, target_rows

FEATURES = ("attributed", "degree", "none")


class VertexEncoder(nn.Module):
    """Vertex tokens, a class token and a pre-norm transformer.

    Parameters
    ----------
    size : str
        Key of `src.models.ect_pretrain.SIZES`.
    dim : int
        Dimension of the coordinates.
    num_directions, seed
        The directions `EulerCharacteristicTransform` draws from `seed`.
    max_rank : int
        Highest rank of the faces read.
    features : str
        `'attributed'`: the counts described above. Controls that need no
        direction: `'degree'`, the number of faces of each rank that
        contain the vertex, and `'none'`, the coordinates alone.
    dropout : float
        Dropout inside the transformer.
    """

    def __init__(
        self,
        size: str,
        dim: int = 4,
        num_directions: int = 64,
        max_rank: int = 4,
        seed: int = 0,
        features: str = "attributed",
        dropout: float = 0.0,
    ):
        super().__init__()
        if features not in FEATURES:
            raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
        self.kind = features
        self.width, layers, heads = SIZES[size]
        self.register_buffer("directions", seeded_directions(num_directions, dim, seed))
        if features == "attributed":
            self.face_embedding = nn.Linear(num_directions * (max_rank + 1), self.width)
        elif features == "degree":
            self.face_embedding = nn.Linear(max_rank, self.width)
        self.point_embedding = nn.Linear(dim, self.width)
        self.point_type = nn.Parameter(0.02 * torch.randn(1, 1, self.width))
        self.cls_token = nn.Parameter(0.02 * torch.randn(1, 1, self.width))
        self.transformer = _transformer(self.width, layers, heads, dropout=dropout)
        self.norm = nn.LayerNorm(self.width)

    def features(self, x: torch.Tensor, faces: list[torch.Tensor]) -> torch.Tensor | None:
        """Per-vertex face features as `log1p` counts; None for `'none'`."""
        if self.kind == "none":
            return None
        if self.kind == "degree":
            degree = torch.stack([index.flatten().bincount(minlength=len(x)) for index in faces], 1)
            return degree.float().log1p()
        # Half precision would move the highest vertex of a face.
        with torch.autocast(x.device.type, enabled=False):
            return attributed_faces(x.float(), faces, self.directions).log1p()

    def forward(
        self, x: torch.Tensor, batch_index: torch.Tensor, num_graphs: int, features: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoded sequence `(num_graphs, 1 + max vertices, width)`, class token first, and the mask of real vertices."""
        points, present = to_dense_batch(x, batch_index, batch_size=num_graphs)
        tokens = self.point_embedding(points) + self.point_type
        if features is not None:
            tokens = tokens + self.face_embedding(to_dense_batch(features.flatten(1), batch_index, batch_size=num_graphs)[0])
        h = torch.cat([self.cls_token.expand(num_graphs, -1, -1), tokens], 1)
        padding = torch.cat([present.new_zeros(num_graphs, 1), ~present], 1)
        return self.norm(self.transformer(h, src_key_padding_mask=padding)), present


class EctVertexTransformer(nn.Module):
    """`VertexEncoder` with a readout per task level; reads the `dect` chain.

    Parameters
    ----------
    in_channels : int
        Dimension of the coordinates in `batch.x`.
    out_channels : int
        Prediction width; set from the task by `main.py`.
    size, num_directions, seed, max_rank, features, dropout
        As in `VertexEncoder`.
    task_level : str
        `'graph'` reads the class token; `'node'`, `'triangle'` and
        `'candidate'` read the vertex tokens through `target_rows`.
    head_layers : int
        Hidden layers of the readout (`head`).
    pretrained : str or None
        Encoder checkpoint of `pretrain.py` with `objective=vertex`.
    freeze : bool
        Keep the pretrained encoder fixed.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        size: str = "s",
        num_directions: int = 64,
        seed: int = 0,
        max_rank: int = 4,
        features: str = "attributed",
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
        self.encoder = VertexEncoder(size, in_channels, num_directions, max_rank, seed, features, dropout)
        if pretrained is not None:
            self.encoder.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=False)["encoder"])
            self.encoder.requires_grad_(not freeze)
        self.readout = head(self.encoder.width, out_channels, head_layers)

    def forward(self, batch) -> torch.Tensor:
        x = batch.x.float()
        faces = [batch[f"faces_index_{rank}"] for rank in range(1, self.max_rank + 1)]
        h, present = self.encoder(x, batch.batch, batch.num_graphs, self.encoder.features(x, faces))
        if self.task_level == "graph":
            return self.readout(h[:, 0])
        return self.readout(target_rows(h[:, 1:][present], batch, self.task_level))


class MaskedVertexDirections(nn.Module):
    """Predicts every vertex's attributed faces in hidden directions from the visible ones.

    Parameters
    ----------
    encoder : VertexEncoder
        An encoder with `'attributed'` features.
    """

    def __init__(self, encoder: VertexEncoder):
        super().__init__()
        if encoder.kind != "attributed":
            raise ValueError("MaskedVertexDirections needs the attributed-face features")
        self.encoder = encoder
        self.head = nn.Linear(encoder.width, encoder.face_embedding.in_features - len(encoder.directions))

    def forward(
        self,
        x: torch.Tensor,
        batch_index: torch.Tensor,
        faces: list[torch.Tensor],
        num_graphs: int,
        mask_ratio: float = 0.5,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Errors on the `log1p` counts of the ranks above 0 in the hidden directions.

        `hidden` is the mask `(num_graphs, num_directions)`, drawn at
        random when None. `mean_visible` predicts a vertex's hidden counts
        as the mean of its visible ones.
        """
        attributed = self.encoder.features(x, faces)
        num_directions = attributed.shape[1]
        num_hidden = int(mask_ratio * num_directions)
        if hidden is None:
            hidden = torch.rand(num_graphs, num_directions, device=x.device).argsort(1) < num_hidden
        hidden = hidden[batch_index]
        # Rescaled as in dropout, so the embedding sees the same magnitude with every direction visible.
        seen = attributed.masked_fill(hidden.unsqueeze(-1), 0) * (num_directions / (num_directions - num_hidden))
        h, present = self.encoder(x, batch_index, num_graphs, seen)
        target = attributed[..., 1:]
        prediction = self.head(h[:, 1:][present]).float().view_as(target)
        visible_mean = (target * ~hidden.unsqueeze(-1)).sum(1, keepdim=True) / (num_directions - num_hidden)
        return {
            "loss": (prediction - target).pow(2)[hidden].mean(),
            "mean_visible": (visible_mean - target).pow(2)[hidden].mean(),
            "variance": target[hidden].var(0).mean(),
        }
