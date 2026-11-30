"""Encoders of the per-rank ECT and their self-supervised objectives.

Two tokenisers share one pre-norm transformer encoder:

- `slot`: the token of a direction is a linear embedding of its
  standardised curves plus a learned embedding of the direction index, as
  in `src.models.ect_vit.ECTViT`. Directions and thresholds are fixed.
- `operator`: the token is a quadrature sum over the samples of the
  curves plus an encoding of the direction vector, so any direction set
  and any threshold grid is a valid input.

`MaskedDirections` pretrains a slot encoder: it hides part of the
directions, optionally coarsens the visible curves along the thresholds,
and predicts every hidden curve at full resolution. `QueryReconstruction`
pretrains an operator encoder: a cross-attention decoder is asked for
the counts at (direction, threshold) pairs the encoder did not see.
`src.models.ect_transformer.EctTransformer` fine-tunes either encoder.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ect_counts import seeded_directions

# Width, layers and heads; `s` is the size of the benchmark's ECT-ViT.
SIZES = {"s": (128, 3, 4), "m": (256, 6, 8), "b": (512, 12, 8), "l": (1024, 24, 16)}


def fourier(x: torch.Tensor, n_freq: int) -> torch.Tensor:
    """Sines and cosines of `x` at `n_freq` octaves, flattened over the last axis."""
    angles = x.unsqueeze(-1) * (2.0 ** torch.arange(n_freq, device=x.device) * math.pi)
    return torch.cat([angles.sin(), angles.cos()], -1).flatten(-2)


def quadrature(thresholds: torch.Tensor) -> torch.Tensor:
    """Trapezoid weights of a sorted grid, summing to one."""
    gaps = thresholds.diff()
    weights = torch.zeros_like(thresholds)
    weights[:-1] += gaps / 2
    weights[1:] += gaps / 2
    return weights / weights.sum()


def _mlp(inputs: int, width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, outputs))


def _transformer(width: int, layers: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        width, heads, int(width * mlp_ratio), dropout, "gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class RunningStandardise(nn.Module):
    """Standardise every entry with statistics averaged over the training batches.

    The standard deviation is floored at one, like
    `src.utils.feature_stats`, so counts that hardly vary keep their
    scale. The average stops moving after `horizon` batches.
    """

    def __init__(self, shape: tuple[int, ...], horizon: int = 1000):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("square", torch.ones(shape))

    def forward(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        if self.training and update and self.batches < self.horizon:
            self.batches += 1
            with torch.no_grad():
                self.mean += (x.mean(0) - self.mean) / self.batches
                self.square += ((x * x).mean(0) - self.square) / self.batches
        std = (self.square - self.mean**2).clamp_min(0).sqrt().clamp_min(1.0)
        return (x - self.mean) / std


class SlotTokens(nn.Module):
    """One token per direction slot from counts `(batch, ranks, directions, thresholds)`."""

    def __init__(self, num_ranks: int, num_directions: int, resolution: int, width: int):
        super().__init__()
        self.standardise = RunningStandardise((num_ranks, num_directions, resolution))
        self.embedding = nn.Linear(num_ranks * resolution, width)
        self.pos_embedding = nn.Parameter(0.02 * torch.randn(1, num_directions, width))

    def curves(self, counts: torch.Tensor, update: bool = True) -> torch.Tensor:
        """Standardised curves `(batch, directions, ranks * thresholds)`."""
        return self.standardise(counts, update).movedim(1, 2).flatten(2)

    def forward(self, counts: torch.Tensor, update: bool = True) -> torch.Tensor:
        return self.embedding(self.curves(counts, update)) + self.pos_embedding


class CurveTokens(nn.Module):
    """One token per direction from counts sampled on any threshold grid.

    The counts enter as `log1p`. Every sample of a curve is embedded
    together with its threshold, the samples are summed with trapezoid
    weights, and an encoding of the direction vector is added.
    """

    def __init__(self, num_ranks: int, width: int, radius: float, dim: int, n_freq: int = 6):
        super().__init__()
        self.radius = radius
        self.n_freq = n_freq
        self.sample = _mlp(num_ranks + 1 + 2 * n_freq, width, width)
        self.project = nn.Linear(width, width)
        self.direction = _mlp(dim * (1 + 2 * n_freq), width, width)

    def forward(self, counts: torch.Tensor, directions: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
        values = counts.log1p().permute(0, 2, 3, 1)
        height = (thresholds / self.radius).unsqueeze(-1)
        height = torch.cat([height, fourier(height, self.n_freq)], -1)
        samples = self.sample(torch.cat([values, height.expand(*values.shape[:2], -1, -1)], -1))
        curve = (samples * quadrature(thresholds).unsqueeze(-1)).sum(2)
        return self.project(curve) + self.direction(torch.cat([directions, fourier(directions, self.n_freq)], -1))


class EctEncoder(nn.Module):
    """ECT tokens, a class token and a pre-norm transformer.

    Parameters
    ----------
    tokens : str
        `'slot'` or `'operator'`.
    size : str
        Key of `SIZES`.
    num_ranks : int
        Count channels, the top rank plus one.
    num_directions, resolution, radius, seed
        The fixed grid: the directions `EulerCharacteristicTransform`
        draws from `seed` and `resolution` thresholds in
        `[-radius, radius]`. Slot tokens are tied to it; operator tokens
        use it unless `embed` is given another one.
    dim : int
        Dimension of the coordinates.
    dropout : float
        Dropout inside the transformer.
    """

    def __init__(
        self,
        tokens: str,
        size: str,
        num_ranks: int = 5,
        num_directions: int = 64,
        resolution: int = 64,
        radius: float = 8.0,
        dim: int = 4,
        seed: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if tokens not in ("slot", "operator"):
            raise ValueError(f"tokens must be 'slot' or 'operator', got {tokens!r}")
        self.kind = tokens
        self.width, layers, heads = SIZES[size]
        self.register_buffer("directions", seeded_directions(num_directions, dim, seed))
        self.register_buffer("thresholds", torch.linspace(-radius, radius, resolution))
        if tokens == "slot":
            self.tokens = SlotTokens(num_ranks, num_directions, resolution, self.width)
        else:
            self.tokens = CurveTokens(num_ranks, self.width, radius, dim)
        self.cls_token = nn.Parameter(0.02 * torch.randn(1, 1, self.width))
        self.transformer = _transformer(self.width, layers, heads, dropout=dropout)
        self.norm = nn.LayerNorm(self.width)

    def embed(
        self, counts: torch.Tensor, directions: torch.Tensor | None = None, thresholds: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Direction tokens `(batch, directions, width)`; the grid arguments are for operator tokens."""
        if self.kind == "slot":
            return self.tokens(counts)
        return self.tokens(
            counts,
            self.directions if directions is None else directions,
            self.thresholds if thresholds is None else thresholds,
        )

    def forward(
        self, tokens: torch.Tensor, extra: torch.Tensor | None = None, extra_padding: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encoded sequence `(batch, 1 + tokens + extra, width)`, class token first."""
        parts = [self.cls_token.expand(len(tokens), -1, -1), tokens]
        padding = None
        if extra is not None:
            parts.append(extra)
            padding = torch.cat([extra_padding.new_zeros(len(tokens), tokens.shape[1] + 1), extra_padding], 1)
        return self.norm(self.transformer(torch.cat(parts, 1), src_key_padding_mask=padding))


class MaskedDirections(nn.Module):
    """Masked-direction autoencoder over slot tokens, with optional coarsened input.

    Parameters
    ----------
    encoder : EctEncoder
        A slot encoder.
    decoder_width, decoder_layers, decoder_heads
        Size of the decoder, which is dropped after pretraining.
    """

    def __init__(self, encoder: EctEncoder, decoder_width: int = 256, decoder_layers: int = 4, decoder_heads: int = 8):
        super().__init__()
        if encoder.kind != "slot":
            raise ValueError("MaskedDirections needs slot tokens")
        self.encoder = encoder
        num_directions = encoder.directions.shape[0]
        self.to_decoder = nn.Linear(encoder.width, decoder_width)
        self.mask_token = nn.Parameter(0.02 * torch.randn(1, 1, decoder_width))
        self.decoder_pos = nn.Parameter(0.02 * torch.randn(1, num_directions, decoder_width))
        self.decoder = _transformer(decoder_width, decoder_layers, decoder_heads)
        self.decoder_norm = nn.LayerNorm(decoder_width)
        self.predict = nn.Linear(decoder_width, encoder.tokens.embedding.in_features)

    def forward(
        self, counts: torch.Tensor, mask_ratio: float = 0.5, strides: tuple[int, ...] = (1,)
    ) -> dict[str, torch.Tensor]:
        """Errors on the standardised curves.

        `loss` is the error on the hidden directions (`hidden`) plus, when
        the input is coarsened, that on the visible ones (`visible`).
        `mean_visible` predicts every hidden curve as the mean of the
        sample's visible curves, the level all directions share.
        """
        slots = self.encoder.tokens
        target = slots.curves(counts)
        batch, num_directions, width = target.shape
        resolution = counts.shape[-1]
        stride = torch.tensor(strides, device=counts.device)[torch.randint(len(strides), (batch,), device=counts.device)]
        position = torch.arange(resolution, device=counts.device)
        held = (position // stride[:, None] * stride[:, None] + stride[:, None] - 1).clamp(max=resolution - 1)
        coarse = counts.gather(-1, held[:, None, None].expand_as(counts))

        order = torch.rand(batch, num_directions, device=counts.device).argsort(1)
        num_visible = round(num_directions * (1 - mask_ratio))
        visible, hidden = order[:, :num_visible], order[:, num_visible:]
        expand = lambda index, size: index.unsqueeze(-1).expand(-1, -1, size)

        tokens = slots(coarse, update=False)
        seen = tokens.gather(1, expand(visible, tokens.shape[-1]))
        encoded = self.to_decoder(self.encoder(seen))
        full = self.mask_token.expand(batch, num_directions, -1).clone().to(encoded.dtype)
        full.scatter_(1, expand(visible, full.shape[-1]), encoded[:, 1:])
        decoded = self.decoder(torch.cat([encoded[:, :1], full + self.decoder_pos], 1))
        prediction = self.predict(self.decoder_norm(decoded[:, 1:])).float()

        hidden_target = target.gather(1, expand(hidden, width))
        visible_target = target.gather(1, expand(visible, width))
        hidden_error = F.mse_loss(prediction.gather(1, expand(hidden, width)), hidden_target)
        visible_error = F.mse_loss(prediction.gather(1, expand(visible, width)), visible_target)
        return {
            "loss": hidden_error + (visible_error if len(strides) > 1 else 0.0),
            "hidden": hidden_error,
            "visible": visible_error,
            "mean_visible": F.mse_loss(visible_target.mean(1, keepdim=True).expand_as(hidden_target), hidden_target),
            "variance": hidden_target.var(),
        }


class CrossBlock(nn.Module):
    """Queries attend to the encoder tokens; they do not attend to each other."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = _mlp(width, 2 * width, width)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        queries = queries + self.attention(self.norm_attention(queries), memory, memory, need_weights=False)[0]
        return queries + self.mlp(self.norm_mlp(queries))


class QueryReconstruction(nn.Module):
    """Operator encoder with a decoder queried at (direction, threshold) pairs.

    Parameters
    ----------
    encoder : EctEncoder
        An operator encoder.
    decoder_width, decoder_layers, decoder_heads
        Size of the cross-attention decoder.
    """

    def __init__(self, encoder: EctEncoder, decoder_width: int = 256, decoder_layers: int = 4, decoder_heads: int = 8):
        super().__init__()
        if encoder.kind != "operator":
            raise ValueError("QueryReconstruction needs operator tokens")
        self.encoder = encoder
        tokens = encoder.tokens
        self.n_freq, self.radius = tokens.n_freq, tokens.radius
        dim = encoder.directions.shape[1]
        self.to_decoder = nn.Linear(encoder.width, decoder_width)
        self.query = _mlp(dim * (1 + 2 * self.n_freq) + 1 + 2 * self.n_freq, decoder_width, decoder_width)
        self.blocks = nn.ModuleList(CrossBlock(decoder_width, decoder_heads) for _ in range(decoder_layers))
        self.head = nn.Sequential(nn.LayerNorm(decoder_width), _mlp(decoder_width, decoder_width, tokens.sample[0].in_features - 1 - 2 * self.n_freq))

    def forward(
        self,
        counts: torch.Tensor,
        directions: torch.Tensor,
        thresholds: torch.Tensor,
        query_directions: torch.Tensor,
        query_thresholds: torch.Tensor,
    ) -> torch.Tensor:
        """Predicted `log1p` counts `(batch, ranks, query directions, query thresholds)`."""
        memory = self.to_decoder(self.encoder(self.encoder.embed(counts, directions, thresholds)))
        num_directions, num_thresholds = len(query_directions), len(query_thresholds)
        direction = torch.cat([query_directions, fourier(query_directions, self.n_freq)], -1)
        height = (query_thresholds / self.radius).unsqueeze(-1)
        height = torch.cat([height, fourier(height, self.n_freq)], -1)
        pairs = torch.cat(
            [direction[:, None].expand(-1, num_thresholds, -1), height[None].expand(num_directions, -1, -1)], -1
        )
        queries = self.query(pairs).flatten(0, 1).expand(len(memory), -1, -1).to(memory.dtype)
        for block in self.blocks:
            queries = block(queries, memory)
        out = self.head(queries).float()
        return out.view(len(memory), num_directions, num_thresholds, -1).permute(0, 3, 1, 2)
