"""Attention among voxels: a dense transformer bottleneck and windowed blocks.

Sparse convolutions only mix a voxel with its 3 x 3 x 3 neighbours, and the
generative decoder can only grow voxels next to ones it already has. Both
limit completion: the hidden side of a car is decided from a few neighbours,
and a region the LiDAR never reached cannot be proposed at all.

* :class:`DenseBottleneck` turns one coarse decoder level into a *dense* set
  of tokens: every cell of the grid at that stride, not only the cells a voxel
  reached (25 x 25 x 2 = 1250 cells at stride 8 on the Occ3D grid). Cells no
  voxel reached start from a learned mask token. The tokens then go through
  transformer layers with global self-attention and, with cameras, the
  deformable cross-attention of :mod:`minkocc.models.fusion`. The level's
  occupancy classifier then scores *every* cell, so occupancy is proposed for
  the whole scene with scene-wide context, before anything is pruned.
* :class:`WindowAttention` adds self-attention among the voxels of each
  window of a sparse level (Swin-style, alternately shifted), for levels with
  too many voxels for global attention.

Every residual branch starts at zero and empty cells start with a negative
occupancy offset, so an untrained model behaves exactly like the sparse
convolutional network and the attention is learned on top of it.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..config import BottleneckConfig, FusionConfig, WindowAttentionConfig
from ..geometry import GridSpec
from ..sparse import SparseTensor, encode_coords
from .fusion import CameraFusionLayer


def _zero_init_attention(attn: nn.MultiheadAttention) -> None:
    nn.init.zeros_(attn.out_proj.weight)
    nn.init.zeros_(attn.out_proj.bias)


def _position_mlp(channels: int) -> nn.Sequential:
    """Normalised cell centre (3,) -> (channels,), zero at initialisation."""
    mlp = nn.Sequential(nn.Linear(3, channels), nn.GELU(), nn.Linear(channels, channels))
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    return mlp


def _ffn(channels: int, ratio: int) -> nn.Sequential:
    ffn = nn.Sequential(
        nn.Linear(channels, channels * ratio), nn.GELU(), nn.Linear(channels * ratio, channels)
    )
    nn.init.zeros_(ffn[-1].weight)
    nn.init.zeros_(ffn[-1].bias)
    return ffn


def _normalised_centres(coords: torch.Tensor, stride: int, grid: GridSpec) -> torch.Tensor:
    """Cell centres of (N, 4) coordinates, in [-1, 1] over the grid."""
    size = torch.tensor(grid.shape, dtype=torch.float32, device=coords.device)
    return (coords[:, 1:].float() + stride / 2.0) / size * 2.0 - 1.0


class BottleneckLayer(nn.Module):
    """Global self-attention over the tokens, then camera cross-attention + FFN."""

    def __init__(self, channels: int, cfg: BottleneckConfig, camera: CameraFusionLayer | None):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, cfg.heads, batch_first=True)
        _zero_init_attention(self.attn)
        self.camera = camera  # cross-attention to the cameras and its own FFN
        if camera is None:
            self.norm2 = nn.LayerNorm(channels)
            self.ffn = _ffn(channels, cfg.ffn_ratio)

    def forward(self, tokens: torch.Tensor, coords: torch.Tensor, stride: int, context):
        b, n, c = tokens.shape
        h = self.norm(tokens.float())
        tokens = tokens + self.attn(h, h, h, need_weights=False)[0].to(tokens.dtype)
        if self.camera is not None and context is not None:
            x = SparseTensor(coords, tokens.reshape(b * n, c), stride, b)
            return self.camera(x, context).feats.view(b, n, c)
        if self.camera is None:
            tokens = tokens + self.ffn(self.norm2(tokens.float())).to(tokens.dtype)
        return tokens


class DenseBottleneck(nn.Module):
    """Every cell of one decoder level as a token (see the module docstring).

    ``forward`` returns the level as a sparse tensor holding *all* in-grid
    cells, and a mask of the cells that no voxel had reached. ``empty_logit``
    is added to the occupancy logit of those cells: it starts negative, so
    proposals have to be learned and an untrained model stays sparse.
    """

    def __init__(
        self,
        channels: int,
        img_dim: int,
        grid: GridSpec,
        cfg: BottleneckConfig,
        fusion: FusionConfig | None,
        depth_aware: bool,
    ):
        super().__init__()
        self.grid = grid
        self.stride = cfg.stride
        self.shape = tuple(math.ceil(n / cfg.stride) for n in grid.shape)
        self.mask_token = nn.Parameter(torch.zeros(channels))
        self.empty_logit = nn.Parameter(torch.tensor(float(cfg.empty_logit)))
        self.pos = _position_mlp(channels)
        self.layers = nn.ModuleList(
            BottleneckLayer(
                channels,
                cfg,
                CameraFusionLayer(channels, img_dim, grid, fusion, depth_aware)
                if fusion is not None
                else None,
            )
            for _ in range(cfg.layers)
        )

    @property
    def num_cells(self) -> int:
        return self.shape[0] * self.shape[1] * self.shape[2]

    def cell_coords(self, batch_size: int, device) -> torch.Tensor:
        """(B * cells, 4) coordinates of every cell, sample by sample."""
        axes = [torch.arange(n, device=device) * self.stride for n in self.shape]
        cells = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        batch = torch.arange(batch_size, device=device).repeat_interleave(len(cells))
        return torch.cat([batch[:, None], cells.repeat(batch_size, 1)], dim=1)

    def forward(self, x: SparseTensor, context=None) -> tuple[SparseTensor, torch.Tensor]:
        if x.stride != self.stride:
            raise ValueError(f"bottleneck built for stride {self.stride}, got {x.stride}")
        b = x.batch_size
        coords = self.cell_coords(b, x.device)
        row = x.index.lookup(coords)
        empty = row < 0
        feats = x.feats[row.clamp(min=0)]
        feats = torch.where(empty[:, None], self.mask_token.to(feats.dtype), feats)
        pos = self.pos(_normalised_centres(coords, self.stride, self.grid))
        tokens = (feats + pos.to(feats.dtype)).view(b, self.num_cells, -1)
        for layer in self.layers:
            tokens = layer(tokens, coords, self.stride, context)
        return SparseTensor(coords, tokens.reshape(b * self.num_cells, -1), self.stride, b), empty


class WindowAttentionBlock(nn.Module):
    """Pre-norm self-attention among the voxels of each window, then an FFN."""

    def __init__(self, channels: int, grid: GridSpec, cfg: WindowAttentionConfig, shifted: bool):
        super().__init__()
        self.grid = grid
        self.window = tuple(cfg.window)
        self.shift = tuple(w // 2 if shifted else 0 for w in cfg.window)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, cfg.heads, batch_first=True)
        _zero_init_attention(self.attn)
        self.pos = _position_mlp(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = _ffn(channels, cfg.ffn_ratio)

    def forward(self, x: SparseTensor) -> SparseTensor:
        n = len(x)
        if n == 0:
            return x
        c = x.coords
        device = c.device
        cell = torch.div(c[:, 1:], x.stride, rounding_mode="floor")
        window = torch.tensor(self.window, device=device)
        win = torch.div(
            cell + torch.tensor(self.shift, device=device), window, rounding_mode="floor"
        )
        key = encode_coords(torch.cat([c[:, :1], win], dim=1))
        _, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
        order = torch.argsort(inverse, stable=True)
        group = inverse[order]
        rank = torch.arange(n, device=device) - (counts.cumsum(0) - counts)[group]

        feats = x.feats
        h = self.norm1(feats.float()) + self.pos(_normalised_centres(c, x.stride, self.grid))
        h = h.float()  # the position branch runs in half precision under autocast
        tokens = h.new_zeros(len(counts), int(counts.max()), h.shape[1])
        padding = torch.ones(tokens.shape[:2], dtype=torch.bool, device=device)
        tokens[group, rank] = h[order]
        padding[group, rank] = False
        mixed = self.attn(tokens, tokens, tokens, key_padding_mask=padding, need_weights=False)[0]
        update = mixed.new_empty(h.shape)  # mixed's dtype: half precision under autocast
        update[order] = mixed[group, rank]
        feats = feats + update.to(feats.dtype)
        feats = feats + self.ffn(self.norm2(feats.float())).to(feats.dtype)
        return x.replace_feats(feats)


class WindowAttention(nn.Module):
    """``cfg.blocks`` window-attention blocks, every second one shifted by half a window."""

    def __init__(self, channels: int, grid: GridSpec, cfg: WindowAttentionConfig):
        super().__init__()
        self.blocks = nn.ModuleList(
            WindowAttentionBlock(channels, grid, cfg, shifted=bool(i % 2))
            for i in range(cfg.blocks)
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        for block in self.blocks:
            x = block(x)
        return x
