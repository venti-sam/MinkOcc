"""A minimal sparse voxel tensor: integer coordinates plus per-voxel features."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

# Coordinates are hashed into one int64 key: 15 bits of batch index and
# 16 bits per spatial axis (shifted so that negative coordinates fit).
_SHIFT = 1 << 15
_MASK16 = (1 << 16) - 1


def encode_coords(coords: torch.Tensor) -> torch.Tensor:
    """Hash (N, 4) [batch, x, y, z] integer coordinates to unique int64 keys."""
    c = coords.long()
    return (
        (c[:, 0] << 48)
        | ((c[:, 1] + _SHIFT) << 32)
        | ((c[:, 2] + _SHIFT) << 16)
        | (c[:, 3] + _SHIFT)
    )


def decode_keys(keys: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`encode_coords`."""
    b = keys >> 48
    x = ((keys >> 32) & _MASK16) - _SHIFT
    y = ((keys >> 16) & _MASK16) - _SHIFT
    z = (keys & _MASK16) - _SHIFT
    return torch.stack([b, x, y, z], dim=1)


class CoordinateIndex:
    """Sorted-key lookup table from coordinates to row indices."""

    def __init__(self, coords: torch.Tensor):
        keys = encode_coords(coords)
        self.sorted_keys, self.order = torch.sort(keys)

    def lookup_keys(self, keys: torch.Tensor) -> torch.Tensor:
        """Row index of each key, or -1 where absent."""
        if self.sorted_keys.numel() == 0:
            return torch.full_like(keys, -1)
        pos = torch.searchsorted(self.sorted_keys, keys).clamp(max=self.sorted_keys.numel() - 1)
        found = self.sorted_keys[pos] == keys
        return torch.where(found, self.order[pos], torch.full_like(pos, -1))

    def lookup(self, coords: torch.Tensor) -> torch.Tensor:
        return self.lookup_keys(encode_coords(coords))


class SparseTensor:
    """Sparse voxel features.

    Attributes:
        coords: (N, 4) int64 ``[batch, x, y, z]``. Spatial coordinates are in
            units of the finest voxel and are multiples of ``stride``.
        feats: (N, C) features.
        stride: tensor stride (1 = full resolution).
        batch_size: number of samples in the batch.

    Coordinate bookkeeping (lookup tables, kernel maps) is cached in a dict
    that is shared by all tensors with the same coordinates, e.g. the outputs
    of successive stride-1 convolutions.
    """

    def __init__(
        self,
        coords: torch.Tensor,
        feats: torch.Tensor,
        stride: int = 1,
        batch_size: int | None = None,
        cache: dict | None = None,
    ):
        if coords.shape[0] != feats.shape[0]:
            raise ValueError(
                f"coords {tuple(coords.shape)} and feats {tuple(feats.shape)} disagree"
            )
        self.coords = coords.long()
        self.feats = feats
        self.stride = int(stride)
        if batch_size is None:
            batch_size = int(coords[:, 0].max().item()) + 1 if coords.numel() else 0
        self.batch_size = batch_size
        self._cache = cache if cache is not None else {}

    # -- construction helpers -------------------------------------------------
    def replace_feats(self, feats: torch.Tensor) -> SparseTensor:
        """Same coordinates (and cache), new features."""
        return SparseTensor(self.coords, feats, self.stride, self.batch_size, self._cache)

    def prune(self, keep: torch.Tensor) -> SparseTensor:
        """Keep the rows where ``keep`` is True."""
        return SparseTensor(self.coords[keep], self.feats[keep], self.stride, self.batch_size)

    def cached(self, key: Any, build: Callable[[], Any]):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    # -- queries --------------------------------------------------------------
    @property
    def index(self) -> CoordinateIndex:
        return self.cached("index", lambda: CoordinateIndex(self.coords))

    @property
    def device(self) -> torch.device:
        return self.feats.device

    @property
    def batch_idx(self) -> torch.Tensor:
        return self.coords[:, 0]

    def __len__(self) -> int:
        return self.coords.shape[0]

    def same_coords(self, other: SparseTensor) -> bool:
        return self.coords is other.coords or (
            self.coords.shape == other.coords.shape and torch.equal(self.coords, other.coords)
        )

    def __add__(self, other: SparseTensor) -> SparseTensor:
        if self.same_coords(other):
            return self.replace_feats(self.feats + other.feats)
        return union_add(self, other)

    def __repr__(self) -> str:
        return (
            f"SparseTensor(n={len(self)}, channels={self.feats.shape[1]}, "
            f"stride={self.stride}, batch_size={self.batch_size})"
        )


def union_add(a: SparseTensor, b: SparseTensor) -> SparseTensor:
    """Sum of two sparse tensors over the union of their coordinates."""
    if a.stride != b.stride:
        raise ValueError(f"stride mismatch: {a.stride} vs {b.stride}")
    coords = torch.cat([a.coords, b.coords], dim=0)
    keys = encode_coords(coords)
    uniq, inverse = torch.unique(keys, return_inverse=True)
    out_coords = decode_keys(uniq)
    feats = torch.cat([a.feats, b.feats.to(a.feats.dtype)], dim=0)
    out = feats.new_zeros(uniq.numel(), feats.shape[1])
    out.index_add_(0, inverse, feats)
    return SparseTensor(out_coords, out, a.stride, max(a.batch_size, b.batch_size))


def batch_scatter_mean(x: SparseTensor) -> torch.Tensor:
    """Per-sample mean of features: (batch_size, C)."""
    b = x.batch_idx
    out = x.feats.new_zeros(x.batch_size, x.feats.shape[1])
    out.index_add_(0, b, x.feats)
    count = torch.bincount(b, minlength=x.batch_size).clamp(min=1).to(out.dtype)
    return out / count[:, None]
