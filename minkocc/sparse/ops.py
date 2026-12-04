"""Sparse convolutions built on :class:`SparseTensor`.

Kernel maps (which input voxel feeds which output voxel through which kernel
weight) are built here in plain PyTorch. The gather-GEMM-scatter that applies
them is delegated to the active backend (see :mod:`minkocc.sparse.backend`).

Conventions (matching MinkowskiEngine):

* Strided convolution: output coordinates are the input coordinates floored
  to multiples of ``stride * tensor_stride``; odd kernels are centred on the
  output coordinate, even kernels span offsets ``[-(k/2 - 1), k/2]``.
* Generative transposed convolution: every input voxel writes to all
  ``kernel_size**3`` output positions at the finer stride, creating new
  voxels. This is how the decoder grows geometry that LiDAR did not observe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .backend import get_backend
from .tensor import SparseTensor, batch_scatter_mean, decode_keys, encode_coords


def kernel_offsets(kernel_size: int, device=None) -> torch.Tensor:
    """(K, 3) integer offsets of a cubic kernel, in units of the input stride."""
    if kernel_size % 2 == 1:
        r = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, device=device)
    else:
        r = torch.arange(-(kernel_size // 2 - 1), kernel_size // 2 + 1, device=device)
    grid = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3)


@dataclass
class KernelMap:
    """Input/output row pairs grouped by kernel element."""

    in_idx: torch.Tensor  # (P,) rows of the input
    out_idx: torch.Tensor  # (P,) rows of the output
    counts: list[int]  # pairs per kernel element, in kernel order
    num_out: int


@dataclass
class _Downsampled:
    coords: torch.Tensor
    cache: dict


def _downsample_coords(x: SparseTensor, stride: int) -> _Downsampled:
    def build():
        s = x.stride * stride
        xyz = torch.div(x.coords[:, 1:], s, rounding_mode="floor") * s
        keys = encode_coords(torch.cat([x.coords[:, :1], xyz], dim=1))
        return _Downsampled(decode_keys(torch.unique(keys)), {})

    return x.cached(("downsample", stride), build)


def conv_kernel_map(
    x: SparseTensor, kernel_size: int, stride: int
) -> tuple[KernelMap, _Downsampled | None]:
    """Kernel map of a (possibly strided) convolution on ``x``."""

    def build():
        if stride == 1:
            out_coords, down = x.coords, None
        else:
            down = _downsample_coords(x, stride)
            out_coords = down.coords
        offsets = kernel_offsets(kernel_size, x.coords.device) * x.stride
        n_out = out_coords.shape[0]
        arange = torch.arange(n_out, device=x.coords.device)
        in_list, out_list, counts = [], [], []
        index = x.index
        query = out_coords.clone()
        for off in offsets:
            query[:, 1:] = out_coords[:, 1:] + off
            rows = index.lookup(query)
            hit = rows >= 0
            in_list.append(rows[hit])
            out_list.append(arange[hit])
            counts.append(int(hit.sum()))
        kmap = KernelMap(torch.cat(in_list), torch.cat(out_list), counts, n_out)
        return kmap, down

    return x.cached(("conv", kernel_size, stride), build)


def generative_transpose_map(x: SparseTensor, kernel_size: int, stride: int):
    """Kernel map and output coordinates of a generative transposed convolution."""

    def build():
        if x.stride % stride != 0:
            raise ValueError(f"cannot upsample tensor stride {x.stride} by {stride}")
        out_stride = x.stride // stride
        offsets = kernel_offsets(kernel_size, x.coords.device) * out_stride  # (K, 3)
        k = offsets.shape[0]
        n = x.coords.shape[0]
        cand = x.coords.unsqueeze(0).repeat(k, 1, 1)  # (K, N, 4)
        cand[:, :, 1:] += offsets[:, None, :]
        keys = encode_coords(cand.reshape(-1, 4))
        uniq, inverse = torch.unique(keys, return_inverse=True)
        in_idx = torch.arange(n, device=x.coords.device).repeat(k)
        kmap = KernelMap(in_idx, inverse, [n] * k, uniq.numel())
        return kmap, decode_keys(uniq), out_stride

    return x.cached(("gen_transpose", kernel_size, stride), build)


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------


class _SparseConvBase(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, bias: bool):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        volume = kernel_size**3
        self.weight = nn.Parameter(torch.empty(volume, in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        fan_in = self.weight.shape[0] * self.in_channels
        nn.init.normal_(self.weight, std=math.sqrt(2.0 / fan_in))

    def _run(self, x: SparseTensor, kmap: KernelMap) -> torch.Tensor:
        feats = x.feats if x.feats.dtype == torch.float64 else x.feats.float()
        out = get_backend().conv(feats, self.weight, kmap)
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}"


class SparseConv3d(_SparseConvBase):
    """Sparse 3D convolution (stride 1 keeps coordinates, stride > 1 downsamples)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, bias=False):
        super().__init__(in_channels, out_channels, kernel_size, bias)
        self.stride = stride

    def forward(self, x: SparseTensor) -> SparseTensor:
        kmap, down = conv_kernel_map(x, self.kernel_size, self.stride)
        feats = self._run(x, kmap)
        if self.stride == 1:
            return x.replace_feats(feats)
        return SparseTensor(down.coords, feats, x.stride * self.stride, x.batch_size, down.cache)

    def extra_repr(self) -> str:
        return super().extra_repr() + f", stride={self.stride}"


class SparseGenerativeConvTranspose3d(_SparseConvBase):
    """Upsampling convolution that creates every voxel its kernel touches."""

    def __init__(self, in_channels, out_channels, kernel_size=2, stride=2, bias=False):
        super().__init__(in_channels, out_channels, kernel_size, bias)
        self.stride = stride

    def forward(self, x: SparseTensor) -> SparseTensor:
        kmap, coords, out_stride = generative_transpose_map(x, self.kernel_size, self.stride)
        feats = self._run(x, kmap)
        return SparseTensor(coords, feats, out_stride, x.batch_size)

    def extra_repr(self) -> str:
        return super().extra_repr() + f", stride={self.stride}"


class SparseBatchNorm(nn.BatchNorm1d):
    def forward(self, x: SparseTensor) -> SparseTensor:  # type: ignore[override]
        if self.training and x.feats.shape[0] <= 1:
            # BatchNorm cannot estimate statistics from a single voxel.
            return x
        return x.replace_feats(super().forward(x.feats))


class SparseReLU(nn.Module):
    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace_feats(torch.relu(x.feats))


class SparseSoftplus(nn.Module):
    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace_feats(nn.functional.softplus(x.feats))


class SparseLinear(nn.Linear):
    def forward(self, x: SparseTensor) -> SparseTensor:  # type: ignore[override]
        return x.replace_feats(super().forward(x.feats))


class SparseSqueezeExcite(nn.Module):
    """Channel attention from per-sample global average pooling."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        gate = self.fc(batch_scatter_mean(x))  # (B, C)
        return x.replace_feats(x.feats * gate[x.batch_idx])


__all__ = [
    "KernelMap",
    "SparseBatchNorm",
    "SparseConv3d",
    "SparseGenerativeConvTranspose3d",
    "SparseLinear",
    "SparseReLU",
    "SparseSoftplus",
    "SparseSqueezeExcite",
    "conv_kernel_map",
    "generative_transpose_map",
    "kernel_offsets",
]
