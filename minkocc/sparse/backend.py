"""Pluggable compute backends for sparse convolution.

A backend implements one operation::

    conv(feats (N_in, C_in) float32, weight (K, C_in, C_out), kmap: KernelMap)
        -> (kmap.num_out, C_out)

i.e. ``out[o] = sum over pairs (i, o, k) of feats[i] @ weight[k]``. Kernel
maps are always built by :mod:`minkocc.sparse.ops`, so a faster backend
(spconv's ``indice_conv``, a fused gather-GEMM-scatter kernel, ...) only has
to provide this function and register itself::

    from minkocc.sparse import register_backend
    register_backend("mine", MyBackend())
    set_backend("mine")

The default ``"torch"`` backend is pure PyTorch, runs on CPU and any GPU, and
keeps only the input features and indices for the backward pass (gathered
copies are recomputed), so its memory use is close to MinkowskiEngine's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:  # pragma: no cover
    from .ops import KernelMap


class ConvBackend(Protocol):
    name: str

    def conv(self, feats: torch.Tensor, weight: torch.Tensor, kmap: KernelMap) -> torch.Tensor: ...


def _acc(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.float32)


class _GatherGemmScatter(torch.autograd.Function):
    """GEMMs run in the dtype of ``feats``/``weight`` (bf16/fp16 under AMP);
    sums over kernel offsets accumulate in at least float32, the output dtype."""

    @staticmethod
    def forward(ctx, feats, weight, in_idx, out_idx, counts, num_out):
        out = feats.new_zeros(num_out, weight.shape[2], dtype=_acc(feats.dtype))
        start = 0
        for k, c in enumerate(counts):
            if c:
                i = in_idx[start : start + c]
                o = out_idx[start : start + c]
                out.index_add_(0, o, (feats[i] @ weight[k]).to(out.dtype))
            start += c
        ctx.save_for_backward(feats, weight, in_idx, out_idx)
        ctx.counts = counts
        return out

    @staticmethod
    def backward(ctx, grad_out):
        feats, weight, in_idx, out_idx = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        acc = _acc(feats.dtype)
        grad_x = torch.zeros(feats.shape, dtype=acc, device=feats.device) if need_x else None
        grad_w = torch.zeros(weight.shape, dtype=acc, device=weight.device) if need_w else None
        grad_out = grad_out.contiguous().to(feats.dtype)
        start = 0
        for k, c in enumerate(ctx.counts):
            if c:
                i = in_idx[start : start + c]
                o = out_idx[start : start + c]
                g = grad_out[o]
                if need_x:
                    grad_x.index_add_(0, i, (g @ weight[k].T).to(acc))
                if need_w:
                    grad_w[k] = (feats[i].T @ g).to(acc)
            start += c
        grad_x = grad_x.to(feats.dtype) if need_x else None
        grad_w = grad_w.to(weight.dtype) if need_w else None
        return grad_x, grad_w, None, None, None, None


def _autocast_dtype(device_type: str) -> torch.dtype | None:
    """The active autocast dtype for ``device_type``, or None."""
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    except TypeError:  # torch < 2.4: no per-device query
        if device_type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
    return None


class TorchBackend:
    name = "torch"

    def conv(self, feats, weight, kmap):
        dtype = _autocast_dtype(feats.device.type) or feats.dtype
        # Autocast does not reach inside the Function; cast explicitly instead.
        with torch.autocast(feats.device.type, enabled=False):
            return _GatherGemmScatter.apply(
                feats.to(dtype),
                weight.to(dtype),
                kmap.in_idx,
                kmap.out_idx,
                kmap.counts,
                kmap.num_out,
            )


_BACKENDS: dict[str, ConvBackend] = {"torch": TorchBackend()}
_ACTIVE = "torch"


def register_backend(name: str, backend: ConvBackend) -> None:
    _BACKENDS[name] = backend


def set_backend(name: str) -> None:
    global _ACTIVE
    if name not in _BACKENDS:
        raise KeyError(f"unknown sparse backend {name!r}; registered: {sorted(_BACKENDS)}")
    _ACTIVE = name


def get_backend() -> ConvBackend:
    return _BACKENDS[_ACTIVE]


def available_backends() -> list[str]:
    return sorted(_BACKENDS)
