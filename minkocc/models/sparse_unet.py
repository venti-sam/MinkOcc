"""Sparse ResNet encoder and generative decoder (Mink-GenUNet).

The decoder grows voxels with generative transposed convolutions and prunes
them with a per-level occupancy classifier. During training, voxels that are
occupied in the target are always kept at the intermediate levels, so the
finer levels can learn from them even before the classifier is accurate.

Attention can be added to the decoder levels
(:mod:`minkocc.models.voxel_transformer`): window self-attention among a
level's voxels, and a dense bottleneck that turns one coarse level into a
token for every cell of the grid, so that level's classifier proposes
occupancy for the whole scene instead of only next to existing voxels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from ..config import DecoderConfig, SparseBackboneConfig
from ..sparse import (
    SparseBatchNorm,
    SparseConv3d,
    SparseGenerativeConvTranspose3d,
    SparseLinear,
    SparseReLU,
    SparseSqueezeExcite,
    SparseTensor,
)


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1, se_reduction: int = 0):
        super().__init__()
        self.conv1 = SparseConv3d(in_planes, planes, 3, stride)
        self.bn1 = SparseBatchNorm(planes)
        self.conv2 = SparseConv3d(planes, planes, 3, 1)
        self.bn2 = SparseBatchNorm(planes)
        self.relu = SparseReLU()
        self.se = SparseSqueezeExcite(planes, se_reduction) if se_reduction > 0 else None
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                SparseConv3d(in_planes, planes, 1, stride), SparseBatchNorm(planes)
            )

    def forward(self, x: SparseTensor) -> SparseTensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        identity = self.downsample(x) if self.downsample is not None else x
        return self.relu(out + identity)


class SparseResNetEncoder(nn.Module):
    """Stem (stride 1) followed by stages that each halve the resolution."""

    def __init__(self, in_channels: int, cfg: SparseBackboneConfig):
        super().__init__()
        self.stem = nn.Sequential(
            SparseConv3d(in_channels, cfg.in_planes, 3, 1),
            SparseBatchNorm(cfg.in_planes),
            SparseReLU(),
        )
        self.stages = nn.ModuleList()
        in_planes = cfg.in_planes
        for planes, blocks in zip(cfg.planes, cfg.blocks):
            layers = [BasicBlock(in_planes, planes, 2, cfg.se_reduction)]
            layers += [BasicBlock(planes, planes, 1, cfg.se_reduction) for _ in range(blocks - 1)]
            self.stages.append(nn.Sequential(*layers))
            in_planes = planes
        self.out_channels = tuple(cfg.planes)

    def forward(self, x: SparseTensor) -> list[SparseTensor]:
        x = self.stem(x)
        outs = []
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return outs


def _up_block(cin: int, cout: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        SparseGenerativeConvTranspose3d(cin, cout, kernel, 2),
        SparseBatchNorm(cout),
        SparseReLU(),
        SparseConv3d(cout, cout, 3, 1),
        SparseBatchNorm(cout),
        SparseReLU(),
    )


@dataclass
class DecoderLevel:
    coords: torch.Tensor  # (N, 4) coordinates the classifier scored
    stride: int
    logits: torch.Tensor  # (N,) occupancy logits


@dataclass
class DecoderOutput:
    final: SparseTensor  # pruned full-resolution voxels
    final_occ_logits: torch.Tensor  # (N_final,) occupancy logit of each kept voxel
    levels: list[DecoderLevel]


MIN_POSITIVES = 20  # target voxels a level needs in a batch to update its keep threshold
KEEP_FLOOR = -8.0  # the lowest keep threshold (logit)


def _highest(keep: torch.Tensor, logits: torch.Tensor, limit: int) -> torch.Tensor:
    """``keep`` cut down to its ``limit`` highest logits (unchanged if it has fewer)."""
    if limit <= 0:
        return torch.zeros_like(keep)
    if int(keep.sum()) <= limit:
        return keep
    top = logits.detach().float().masked_fill(~keep, float("-inf")).topk(limit).indices
    out = torch.zeros_like(keep)
    out[top] = True
    return out


class GenerativeDecoder(nn.Module):
    """Args:
    fusers: optional {stride: module} applied to that level's voxels (with the
        camera context) before its occupancy classifier.
    bottleneck: optional dense transformer bottleneck; it replaces the fuser
        of its level and makes that level dense.
    window_attention: optional {stride: module} of voxel self-attention,
        applied to that level's voxels first.
    depth_cues: optional {stride: module} adding the depth head's reading of
        each voxel just before its occupancy classifier (stride 1: the final
        level). Applied after the fusers.

    ``cfg.keep_recall`` makes the keep thresholds of the intermediate levels
    learned: see :meth:`_track`.
    """

    def __init__(
        self,
        in_channels: tuple[int, ...],
        cfg: DecoderConfig,
        fusers: dict[int, nn.Module] | None = None,
        bottleneck: nn.Module | None = None,
        window_attention: dict[int, nn.Module] | None = None,
        depth_cues: dict[int, nn.Module] | None = None,
    ):
        super().__init__()
        self.fusers = nn.ModuleDict({str(s): m for s, m in (fusers or {}).items()})
        self.bottleneck = bottleneck
        self.window_attention = nn.ModuleDict(
            {str(s): m for s, m in (window_attention or {}).items()}
        )
        self.depth_cues = nn.ModuleDict({str(s): m for s, m in (depth_cues or {}).items()})
        n = len(in_channels)
        if len(cfg.upsample_kernels) != n - 1:
            raise ValueError("need one upsample kernel per decoder level")
        self.up = nn.ModuleList()
        self.cls = nn.ModuleList()
        for idx, i in enumerate(range(n - 1, 0, -1)):
            self.up.append(_up_block(in_channels[i], in_channels[i - 1], cfg.upsample_kernels[idx]))
            self.cls.append(SparseLinear(in_channels[i - 1], 1))
        self.final = _up_block(in_channels[0], cfg.out_channels, 2)
        self.final_cls = SparseLinear(cfg.out_channels, 1)
        self.out_channels = cfg.out_channels
        self.max_train_voxels = cfg.max_train_voxels
        self.keep_recall = tuple(cfg.keep_recall)
        self.keep_momentum = cfg.keep_momentum
        # Logit above which each intermediate level keeps a voxel (deepest
        # first). Zero is the usual p = 0.5; the buffer is part of the
        # checkpoint, so inference prunes exactly like training did.
        self.register_buffer("keep_threshold", torch.zeros(n - 1))

    @staticmethod
    def _prune(
        x: SparseTensor, keep: torch.Tensor, fallback: torch.Tensor | None = None
    ) -> SparseTensor:
        # If nothing passes (early in training) keep everything, as the original
        # did; after a dense bottleneck, everything a voxel had reached.
        if bool(keep.any()):
            return x.prune(keep)
        if fallback is not None and bool(fallback.any()):
            return x.prune(fallback)
        return x

    @torch.no_grad()
    def _track(self, idx: int, logits: torch.Tensor, target: torch.Tensor) -> None:
        """Move level ``idx``'s keep threshold towards the logit that only
        ``1 - recall`` of the target-occupied voxels fall below.

        The occupancy loss puts the cut at p = 0.5, as if a dropped and a kept
        voxel cost the same. At a coarse level a dropped cell loses everything
        inside it, a spurious one is pruned a level down. The target voxels
        are always kept in training, so every one of them is a candidate here
        whatever the levels above decided. The threshold only ever lowers the
        cut (at most to logit 0, at least ``KEEP_FLOOR``).
        """
        recall = self.keep_recall[idx] if self.keep_recall else 0.0
        if not recall:
            return
        pos = logits.detach().float()[target]
        if pos.numel() < MIN_POSITIVES:
            return
        q = torch.quantile(pos, 1.0 - recall).clamp(min=KEEP_FLOOR, max=0.0)
        m = self.keep_momentum
        self.keep_threshold[idx] = m * self.keep_threshold[idx] + (1.0 - m) * q

    def _limit(self, x: SparseTensor) -> int:
        """Most voxels training keeps at this level, or 0 for no limit.

        Before the occupancy classifiers have learned, the sign of their logits
        is a coin toss, and every voxel that passes grows children at the next
        level. An unlucky initialisation kept several times the scene's voxels
        in the first steps and ran a 16 GB GPU out of memory. The limit is far
        above what a trained model keeps, so it only cuts such a start. Surfaces
        thin out with the square of the stride, hence the scaling.
        """
        if not self.training or self.max_train_voxels <= 0:
            return 0
        return max(self.max_train_voxels * x.batch_size // x.stride**2, 1)

    def forward(
        self,
        feats: list[SparseTensor],
        keep_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        context=None,
    ) -> DecoderOutput:
        out = feats[-1]
        levels: list[DecoderLevel] = []
        for idx, i in enumerate(range(len(feats) - 1, 0, -1)):
            out = self.up[idx](out) + feats[i - 1]
            if str(out.stride) in self.window_attention:
                out = self.window_attention[str(out.stride)](out)
            empty = None
            if self.bottleneck is not None and out.stride == self.bottleneck.stride:
                out, empty = self.bottleneck(out, context)
            elif context is not None and str(out.stride) in self.fusers:
                out = self.fusers[str(out.stride)](out, context)
            if str(out.stride) in self.depth_cues:
                out = self.depth_cues[str(out.stride)](out, context)
            logits = self.cls[idx](out).feats[:, 0]
            if empty is not None:
                logits = logits + self.bottleneck.empty_logit.to(logits.dtype) * empty
            levels.append(DecoderLevel(out.coords, out.stride, logits))
            threshold = self.keep_threshold[idx]
            keep = logits.detach().float() > threshold
            limit = self._limit(out)
            if self.training and keep_fn is not None:
                # The target voxels always stay; the limit cuts the others.
                target = keep_fn(out.coords, out.stride)
                self._track(idx, logits, target)
                if limit:
                    keep = _highest(keep & ~target, logits, limit - int(target.sum()))
                keep = keep | target
            elif limit:
                keep = _highest(keep, logits, limit)
            out = self._prune(out, keep, None if empty is None else ~empty)
        out = self.final(out)
        if "1" in self.depth_cues:
            out = self.depth_cues["1"](out, context)
        logits = self.final_cls(out).feats[:, 0]
        levels.append(DecoderLevel(out.coords, out.stride, logits))
        keep = logits.detach() > 0
        if not bool(keep.any()):
            keep = torch.ones_like(keep)  # nothing passes (early in training): keep everything
        limit = self._limit(out)
        if limit:
            keep = _highest(keep, logits, limit)
        if not bool(keep.all()):
            out, logits = out.prune(keep), logits[keep]
        return DecoderOutput(out, logits, levels)
