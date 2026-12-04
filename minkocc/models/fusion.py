"""Camera-LiDAR fusion: deformable cross-attention from sparse voxels to the cameras.

Each voxel is a query. It is projected into every camera that sees it and,
per camera, samples ``points`` locations around its projection on each FPN
level, with offsets and weights predicted from the query (multi-scale
deformable attention, Deformable DETR / BEVFormer). The query carries the
voxel's features, its position and its depth in that camera, so it can learn
where to look (larger footprints for near or coarse voxels). The per-camera
results are averaged over the cameras that see the voxel.

**Depth awareness.** Projection alone cannot tell a voxel from whatever is in
front of or behind it on the same pixel ray: a voxel behind a parked car
projects onto the car. The depth head (:class:`DepthHead`, supervised by
projected LiDAR) predicts a distribution over depth per pixel; at the
voxel's projection it gives ``p_surface``, the probability that the surface
seen there lies within the voxel, and ``p_front``, that it lies in front.
Each camera's sample is also added weighted by ``p_surface``, and both
probabilities are passed on as features, so the network can ignore images
of occluders and use "the camera sees a surface here" as a geometry cue.
This matters most for voxels the decoder completed, which have no LiDAR
point to vouch for them.

Used at three places (``model.fusion``): the input voxels (before the
sparse encoder), chosen decoder levels (before their occupancy classifier)
and the final voxels (context for the semantic head). Pure PyTorch
(``grid_sample``), no compiled extensions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..config import DepthConfig, FusionConfig
from ..geometry import GridSpec, project_points
from ..sparse import SparseTensor


@dataclass
class CameraContext:
    """Everything a fusion site needs from the image branch for one batch."""

    feats: list[torch.Tensor]  # FPN levels, each (B * V, C, H_l, W_l)
    img_from_grid: torch.Tensor  # (B, V, 4, 4) grid frame -> augmented image pixels
    image_hw: tuple[int, int]  # network input size
    depth_prob: torch.Tensor | None = None  # (B * V, D, H_d, W_d), softmax over depth bins
    depth_centres: torch.Tensor | None = None  # (D,) metres
    depth_step: float = 0.0


def depth_bin_centres(cfg: DepthConfig, device=None) -> torch.Tensor:
    lo, hi, step = cfg.bins
    n = int(round((hi - lo) / step))
    return lo + (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * step


class DepthHead(nn.Module):
    """Per-pixel logits over depth bins on one FPN level."""

    def __init__(self, in_channels: int, cfg: DepthConfig):
        super().__init__()
        self.num_bins = len(depth_bin_centres(cfg))
        mid = cfg.mid_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, self.num_bins, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def _mlp(cin: int, cout: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(cin, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, cout))


@dataclass
class _Pairs:
    """(voxel, camera) pairs where the camera sees the voxel, grouped by image."""

    row: torch.Tensor  # (P,) voxel row
    image: torch.Tensor  # (P,) b * V + v, sorted ascending
    uv: torch.Tensor  # (P, 2) pixel coordinates (centres at integers)
    depth: torch.Tensor  # (P,) metres along the camera axis
    counts: list[int]  # pairs per image


def camera_pairs(
    centres: torch.Tensor, batch_idx: torch.Tensor, ctx: CameraContext, min_depth: float = 0.1
) -> _Pairs:
    """All (voxel, camera) pairs whose projection lands inside the image."""
    b_size, n_views = ctx.img_from_grid.shape[:2]
    h, w = ctx.image_hw
    rows, images, uvs, depths = [], [], [], []
    for b in range(b_size):
        sel = torch.nonzero(batch_idx == b).flatten()
        if sel.numel() == 0:
            continue
        uv, depth = project_points(
            ctx.img_from_grid[b].float(), centres[sel].float()
        )  # (V, N, 2), (V, N)
        ok = (depth > min_depth) & (uv[..., 0] > -0.5) & (uv[..., 0] < w - 0.5)
        ok &= (uv[..., 1] > -0.5) & (uv[..., 1] < h - 0.5)
        v_idx, n_idx = torch.nonzero(ok, as_tuple=True)
        rows.append(sel[n_idx])
        images.append(b * n_views + v_idx)
        uvs.append(uv[v_idx, n_idx])
        depths.append(depth[v_idx, n_idx])
    if not rows:
        empty = centres.new_zeros(0)
        return _Pairs(
            empty.long(), empty.long(), centres.new_zeros(0, 2), empty, [0] * (b_size * n_views)
        )
    image = torch.cat(images)
    order = torch.argsort(image, stable=True)
    image = image[order]
    counts = torch.bincount(image, minlength=b_size * n_views).tolist()
    return _Pairs(
        torch.cat(rows)[order], image, torch.cat(uvs)[order], torch.cat(depths)[order], counts
    )


def _normalised(uv: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Pixel coordinates -> grid_sample coordinates (align_corners=False)."""
    h, w = hw
    return torch.stack([(uv[..., 0] + 0.5) / w, (uv[..., 1] + 0.5) / h], dim=-1) * 2 - 1


def depth_cues(
    prob: torch.Tensor, depth: torch.Tensor, half_extent: float, centres: torch.Tensor, step: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``p_surface``, ``p_front`` of (P, D) depth distributions for voxels at ``depth``.

    The voxel spans ``depth +- half_extent``; bins inside count fully, with a
    one-bin linear ramp at each end.
    """
    dist = (centres[None, :] - depth[:, None]).abs() - half_extent
    inside = (1.0 - dist.clamp(min=0.0) / step).clamp(min=0.0)
    front = (centres[None, :] < (depth[:, None] - half_extent)).float() * (1.0 - inside)
    return (prob * inside).sum(1), (prob * front).sum(1)


class DeformableCameraAttention(nn.Module):
    """Multi-camera, multi-scale deformable cross-attention for sparse voxel queries.

    Returns (N, out_dim) features; voxels no camera sees get zeros.
    """

    def __init__(
        self,
        query_dim: int,
        img_dim: int,
        out_dim: int,
        grid: GridSpec,
        cfg: FusionConfig,
        depth_aware: bool,
    ):
        super().__init__()
        self.grid = grid
        self.levels = tuple(cfg.levels)
        self.heads, self.points = cfg.heads, cfg.points
        e = cfg.embed_dim
        self.embed_dim = e
        self.depth_aware = depth_aware
        n_lvl = len(self.levels)
        self.value_proj = nn.ModuleList([nn.Conv2d(img_dim, e, 1) for _ in self.levels])
        self.query_proj = nn.Linear(query_dim, e)
        self.pos_embed = _mlp(3, e)
        self.depth_embed = _mlp(1, e)
        self.offsets = nn.Linear(e, self.heads * n_lvl * self.points * 2)
        self.weights = nn.Linear(e, self.heads * n_lvl * self.points)
        self.out = nn.Linear(2 * e + 2 if depth_aware else e, out_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Deformable DETR: zero offset weights, biases on a ring per head so the
        # points start spread around the reference; uniform attention weights.
        nn.init.zeros_(self.offsets.weight)
        angles = torch.arange(self.heads, dtype=torch.float32) * (2 * math.pi / self.heads)
        ring = torch.stack([angles.cos(), angles.sin()], -1)
        ring = ring / ring.abs().max(-1, keepdim=True).values
        bias = ring[:, None, None, :].repeat(1, len(self.levels), self.points, 1)
        bias = bias * torch.arange(1, self.points + 1, dtype=torch.float32)[None, None, :, None]
        with torch.no_grad():
            self.offsets.bias.copy_(bias.flatten())
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)
        for m in (*self.value_proj, self.query_proj, self.out):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def centres(self, coords: torch.Tensor, stride: int) -> torch.Tensor:
        """Metric centres of (N, 4) voxel coordinates with tensor stride ``stride``."""
        lo = torch.tensor(self.grid.range_min, dtype=torch.float32, device=coords.device)
        return (coords[:, 1:].float() + stride / 2.0) * self.grid.voxel_size + lo

    def forward(
        self,
        query: torch.Tensor,
        coords: torch.Tensor,
        stride: int,
        ctx: CameraContext,
        ref_xyz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = query.shape[0]
        xyz = ref_xyz if ref_xyz is not None else self.centres(coords, stride)
        pairs = camera_pairs(xyz, coords[:, 0], ctx)
        out_dim = self.out.out_features
        if pairs.row.numel() == 0:
            return query.new_zeros(n, out_dim) + 0.0 * self.out.bias.sum()

        lo = torch.tensor(self.grid.range_min, device=xyz.device)
        hi = torch.tensor(self.grid.range_max, device=xyz.device)
        pos = (xyz.float() - lo) / (hi - lo) * 2 - 1
        q_vox = self.query_proj(query.float()) + self.pos_embed(pos)
        q = q_vox[pairs.row] + self.depth_embed(torch.log(pairs.depth.clamp(min=0.1))[:, None])

        p_cnt, h, n_lvl, n_pts = len(pairs.row), self.heads, len(self.levels), self.points
        offsets = self.offsets(q).view(p_cnt, h, n_lvl, n_pts, 2)
        weights = (
            self.weights(q).view(p_cnt, h, n_lvl * n_pts).softmax(-1).view(p_cnt, h, n_lvl, n_pts)
        )
        ref = _normalised(pairs.uv, ctx.image_hw)  # (P, 2) in [-1, 1]

        values = [proj(ctx.feats[lvl]).float() for proj, lvl in zip(self.value_proj, self.levels)]
        head_dim = self.embed_dim // h
        sampled = []
        start = 0
        for img, count in enumerate(pairs.counts):
            if count == 0:
                continue
            sl = slice(start, start + count)
            start += count
            acc = 0.0
            for li, value in enumerate(values):
                _, _, hl, wl = value.shape
                # Offsets are in pixels of this level: 2 / size per pixel in grid units.
                scale = torch.tensor([2.0 / wl, 2.0 / hl], device=value.device)
                loc = ref[sl, None, None, :] + offsets[sl, :, li] * scale  # (n, H, P, 2)
                v = value[img].view(h, head_dim, hl, wl)
                s = F.grid_sample(
                    v,
                    loc.permute(1, 0, 2, 3),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )  # (H, head_dim, n, P)
                acc = acc + (s * weights[sl, :, li].permute(1, 0, 2)[:, None]).sum(-1)
            sampled.append(acc.reshape(self.embed_dim, count).T)
        per_pair = torch.cat(sampled)  # (P, E), same order as the pairs

        denom = torch.bincount(pairs.row, minlength=n).clamp(min=1).to(per_pair.dtype)[:, None]

        def mean_over_cameras(x):
            return x.new_zeros(n, x.shape[1]).index_add_(0, pairs.row, x) / denom

        if not self.depth_aware or ctx.depth_prob is None:
            return self.out(mean_over_cameras(per_pair))
        prob = self._sample_depth(ctx, pairs)  # (P, D)
        half = 0.5 * stride * self.grid.voxel_size
        p_surface, p_front = depth_cues(prob, pairs.depth, half, ctx.depth_centres, ctx.depth_step)
        feats = torch.cat(
            [per_pair, per_pair * p_surface[:, None], p_surface[:, None], p_front[:, None]], dim=1
        )
        return self.out(mean_over_cameras(feats))

    @staticmethod
    def _sample_depth(ctx: CameraContext, pairs: _Pairs) -> torch.Tensor:
        prob = ctx.depth_prob.float()
        out, start = [], 0
        for img, count in enumerate(pairs.counts):
            if count == 0:
                continue
            loc = _normalised(pairs.uv[start : start + count], ctx.image_hw)
            start += count
            s = F.grid_sample(
                prob[img : img + 1], loc[None, :, None, :], mode="bilinear", align_corners=False
            )  # (1, D, n, 1)
            out.append(s[0, :, :, 0].T)
        return torch.cat(out)


class CameraFusionLayer(nn.Module):
    """Pre-norm transformer layer on sparse voxels: camera cross-attention + FFN.

    Both residual branches start at zero, so the layer starts as the identity.
    """

    def __init__(
        self, channels: int, img_dim: int, grid: GridSpec, cfg: FusionConfig, depth_aware: bool
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = DeformableCameraAttention(channels, img_dim, channels, grid, cfg, depth_aware)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * cfg.ffn_ratio),
            nn.GELU(),
            nn.Linear(channels * cfg.ffn_ratio, channels),
        )
        nn.init.zeros_(self.attn.out.weight)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self, x: SparseTensor, ctx: CameraContext, ref_xyz: torch.Tensor | None = None
    ) -> SparseTensor:
        h = x.feats
        h = h + self.attn(self.norm1(h), x.coords, x.stride, ctx, ref_xyz).to(h.dtype)
        h = h + self.ffn(self.norm2(h)).to(h.dtype)
        return x.replace_feats(h)
