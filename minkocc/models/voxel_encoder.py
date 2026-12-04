"""Point-to-voxel encoder, optionally with point-image fusion (MVX-Net style).

With ``model.fusion.type = "point"`` (the paper's fusion) image features are
sampled at each LiDAR point here. With ``"deformable"`` this encoder is
LiDAR-only and the cameras are fused afterwards by
:mod:`minkocc.models.fusion`, which uses the voxel means returned here as
reference points.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..config import VoxelEncoderConfig
from ..geometry import GridSpec, project_points
from ..sparse import SparseTensor, decode_keys, encode_coords


def _scatter_max(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros(n, src.shape[1])
    return out.scatter_reduce(
        0, index[:, None].expand_as(src), src, reduce="amax", include_self=False
    )


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros(n, src.shape[1]).index_add_(0, index, src)
    count = torch.bincount(index, minlength=n).clamp(min=1).to(src.dtype)
    return out / count[:, None]


class PointImageFusion(nn.Module):
    """Samples multi-scale image features at each point's projection.

    Points are projected with ``img_from_grid`` (intrinsics, extrinsics and
    the image augmentation in one matrix). Features are averaged only over
    the cameras that actually see the point; the original implementation
    averaged over all six, diluting every feature by the cameras that miss it.
    """

    def __init__(self, img_channels, pts_channels, mid_channels, out_channels, levels):
        super().__init__()
        self.levels = tuple(levels)
        self.lateral = nn.ModuleList(
            [nn.Conv2d(img_channels, mid_channels, 3, padding=1) for _ in self.levels]
        )
        self.img_transform = nn.Sequential(
            nn.Linear(mid_channels * len(self.levels), out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01),
        )
        self.pts_transform = nn.Sequential(
            nn.Linear(pts_channels, out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d | nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def sample(self, img_feats, xyz_list, img_from_grid, input_hw) -> torch.Tensor:
        h, w = input_hw
        num_views = img_from_grid.shape[1]
        lateral = [conv(img_feats[lvl]) for conv, lvl in zip(self.lateral, self.levels)]
        out = []
        for b, xyz in enumerate(xyz_list):
            uv, depth = project_points(img_from_grid[b], xyz)  # (V, P, 2), (V, P)
            valid = (depth > 0.1) & (uv[..., 0] > -0.5) & (uv[..., 0] < w - 0.5)
            valid &= (uv[..., 1] > -0.5) & (uv[..., 1] < h - 0.5)
            grid = torch.stack([(uv[..., 0] + 0.5) / w, (uv[..., 1] + 0.5) / h], dim=-1) * 2 - 1
            grid = grid.unsqueeze(1)  # (V, 1, P, 2)
            weight = valid.to(xyz.dtype)
            denom = weight.sum(0).clamp(min=1.0)[:, None]
            per_level = []
            for feat in lateral:
                f = feat[b * num_views : (b + 1) * num_views]
                s = F.grid_sample(f, grid.to(f.dtype), mode="bilinear", align_corners=False)
                s = s[:, :, 0].permute(0, 2, 1)  # (V, P, C)
                per_level.append((s * weight[..., None]).sum(0) / denom)
            out.append(torch.cat(per_level, dim=1))
        return torch.cat(out, dim=0)

    def forward(self, pts_feats, xyz_list, img_feats, img_from_grid, input_hw):
        img = self.img_transform(self.sample(img_feats, xyz_list, img_from_grid, input_hw))
        return torch.relu(img + self.pts_transform(pts_feats))


class VoxelEncoder(nn.Module):
    """Dynamic VFE: per-point MLPs with voxel max-pooling, fused with image features.

    Output voxel coordinates are integer indices of the occupancy grid,
    ``[batch, i, j, k]``, so they line up with the labels by construction.
    """

    def __init__(
        self,
        cfg: VoxelEncoderConfig,
        grid: GridSpec,
        point_dims: int,
        img_channels: int,
        point_fusion: bool = True,
    ):
        super().__init__()
        point_fusion = point_fusion and cfg.use_image
        self.grid = grid
        in_ch = point_dims + 6  # + offset to voxel mean + offset to voxel centre
        chans = [in_ch, *cfg.feat_channels]
        self.layers = nn.ModuleList()
        for i in range(len(chans) - 1):
            cin = chans[i] * (2 if i > 0 else 1)
            self.layers.append(
                nn.Sequential(
                    nn.Linear(cin, chans[i + 1], bias=False),
                    nn.BatchNorm1d(chans[i + 1], eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                )
            )
        self.out_channels = cfg.fusion_out_channels if point_fusion else chans[-1]
        self.fusion = (
            PointImageFusion(
                img_channels,
                chans[-1],
                cfg.fusion_mid_channels,
                cfg.fusion_out_channels,
                cfg.fusion_levels,
            )
            if point_fusion
            else None
        )

    def voxelize(self, points: list[torch.Tensor]):
        coords = []
        for b, p in enumerate(points):
            idx = self.grid.world_to_index(p[:, :3])
            if not bool(self.grid.in_bounds(idx).all()):
                raise ValueError("points outside the grid; crop them in the data pipeline")
            coords.append(torch.cat([torch.full_like(idx[:, :1], b), idx], dim=1))
        coords = torch.cat(coords, dim=0)
        uniq, inverse = torch.unique(encode_coords(coords), return_inverse=True)
        return decode_keys(uniq), inverse

    def forward(
        self, points, img_feats=None, img_from_grid=None, input_hw=None, return_means=False
    ):
        """Voxel features as a SparseTensor (and, with ``return_means``, the
        (N, 3) mean point of each voxel)."""
        batch_size = len(points)
        voxel_coords, inverse = self.voxelize(points)
        n = voxel_coords.shape[0]
        pts = torch.cat(points, dim=0)
        xyz = pts[:, :3]
        mean = _scatter_mean(xyz, inverse, n)
        centre = self.grid.index_to_world(voxel_coords[:, 1:]).to(xyz.dtype)
        x = torch.cat([pts, xyz - mean[inverse], xyz - centre[inverse]], dim=1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            last = i == len(self.layers) - 1
            if last and self.fusion is not None and img_feats is not None:
                x = self.fusion(x, [p[:, :3] for p in points], img_feats, img_from_grid, input_hw)
            voxel = _scatter_max(x, inverse, n)
            if not last:
                x = torch.cat([x, voxel[inverse]], dim=1)
        out = SparseTensor(voxel_coords, voxel, stride=1, batch_size=batch_size)
        return (out, mean) if return_means else out
