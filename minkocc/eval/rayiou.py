"""RayIoU (SparseOcc protocol) in pure PyTorch.

Rays shaped like a nuScenes LiDAR scan (14 pitch angles x 360 azimuths, see
:func:`lidar_ray_directions`) are cast through the predicted and the ground
truth grid from up to 8 LiDAR positions of the same scene, expressed in the
current ego frame (:class:`RayOrigins`). Each ray returns the class of the
first occupied voxel and the distance at which it leaves that voxel (or the
last voxel in the grid if it hits nothing). Rays whose ground truth hits
nothing are dropped. A ray is a true positive for class c at threshold t if
both rays hit class c and their depths differ by less than t metres; RayIoU
is the mean class IoU averaged over t in {1, 2, 4}.

The voxel traversal reproduces the CUDA ``dvr.render_forward`` kernel used by
SparseOcc and by the original MinkOcc release (Amanatides-Woo stepping with
the same tie-breaking), vectorised over rays, so no CUDA extension is needed.

The standard protocol uses the full ground truth (no camera mask). The
original MinkOcc code set ground truth outside the camera mask to free first;
``legacy_gt_camera_mask=True`` reproduces that for comparison with its numbers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch

from ..constants import FREE_LABEL, NUM_CLASSES, OCC3D_CLASSES
from ..geometry import GridSpec, apply_transform, invert_pose

THRESHOLDS = (1.0, 2.0, 4.0)


def lidar_ray_directions() -> torch.Tensor:
    """Unit ray directions of the SparseOcc RayIoU scan pattern, (R, 3) in the ego frame."""
    pitch = [-(math.pi / 2 - math.atan(k + 1)) for k in range(10)]
    while pitch[-1] < 0.21:  # extend upwards to the nuScenes LiDAR field of view
        pitch.append(pitch[-1] + (pitch[-1] - pitch[-2]))
    dirs = [
        (math.cos(p) * math.cos(a), math.cos(p) * math.sin(a), math.sin(p))
        for p in pitch
        for a in np.deg2rad(np.arange(0, 360, 1))
    ]
    return torch.tensor(dirs, dtype=torch.float32)


def first_hit(occupied: torch.Tensor, origin_vox: torch.Tensor, dirs: torch.Tensor):
    """Traverse voxels from ``origin_vox`` (voxel units, inside the grid) along ``dirs``.

    Args:
        occupied: (X, Y, Z) bool grid.
        origin_vox: (3,) origin in voxel units (``(p - range_min) / voxel_size``).
        dirs: (R, 3) unit directions.

    Returns:
        depth (R,) in voxel units: where the ray leaves the first occupied voxel,
            or the last voxel inside the grid if there is none.
        ijk (R, 3) long: that voxel.
        hit (R,) bool.
    """
    device = occupied.device
    size = torch.tensor(occupied.shape, device=device)
    d = dirs.to(device=device, dtype=torch.float64)
    o = origin_vox.to(device=device, dtype=torch.float64).reshape(1, 3).expand_as(d)
    r = d.shape[0]
    v = o.trunc().long()  # int() in the kernel; the origin is inside the grid
    step = torch.where(d >= 0, 1, -1)
    boundary = v + (step > 0).long()
    inf = torch.full_like(d, float("inf"))
    tmax = torch.where(d != 0, (boundary - o) / d, inf)
    tdelta = torch.where(d != 0, step / d, inf)
    depth = torch.zeros(r, dtype=torch.float64, device=device)
    ijk = torch.zeros((r, 3), dtype=torch.long, device=device)
    hit = torch.zeros(r, dtype=torch.bool, device=device)
    active = torch.ones(r, dtype=torch.bool, device=device)
    was_inside = torch.zeros(r, dtype=torch.bool, device=device)
    rows = torch.arange(r, device=device)
    for _ in range(int(size.sum()) + 2):
        inside = ((v >= 0) & (v < size)).all(dim=1)
        active &= inside | ~was_inside  # left the grid: done
        if not bool(active.any()):
            break
        tx, ty, tz = tmax.unbind(1)
        axis = torch.where(tx < ty, torch.where(tx < tz, 0, 2), torch.where(ty < tz, 1, 2))
        exit_d = tmax[rows, axis]
        rec = active & inside
        vc = v.clamp(min=torch.zeros_like(size), max=size - 1)
        occ = rec & occupied[vc[:, 0], vc[:, 1], vc[:, 2]]
        depth = torch.where(rec, exit_d, depth)
        ijk = torch.where(rec[:, None], v, ijk)
        hit |= occ
        active &= ~occ
        was_inside |= rec
        v[rows, axis] += step[rows, axis]
        tmax[rows, axis] += tdelta[rows, axis]
    return depth, ijk, hit


def cast(
    semantics: torch.Tensor,
    origin: torch.Tensor,
    dirs: torch.Tensor,
    grid: GridSpec,
    free_label: int = FREE_LABEL,
):
    """Class and depth (metres) of each ray's first hit in a semantic grid."""
    lo = torch.tensor(grid.range_min, dtype=torch.float64, device=semantics.device)
    origin_vox = (origin.to(semantics.device, torch.float64) - lo) / grid.voxel_size
    depth, ijk, _ = first_hit(semantics != free_label, origin_vox, dirs)
    label = semantics[ijk[:, 0], ijk[:, 1], ijk[:, 2]].long()
    return label, depth * grid.voxel_size


class RayOrigins:
    """LiDAR positions of a scene in the ego frame of each keyframe (SparseOcc's EgoPoseDataset)."""

    def __init__(self, infos: Sequence[dict], max_origins: int = 8, max_xy: float = 39.0):
        self.max_origins = max_origins
        self.max_xy = max_xy
        self.scenes: dict[str, list[dict]] = defaultdict(list)
        for info in infos:
            self.scenes[info["scene_name"]].append(info)
        for frames in self.scenes.values():
            frames.sort(key=lambda i: i["timestamp"])

    def __call__(self, info: dict) -> np.ndarray:
        ego_from_global = invert_pose(np.asarray(info["ego2global"], np.float64))
        origins = []
        for other in self.scenes[info["scene_name"]]:
            global_from_lidar = np.asarray(other["ego2global"], np.float64) @ np.asarray(
                other["lidar2ego"], np.float64
            )
            p = apply_transform(ego_from_global @ global_from_lidar, np.zeros((1, 3)))[0]
            if abs(p[0]) < self.max_xy and abs(p[1]) < self.max_xy:
                origins.append(p)
        if len(origins) > self.max_origins:
            pick = np.round(np.linspace(0, len(origins) - 1, self.max_origins)).astype(np.int64)
            origins = [origins[i] for i in pick]
        return np.stack(origins).astype(np.float32)


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


class RayIoU:
    def __init__(
        self,
        grid: GridSpec,
        num_classes: int = NUM_CLASSES,
        free_label: int = FREE_LABEL,
        thresholds=THRESHOLDS,
    ):
        self.grid = grid
        self.num_classes = num_classes
        self.free_label = free_label
        self.thresholds = tuple(thresholds)
        self.dirs = lidar_ray_directions()
        self.counts = torch.zeros(
            (2 + len(self.thresholds), num_classes), dtype=torch.float64
        )  # gt, pred, tp@t
        self.num_frames = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor, origins) -> None:
        """One frame: (X, Y, Z) predicted and ground-truth labels, (K, 3) ray origins (ego, metres)."""
        pred, gt = torch.as_tensor(pred), torch.as_tensor(gt).to(torch.as_tensor(pred).device)
        origins = torch.as_tensor(origins, dtype=torch.float64)
        k = self.num_classes
        counts = torch.zeros_like(self.counts)
        for origin in origins:
            p_lab, p_dep = cast(pred, origin, self.dirs, self.grid, self.free_label)
            g_lab, g_dep = cast(gt, origin, self.dirs, self.grid, self.free_label)
            keep = g_lab != self.free_label
            p_lab, p_dep, g_lab, g_dep = p_lab[keep], p_dep[keep], g_lab[keep], g_dep[keep]
            counts[0] += torch.bincount(g_lab.clamp(0, k - 1), minlength=k).double().cpu()
            counts[1] += torch.bincount(p_lab.clamp(0, k - 1), minlength=k).double().cpu()
            same = g_lab == p_lab
            for j, t in enumerate(self.thresholds):
                tp = same & ((p_dep - g_dep).abs() < t)
                counts[2 + j] += (
                    torch.bincount(g_lab[tp].clamp(0, k - 1), minlength=k).double().cpu()
                )
        self.counts += counts
        self.num_frames += 1

    def merge(self, counts: torch.Tensor, num_frames: int) -> None:
        self.counts += counts.double().cpu()
        self.num_frames += num_frames

    def compute(self) -> dict:
        gt, pred = self.counts[0].numpy(), self.counts[1].numpy()
        classes = [c for c in range(self.num_classes) if c != self.free_label]
        names = (
            OCC3D_CLASSES
            if self.num_classes == len(OCC3D_CLASSES)
            else [str(i) for i in range(self.num_classes)]
        )
        per_t = []
        for j in range(len(self.thresholds)):
            tp = self.counts[2 + j].numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                iou = tp / (gt + pred - tp)
            per_t.append(iou[classes])
        per_t = np.asarray(per_t)
        result = {
            "RayIoU": _nanmean(per_t) * 100.0,
            "num_frames": self.num_frames,
        }
        for t, iou in zip(self.thresholds, per_t):
            result[f"RayIoU@{t:g}"] = _nanmean(iou) * 100.0
        result["per_class_RayIoU"] = {
            names[c]: _nanmean(per_t[:, i]) * 100.0 for i, c in enumerate(classes)
        }
        return result
