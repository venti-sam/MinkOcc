"""Per-sample training targets on the occupancy grid.

Two dense grids drive the 3D losses:

``state`` (B, X, Y, Z) uint8
    0 = free, 1 = occupied, 255 = unknown. BCE is computed on known voxels only.
``semantics`` (B, X, Y, Z) int64
    Occ3D class id (incl. 17 = free) or 255 = ignore. Used by the 3D CE.

Sources, per sample and per phase:
* labelled frame and ``phase.occ3d``: Occ3D labels. Voxels outside the camera
  mask are *unknown* (not free) when ``ignore_unobserved`` is set; the old code
  relabelled them free, teaching that occluded space is empty.
* otherwise, if ``phase.lidar`` and a LiDAR-accumulation target exists: its
  state, and with ``phase.lidar_semantics`` its voted classes (occupied voxels
  with a confident vote, ray-cast free voxels as ``free``). Those samples are
  marked ``voted`` so the losses can weight them apart from Occ3D labels.
* otherwise: everything unknown (no 3D loss for that sample).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import PhaseConfig
from .constants import IGNORE_LABEL, STATE_FREE, STATE_OCCUPIED, STATE_UNKNOWN


@dataclass
class Targets:
    state: torch.Tensor  # (B, X, Y, Z) uint8
    semantics: torch.Tensor  # (B, X, Y, Z) int64
    has_state: torch.Tensor  # (B,) bool
    has_semantics: torch.Tensor  # (B,) bool
    voted: torch.Tensor  # (B,) bool: semantics are voted pseudo-labels, not Occ3D

    @property
    def has_occ3d_semantics(self) -> torch.Tensor:
        return self.has_semantics & ~self.voted

    @property
    def occupied(self) -> torch.Tensor:
        return self.state == STATE_OCCUPIED


def occ3d_state(
    semantics: torch.Tensor, mask_camera: torch.Tensor, ignore_unobserved: bool, *, free_label: int
) -> torch.Tensor:
    state = torch.where(semantics.long() != free_label, STATE_OCCUPIED, STATE_FREE).to(torch.uint8)
    if ignore_unobserved:
        state = torch.where(mask_camera.bool(), state, torch.full_like(state, STATE_UNKNOWN))
    return state


def occ3d_semantics(
    semantics: torch.Tensor, mask_camera: torch.Tensor, ignore_unobserved: bool
) -> torch.Tensor:
    sem = semantics.long()
    if ignore_unobserved:
        sem = torch.where(mask_camera.bool(), sem, torch.full_like(sem, IGNORE_LABEL))
    return sem


def build_targets(
    batch: dict, phase: PhaseConfig, ignore_unobserved: bool = True, *, free_label: int
) -> Targets:
    sem3d = batch["occ3d_semantics"]
    shape = sem3d.shape
    device = sem3d.device
    state = torch.full(shape, STATE_UNKNOWN, dtype=torch.uint8, device=device)
    semantics = torch.full(shape, IGNORE_LABEL, dtype=torch.long, device=device)
    use_occ3d = batch["has_occ3d"].to(device) & bool(phase.occ3d)
    use_lidar = batch["has_lidar"].to(device) & ~use_occ3d & bool(phase.lidar)
    if use_occ3d.any():
        m = batch["occ3d_mask_camera"][use_occ3d]
        state[use_occ3d] = occ3d_state(
            sem3d[use_occ3d], m, ignore_unobserved, free_label=free_label
        )
        semantics[use_occ3d] = occ3d_semantics(sem3d[use_occ3d], m, ignore_unobserved)
    if use_lidar.any():
        state[use_lidar] = batch["lidar_state"][use_lidar].to(torch.uint8)
    voted = torch.zeros_like(use_lidar)
    if phase.lidar_semantics and "has_lidar_semantics" in batch:
        voted = use_lidar & batch["has_lidar_semantics"].to(device)
    if voted.any():
        st = state[voted]
        votes = batch["lidar_semantics"][voted].long()
        ignore = torch.full_like(votes, IGNORE_LABEL)
        semantics[voted] = torch.where(
            st == STATE_OCCUPIED,
            votes,
            torch.where(st == STATE_FREE, torch.full_like(votes, free_label), ignore),
        )
    return Targets(state, semantics, use_occ3d | use_lidar, use_occ3d | voted, voted)


# ---------------------------------------------------------------------------
# Looking up dense grids at sparse coordinates
# ---------------------------------------------------------------------------


def pool_grid(mask: torch.Tensor, stride: int) -> torch.Tensor:
    """(B, X, Y, Z) bool -> (B, ceil(X/s), ...) bool: any voxel set in each s^3 cell."""
    if stride == 1:
        return mask
    pooled = F.max_pool3d(mask[:, None].float(), kernel_size=stride, stride=stride, ceil_mode=True)
    return pooled[:, 0] > 0


def lookup_grid(grid: torch.Tensor, coords: torch.Tensor, stride: int, fill=0):
    """Values of a (B, X', Y', Z') grid at (N, 4) coordinates of tensor stride ``stride``.

    Returns ``(values, in_range)``; out-of-range coordinates get ``fill``.
    """
    q = torch.div(coords[:, 1:], stride, rounding_mode="floor")
    size = torch.tensor(grid.shape[1:], device=coords.device)
    in_range = ((q >= 0) & (q < size)).all(dim=1)
    values = torch.full((coords.shape[0],), fill, dtype=grid.dtype, device=grid.device)
    if in_range.any():
        b = coords[in_range, 0]
        qi = q[in_range]
        values[in_range] = grid[b, qi[:, 0], qi[:, 1], qi[:, 2]]
    return values, in_range


class PooledOccupancy:
    """Caches pooled copies of an occupied-voxel grid, one per tensor stride."""

    def __init__(self, occupied: torch.Tensor):
        self.occupied = occupied
        self._pooled: dict[int, torch.Tensor] = {}

    def __call__(self, coords: torch.Tensor, stride: int) -> torch.Tensor:
        if stride not in self._pooled:
            self._pooled[stride] = pool_grid(self.occupied, stride)
        values, _ = lookup_grid(self._pooled[stride], coords, stride, fill=False)
        return values
