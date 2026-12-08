"""Occupancy targets from accumulated LiDAR, for frames without Occ3D labels.

For a target keyframe ``t`` of a scene:

* **Occupied**: LiDAR points from the keyframes around ``t`` (the whole scene
  by default). Static points are moved with the ego poses. Dynamic points are
  handled in one of two ways:

  - *boxes* (3D box annotations): points inside a box follow that object, so
    they are moved with the box pose at the source frame and at ``t``
    (compensated, not smeared). Objects not annotated at ``t`` are dropped.
  - *semantic* (no human labels): points whose 2D pseudo-label is a movable
    class (``Frame.movable``, see :mod:`minkocc.label_lifting`) are used only
    in their own frame, so moving objects leave no trails and need no boxes.

  Returns from the ego vehicle are removed.
* **Free**: voxels traversed by LiDAR rays (sensor to return) from the
  keyframes near ``t``, stopping ``free_stop_margin`` before each return.
  Occupied voxels and voxels inside a box at ``t`` are never free (rays from
  other times may cross where an object is now).
* **Mover shadows** (``mover_shadow > 0``, semantic dynamics): the space just
  behind a movable return of frame ``t`` is unknown unless ``t`` itself sees
  through it. Without boxes nothing else protects the unseen side of a moving
  object from the rays of other frames.
* **Ghosts** (``ghost_passes > 0``): a voxel occupied only by points from
  other frames, but crossed by at least ``ghost_passes`` rays near ``t``,
  is unknown. This catches moving objects the 2D labels missed.
* **Unknown**: everything else. The BCE ignores it.

No semantic labels are needed. With ``semantic`` dynamics no human labels are
used at all, which is what zero-label training needs. The output grid is the
Occ3D grid in the target ego frame. :func:`build_target` also returns voted
per-voxel classes when per-point votes are given.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from .constants import STATE_FREE, STATE_OCCUPIED, STATE_UNKNOWN
from .geometry import (
    GridSpec,
    apply_transform,
    invert_pose,
    make_pose,
    quaternion_to_matrix,
    ray_aabb,
)


@dataclass
class AccumulationConfig:
    occupancy_window: int = 0  # keyframes on each side used for occupancy; 0 = whole scene
    free_window: int = 3  # keyframes on each side used for free-space ray casting
    box_margin: float = 0.1  # metres added to each box side when assigning points
    # Ego-vehicle returns to drop, in the ego frame: x_min, y_min, z_min, x_max, y_max, z_max.
    ego_box: tuple[float, ...] = (-1.2, -1.1, -2.0, 4.0, 1.1, 2.2)
    min_points: int = 1  # returns needed to call a voxel occupied
    ray_step_ratio: float = 0.25  # ray-marching step as a fraction of the voxel size
    free_stop_margin: float = 0.4  # metres before each return left unknown (grazing rays)
    chunk_rays: int = 2048
    # Voxels occupied only by other frames' points and crossed by this many
    # rays near t become unknown (moving objects that left trails). 0 disables.
    ghost_passes: int = 0
    # Semantic dynamics: the space up to this many metres behind a movable
    # return of frame t stays unknown unless t's own rays see through it. Rays
    # from other times cross where a moving object is now and would mark its
    # unseen side free. 0 disables.
    mover_shadow: float = 0.0


@dataclass
class Box:
    global_from_box: np.ndarray  # 4x4, box x along its length
    size_lwh: np.ndarray  # length, width, height


@dataclass
class Frame:
    """One LiDAR keyframe, everything in the global frame."""

    token: str
    ego2global: np.ndarray
    sensor_origin: np.ndarray  # (3,) global
    points: np.ndarray  # (N, 3) global, ego-vehicle returns removed
    instance: np.ndarray  # (N,) index into ``instance_ids`` or -1 for static points
    instance_ids: list[str] = field(default_factory=list)
    boxes: dict[str, Box] = field(default_factory=dict)
    # (N,) bool: movable-class points (semantic dynamics), used only in this frame.
    movable: np.ndarray | None = None
    # (N,) bool: movable-class points found to be parked (accumulated as static).
    parked: np.ndarray | None = None

    def dynamic_mask(self) -> np.ndarray:
        """Points that must not be accumulated as static scene."""
        dyn = self.instance >= 0
        if self.movable is not None:
            dyn = dyn | self.movable
        return dyn


def box_from_annotation(ann: dict) -> Box:
    """nuScenes-style annotation: translation, size (w, l, h), rotation (w, x, y, z)."""
    width, length, height = ann["size"]
    pose = make_pose(quaternion_to_matrix(ann["rotation"]), ann["translation"])
    return Box(pose, np.array([length, width, height], dtype=np.float64))


def points_in_box(points: np.ndarray, box: Box, margin: float = 0.0) -> np.ndarray:
    local = apply_transform(invert_pose(box.global_from_box), points)
    half = box.size_lwh / 2.0 + margin
    return np.all(np.abs(local) <= half, axis=1)


def make_frame(
    token: str,
    points_lidar: np.ndarray,
    lidar2ego: np.ndarray,
    ego2global: np.ndarray,
    annotations: Sequence[dict],
    cfg: AccumulationConfig,
) -> Frame:
    pts_ego = apply_transform(
        np.asarray(lidar2ego, np.float64), points_lidar[:, :3].astype(np.float64)
    )
    lo, hi = np.asarray(cfg.ego_box[:3]), np.asarray(cfg.ego_box[3:])
    on_ego = np.all((pts_ego >= lo) & (pts_ego <= hi), axis=1)
    pts_ego = pts_ego[~on_ego]
    ego2global = np.asarray(ego2global, np.float64)
    pts = apply_transform(ego2global, pts_ego)
    sensor = apply_transform(ego2global @ np.asarray(lidar2ego, np.float64), np.zeros((1, 3)))[0]
    instance = np.full(len(pts), -1, dtype=np.int64)
    ids, boxes = [], {}
    for ann in annotations:
        box = box_from_annotation(ann)
        key = ann["instance_token"]
        # Cheap radius prefilter before the exact box test.
        centre = box.global_from_box[:3, 3]
        radius = float(np.linalg.norm(box.size_lwh / 2.0)) + cfg.box_margin
        near = np.flatnonzero((np.abs(pts - centre) <= radius).all(axis=1) & (instance < 0))
        if len(near):
            inside = near[points_in_box(pts[near], box, cfg.box_margin)]
            instance[inside] = len(ids)
        ids.append(key)
        boxes[key] = box
    return Frame(token, ego2global, sensor, pts, instance, ids, boxes)


# ---------------------------------------------------------------------------
# Accumulation
# ---------------------------------------------------------------------------


def _window(n: int, t: int, half: int) -> range:
    if half <= 0:
        return range(n)
    return range(max(0, t - half), min(n, t + half + 1))


def accumulate(
    frames: Sequence[Frame],
    t: int,
    cfg: AccumulationConfig,
    values: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Points of the occupancy window moved into the ego frame of ``frames[t]``.

    ``values`` (optional, one array per frame aligned with ``Frame.points``)
    are carried along, e.g. per-point label votes. Returns ``(points, values)``.
    """
    target = frames[t]
    target_from_global = invert_pose(target.ego2global)
    pts_out: list[np.ndarray] = []
    val_out: list[np.ndarray] = []

    def add(transform: np.ndarray, f_idx: int, mask: np.ndarray) -> None:
        pts_out.append(apply_transform(transform, frames[f_idx].points[mask]))
        if values is not None:
            val_out.append(values[f_idx][mask])

    for s in _window(len(frames), t, cfg.occupancy_window):
        f = frames[s]
        add(target_from_global, s, ~f.dynamic_mask())
        if s == t and f.movable is not None:
            # Movable-class points (semantic dynamics): only from the target frame.
            add(target_from_global, s, f.movable & (f.instance < 0))
        for idx, key in enumerate(f.instance_ids):
            if key not in target.boxes:
                continue  # object not annotated at t: its position is unknown
            mask = f.instance == idx
            if not mask.any():
                continue
            move = (
                target_from_global
                @ target.boxes[key].global_from_box
                @ invert_pose(f.boxes[key].global_from_box)
            )
            add(move, s, mask)
    points = np.concatenate(pts_out, axis=0) if pts_out else np.zeros((0, 3))
    if values is None:
        return points, None
    width = values[t].shape[1:] if len(values) else ()
    vals = np.concatenate(val_out, axis=0) if val_out else np.zeros((0, *width), np.float32)
    return points, vals


def accumulate_points(frames: Sequence[Frame], t: int, cfg: AccumulationConfig) -> np.ndarray:
    """All points of the occupancy window moved into the ego frame of ``frames[t]``."""
    return accumulate(frames, t, cfg)[0]


def voxel_counts(points: np.ndarray, grid: GridSpec) -> np.ndarray:
    ijk = grid.world_to_index(points)
    ijk = ijk[grid.in_bounds(ijk)]
    flat = np.ravel_multi_index(ijk.T, grid.shape)
    return np.bincount(flat, minlength=int(np.prod(grid.shape))).reshape(grid.shape)


def raycast_free(
    origin,
    ends,
    grid: GridSpec,
    step: float,
    stop_margin: float,
    chunk: int = 2048,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mark voxels traversed by rays ``origin -> ends`` (grid frame) as free.

    Rays are sampled every ``step`` metres inside the grid and stop
    ``stop_margin`` metres before their end point. Returns a (X, Y, Z) bool
    tensor, or, if ``out`` is an integer tensor, adds the number of distinct
    rays crossing each voxel to it.
    """
    ends = torch.as_tensor(ends, dtype=torch.float32)
    device = ends.device if out is None else out.device
    ends = ends.to(device)
    origin = torch.as_tensor(origin, dtype=torch.float32, device=device).reshape(1, 3)
    free = out if out is not None else torch.zeros(grid.shape, dtype=torch.bool, device=device)
    if len(ends) == 0:
        return free
    vec = ends - origin
    dist = vec.norm(dim=1)
    keep = dist > 1e-3
    vec, dist = vec[keep], dist[keep]
    dirs = vec / dist[:, None]
    t_near, t_far = ray_aabb(origin.expand_as(dirs), dirs, grid.range_min, grid.range_max)
    t_end = torch.minimum(t_far, dist - stop_margin)
    ok = t_end > t_near
    dirs, t_near, t_end = dirs[ok], t_near[ok], t_end[ok]
    if len(dirs) == 0:
        return free
    _march(origin, dirs, t_near, t_end, grid, step, chunk, free)
    return free


def _march(origin, dirs, t_near, t_end, grid: GridSpec, step: float, chunk: int, out) -> None:
    """Mark the voxels on ``origin + dirs * [t_near, t_end)`` in ``out`` (bool),
    or count the distinct rays crossing each voxel (integer ``out``)."""
    device = out.device
    flat_out = out.view(-1)
    size = torch.tensor(grid.shape, device=device)
    strides = torch.tensor([grid.shape[1] * grid.shape[2], grid.shape[2], 1], device=device)
    n_vox = int(np.prod(grid.shape))
    for i in range(0, len(dirs), chunk):
        d, tn, te = dirs[i : i + chunk], t_near[i : i + chunk], t_end[i : i + chunk]
        n = int(math.ceil(float((te - tn).max()) / step))
        ts = tn[:, None] + (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * step
        valid = ts < te[:, None]
        pts = origin + d[:, None, :] * ts[..., None]
        ijk = grid.world_to_index(pts[valid])
        inside = ((ijk >= 0) & (ijk < size)).all(dim=1)
        flat = (ijk[inside] * strides).sum(dim=1)
        if out.dtype == torch.bool:
            flat_out[flat] = True
        else:
            ray = torch.arange(len(d), device=device)[:, None].expand_as(valid)[valid][inside]
            key = torch.unique(ray * n_vox + flat)  # count each ray once per voxel
            flat_out.index_add_(0, key % n_vox, torch.ones_like(key, dtype=out.dtype))


def raycast_shadow(
    origin, ends, grid: GridSpec, step: float, depth: float, chunk: int = 2048, device="cpu"
) -> torch.Tensor:
    """(X, Y, Z) bool: voxels up to ``depth`` metres behind each end point, along its ray."""
    shadow = torch.zeros(grid.shape, dtype=torch.bool, device=device)
    ends = torch.as_tensor(ends, dtype=torch.float32, device=device)
    if len(ends) == 0 or depth <= 0:
        return shadow
    origin = torch.as_tensor(origin, dtype=torch.float32, device=device).reshape(1, 3)
    vec = ends - origin
    dist = vec.norm(dim=1)
    keep = dist > 1e-3
    vec, dist = vec[keep], dist[keep]
    dirs = vec / dist[:, None]
    t_near, t_far = ray_aabb(origin.expand_as(dirs), dirs, grid.range_min, grid.range_max)
    t_start = torch.maximum(t_near, dist)
    t_end = torch.minimum(t_far, dist + depth)
    ok = t_end > t_start
    if ok.any():
        _march(origin, dirs[ok], t_start[ok], t_end[ok], grid, step, chunk, shadow)
    return shadow


def voxels_in_boxes(
    boxes: Sequence[Box], ego_from_global: np.ndarray, grid: GridSpec, margin: float
) -> np.ndarray:
    """(X, Y, Z) bool: voxel centres inside any box (boxes given in global)."""
    inside = np.zeros(grid.shape, dtype=bool)
    for box in boxes:
        ego_from_box = ego_from_global @ box.global_from_box
        half = box.size_lwh / 2.0 + margin
        corners = (
            np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
        )
        c = apply_transform(ego_from_box, corners)
        cmin, cmax = grid.world_to_index(c.min(axis=0)), grid.world_to_index(c.max(axis=0))
        shape = np.asarray(grid.shape)
        if np.any(cmax < 0) or np.any(cmin >= shape):
            continue  # box outside the grid
        lo, hi = np.clip(cmin, 0, shape - 1), np.clip(cmax, 0, shape - 1)
        idx = np.stack(
            np.meshgrid(*[np.arange(lo[a], hi[a] + 1) for a in range(3)], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        local = apply_transform(invert_pose(ego_from_box), grid.index_to_world(idx))
        hit = np.all(np.abs(local) <= half, axis=1)
        inside[tuple(idx[hit].T)] = True
    return inside


@dataclass
class TargetGrids:
    state: np.ndarray  # (X, Y, Z) uint8: 0 free, 1 occupied, 255 unknown
    semantics: np.ndarray | None  # (X, Y, Z) uint8 voted class, 255 = none (only with votes)


def target_state(
    frames: Sequence[Frame],
    t: int,
    grid: GridSpec,
    cfg: AccumulationConfig,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """(X, Y, Z) uint8 state grid for ``frames[t]``: 0 free, 1 occupied, 255 unknown."""
    return build_target(frames, t, grid, cfg, device).state


def build_target(
    frames: Sequence[Frame],
    t: int,
    grid: GridSpec,
    cfg: AccumulationConfig,
    device: str | torch.device = "cpu",
    votes: Sequence[np.ndarray] | None = None,
    vote_cfg=None,
) -> TargetGrids:
    """State grid for ``frames[t]`` and, given per-point label ``votes``
    (one (N_f, C) array per frame, see :mod:`minkocc.label_lifting`), the
    voted class of every occupied voxel."""
    target_from_global = invert_pose(frames[t].ego2global)
    points, point_votes = accumulate(frames, t, cfg, votes)
    occupied = voxel_counts(points, grid) >= cfg.min_points
    count_passes = cfg.ghost_passes > 0
    free = torch.zeros(grid.shape, dtype=torch.int32 if count_passes else torch.bool, device=device)
    step = cfg.ray_step_ratio * grid.voxel_size
    movers = frames[t].movable
    shadows = cfg.mover_shadow > 0 and movers is not None and bool(movers.any())
    own_free = None  # voxels the target frame's own rays cross
    for s in _window(len(frames), t, cfg.free_window):
        f = frames[s]
        ends = apply_transform(target_from_global, f.points)
        # One ray per end point at half-voxel resolution is enough.
        q = np.unique(
            np.floor(ends / (grid.voxel_size / 2)).astype(np.int64), axis=0, return_index=True
        )[1]
        origin = apply_transform(target_from_global, f.sensor_origin[None])[0]
        own = s == t and shadows
        cast = raycast_free(
            origin,
            torch.from_numpy(ends[q]).float().to(device),
            grid,
            step,
            cfg.free_stop_margin,
            cfg.chunk_rays,
            out=torch.zeros_like(free) if own else free,
        )
        if own:
            own_free = cast > 0
            free = free + cast if count_passes else free | cast
    passes = free.cpu().numpy()
    free = passes > 0
    in_box = voxels_in_boxes(
        list(frames[t].boxes.values()), target_from_global, grid, cfg.box_margin
    )
    state = np.full(grid.shape, STATE_UNKNOWN, dtype=np.uint8)
    state[free & ~in_box] = STATE_FREE
    state[occupied] = STATE_OCCUPIED
    if shadows:
        f = frames[t]
        ends = apply_transform(target_from_global, f.points[movers])
        ends = ends[
            np.unique(
                np.floor(ends / (grid.voxel_size / 2)).astype(np.int64), axis=0, return_index=True
            )[1]
        ]
        origin = apply_transform(target_from_global, f.sensor_origin[None])[0]
        shadow = raycast_shadow(origin, ends, grid, step, cfg.mover_shadow, cfg.chunk_rays, device)
        if own_free is not None:
            shadow &= ~own_free
        state[shadow.cpu().numpy() & (state == STATE_FREE)] = STATE_UNKNOWN
    if count_passes:
        now = voxel_counts(apply_transform(target_from_global, frames[t].points), grid) > 0
        state[occupied & ~now & (passes >= cfg.ghost_passes)] = STATE_UNKNOWN
    semantics = None
    if point_votes is not None:
        from .label_lifting import VoteConfig, voxel_semantics

        semantics = voxel_semantics(
            points, point_votes, grid, state == STATE_OCCUPIED, vote_cfg or VoteConfig()
        )
    return TargetGrids(state, semantics)
