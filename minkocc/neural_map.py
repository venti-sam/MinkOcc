"""A 3D neural map: fuse single-frame predictions over time, outside the network.

After the neural map of AME-2 (arXiv 2601.08485, Sec. V). There, a small
network turns each depth frame into a local elevation grid with a variance
per cell, and a probabilistic winner-take-all rule fuses those grids into a
world-aligned map. The network is single-frame and has no memory: memory is
the map. Here the cells are voxels and hold a class instead of a height.

Observation
    One frame says at most one thing about each voxel of its ego grid, with a
    variance (:func:`frame_observation`). Voxels the network kept carry its
    class and a variance from the confidence head, ``1 - P(class is right)``,
    or, with ``variance="class_prob"``, from the highest class probability.
    Voxels a LiDAR ray of the frame crossed, and that the network did not
    call occupied, are *free* with a fixed variance. That variance is large
    on purpose: a ray can cross a voxel and still graze a surface inside it
    (the ground, mostly), so a ray clears what one frame guessed but not what
    several frames agreed on. Every other voxel is not observed: a frame says
    nothing about space it neither saw through nor predicted.

Map
    A world-aligned array of (label, variance) around the ego vehicle
    (:class:`NeuralMap`). It follows the vehicle in whole cells, so stored
    cells are moved but never resampled.

Fusion
    Probabilistic winner-take-all (AME-2 eqs. 6-8, :func:`pwta`). With stored
    variance ``P`` and observed variance ``R``::

        R_eff = max(R, tau_min * P)                         (6)
        ignore the observation unless
            R_eff < valid_ratio * P  or  R_eff < valid_abs_var
        p_win = (1 / R_eff) / (1 / R_eff + 1 / P)           (7)
        the observation replaces the stored cell if u < p_win, u ~ U(0, 1)   (8)

    and the cell then stores ``R_eff``. Nothing is averaged, so a class never
    blurs into its neighbour; ``tau_min`` makes confidence build up over
    several frames instead of at once. One difference from AME-2: a cell
    holding nothing always takes the observation, because a 2 Hz keyframe
    sees a voxel far fewer times than a 50 Hz depth camera sees a cell.

    The decision is taken in the frame's ego grid and only winning
    observations are written to the map. The fused prediction of a frame is
    therefore its own prediction wherever that won, exactly, and the stored
    map (resampled once, nearest cell) everywhere else.

Ageing
    Variance grows with time, at a rate per kind of voxel. Movable classes
    and free space are forgotten once they reach ``init_var``: a car that
    drove away must not stay in the map, and neither must the free space a
    car has since driven into. Static classes are kept.

Three states
    A fused voxel is occupied (a class), free, or *unknown*. The Occ3D
    metrics have no third state, so unknown counts as free there, but the
    mask is returned for anything that plans through the grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import VARIANCE_SOURCES, NeuralMapConfig
from .constants import IGNORE_LABEL
from .geometry import GridSpec
from .lidar_accumulation import raycast_free
from .taxonomy import Taxonomy

UNKNOWN = IGNORE_LABEL  # label of a voxel nothing is known about


@dataclass
class Observation:
    """What one frame says about each voxel of its ego grid."""

    label: torch.Tensor  # (X, Y, Z) uint8: a class, free, or UNKNOWN (not observed)
    var: torch.Tensor  # (X, Y, Z) float32; ``init_var`` where not observed


def frame_observation(
    out,
    index: int,
    grid: GridSpec,
    cfg: NeuralMapConfig,
    points: torch.Tensor | None = None,
    origin: torch.Tensor | None = None,
    variance: str = "confidence",
) -> Observation:
    """The observation of sample ``index`` of a model output.

    Args:
        out: :class:`minkocc.models.OccOutput` (its last class is free).
        variance: where the variance of a kept voxel comes from, ``1 - p``:
            ``"confidence"``, p from the confidence head (the class
            probability if the model has none); ``"class_prob"``, p the
            highest class probability.
        points: (P, 3+) LiDAR points of the frame in the grid frame; a fifth
            column is the time lag of extra sweeps, which are not ray-cast
            (their rays did not start at ``origin``).
        origin: (3,) LiDAR position in the grid frame. Without points and
            origin, free space is observed only where the network says so.
    """
    if variance not in VARIANCE_SOURCES:
        raise ValueError(f"variance must be one of {VARIANCE_SOURCES}, got {variance!r}")
    device = out.logits.device
    free_label = out.logits.shape[1] - 1
    label = torch.full(grid.shape, UNKNOWN, dtype=torch.uint8, device=device)
    var = torch.full(grid.shape, cfg.init_var, dtype=torch.float32, device=device)
    c = out.coords
    size = torch.tensor(grid.shape, device=device)
    sel = (c[:, 0] == index) & ((c[:, 1:] >= 0) & (c[:, 1:] < size)).all(dim=1)
    i, j, k = c[sel, 1:].unbind(dim=1)
    logits = out.logits[sel].float()
    cls = logits.argmax(dim=1)
    if variance == "confidence" and out.conf_logits is not None:
        right = out.conf_logits[sel].float().sigmoid()
    else:  # the class probability, which is less calibrated (it is not trained to be right)
        right = logits.softmax(dim=1).amax(dim=1)
    v = (cfg.init_var * (1.0 - right)).clamp(cfg.min_var, cfg.init_var)

    free = cls == free_label
    label[i[free], j[free], k[free]] = free_label
    var[i[free], j[free], k[free]] = v[free]
    if points is not None and origin is not None and len(points):
        pts = points[points[:, 4] == 0] if points.shape[1] > 4 else points
        seen = raycast_free(
            origin.to(device),
            pts[:, :3].to(device),
            grid,
            cfg.ray_step_ratio * grid.voxel_size,
            cfg.free_stop_margin,
        )
        hit = grid.world_to_index(pts[:, :3].to(device))
        hit = hit[grid.in_bounds(hit)]
        seen[hit[:, 0], hit[:, 1], hit[:, 2]] = False  # a return inside: not empty
        label[seen] = free_label
        var[seen] = var[seen].clamp(max=cfg.free_var)
    occ = ~free  # the network's occupied voxels win over a ray through the same voxel
    label[i[occ], j[occ], k[occ]] = cls[occ].to(torch.uint8)
    var[i[occ], j[occ], k[occ]] = v[occ]
    return Observation(label, var)


def pwta(
    prior_label: torch.Tensor,
    prior_var: torch.Tensor,
    obs_label: torch.Tensor,
    obs_var: torch.Tensor,
    cfg: NeuralMapConfig,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Probabilistic winner-take-all (see the module docstring).

    Returns ``(take, var)``: which voxels take the observation, and the
    variance they then store.
    """
    observed = obs_label != UNKNOWN
    known = prior_label != UNKNOWN
    r_eff = torch.maximum(obs_var, cfg.tau_min * prior_var)
    valid = (r_eff < cfg.valid_ratio * prior_var) | (r_eff < cfg.valid_abs_var)
    if cfg.stochastic:
        p_win = prior_var / (prior_var + r_eff)  # = (1 / R_eff) / (1 / R_eff + 1 / P)
        win = torch.rand(p_win.shape, generator=generator, device=p_win.device) < p_win
    else:
        win = r_eff < prior_var  # p_win > 1/2
    return observed & (~known | (valid & win)), r_eff


def _cells(shape, device) -> torch.Tensor:
    """(N, 3) integer indices of every cell of an array of this shape, C order."""
    axes = [torch.arange(n, device=device) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def _flatten(ijk: torch.Tensor, shape) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat C-order index of (N, 3) indices (clamped), and whether each is inside."""
    size = torch.tensor(shape, device=ijk.device)
    inside = ((ijk >= 0) & (ijk < size)).all(dim=1)
    ijk = torch.minimum(ijk.clamp(min=0), size - 1)
    return (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2], inside


class NeuralMap:
    """World-aligned (label, variance) map around the ego vehicle.

    The map covers the ego grid at any heading (its diagonal) plus a margin,
    at the grid's voxel size: 288 x 288 x 24 cells for the Occ3D grid. Cell
    ``(i, j, k)`` covers ``offset + (origin + [i, j, k] + [0, 1)) * voxel_size``
    in the global frame. ``origin`` is an integer that follows the vehicle.
    ``offset`` puts the cells on the voxels of the first frame, so each voxel
    centre falls in the middle of a cell and not on a boundary: a vehicle
    that does not turn is stored exactly, and so is the height axis of one
    that does (the Occ3D voxel centres are at multiples of the voxel size in
    height, which would otherwise be cell boundaries).
    """

    def __init__(self, grid: GridSpec, cfg: NeuralMapConfig, device="cpu", *, classes: Taxonomy):
        self.grid, self.cfg, self.device = grid, cfg, torch.device(device)
        self.free_label = classes.free_label
        nx, ny, nz = grid.shape
        half = math.ceil(0.5 * math.hypot(nx, ny)) + cfg.margin_xy
        self.shape = (2 * half, 2 * half, nz + 2 * cfg.margin_z)
        v = grid.voxel_size
        lo = torch.tensor(grid.range_min, dtype=torch.float64, device=self.device)
        # Grid frame: centre of the grid's footprint, on its lowest face.
        self._anchor = lo + torch.tensor(
            [nx * v / 2, ny * v / 2, 0.0], dtype=torch.float64, device=self.device
        )
        self._anchor_cell = torch.tensor([half, half, cfg.margin_z], device=self.device)
        self._grid_centres = (_cells(grid.shape, self.device).double() + 0.5) * v + lo
        self._map_cells = _cells(self.shape, self.device)
        movable = torch.zeros(256, dtype=torch.bool)
        movable[[classes.index(c) for c in classes.movable]] = True
        self._movable = movable.to(self.device)
        self.generator = torch.Generator(device=self.device)
        self.reset()

    def reset(self) -> None:
        """Forget everything (start of a scene)."""
        self.label = torch.full(self.shape, UNKNOWN, dtype=torch.uint8, device=self.device)
        self.var = torch.full(
            self.shape, self.cfg.init_var, dtype=torch.float32, device=self.device
        )
        self.origin: torch.Tensor | None = None  # (3,) global cell index of map cell (0, 0, 0)
        self.offset: torch.Tensor | None = None  # (3,) metres, in [0, voxel_size)
        self.time: float | None = None
        self.generator.manual_seed(self.cfg.seed)

    # ------------------------------------------------------------- geometry
    def _pose(self, global_from_grid) -> torch.Tensor:
        return torch.as_tensor(global_from_grid, dtype=torch.float64, device=self.device)

    def _recentre(self, pose: torch.Tensor) -> None:
        """Move the map so the ego grid is in its middle, by whole cells."""
        v = self.grid.voxel_size
        if self.offset is None:
            corner = pose[:3, :3] @ self._grid_centres[0] + pose[:3, 3] - 0.5 * v
            self.offset = corner - torch.floor(corner / v) * v
        anchor = pose[:3, :3] @ self._anchor + pose[:3, 3]
        origin = torch.round((anchor - self.offset) / v).long() - self._anchor_cell
        if self.origin is None:
            self.origin = origin
            return
        shift = (origin - self.origin).tolist()
        self.origin = origin
        if not any(shift):
            return
        label = torch.full_like(self.label, UNKNOWN)
        var = torch.full_like(self.var, self.cfg.init_var)
        # new[i] = old[i + shift], where both exist
        new = tuple(slice(max(0, -s), min(n, n - s)) for s, n in zip(shift, self.shape))
        if all(sl.stop > sl.start for sl in new):
            old = tuple(slice(sl.start + s, sl.stop + s) for sl, s in zip(new, shift))
            label[new] = self.label[old]
            var[new] = self.var[old]
        self.label, self.var = label, var

    def _grid_in_map(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For each ego voxel: flat index of the map cell holding its centre, and
        whether that is inside the map."""
        world = self._grid_centres @ pose[:3, :3].T + pose[:3, 3]
        cell = torch.floor((world - self.offset) / self.grid.voxel_size).long() - self.origin
        return _flatten(cell, self.shape)

    def _map_in_grid(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For each map cell: flat index of the ego voxel holding its centre, and
        whether that is inside the grid."""
        v = self.grid.voxel_size
        world = ((self._map_cells + self.origin).double() + 0.5) * v + self.offset
        inv = torch.linalg.inv(pose)
        local = world @ inv[:3, :3].T + inv[:3, 3]
        lo = torch.tensor(self.grid.range_min, dtype=torch.float64, device=self.device)
        return _flatten(torch.floor((local - lo) / v).long(), self.grid.shape)

    # ------------------------------------------------------------------ API
    def read(self, global_from_grid) -> tuple[torch.Tensor, torch.Tensor]:
        """The map seen from a pose: (X, Y, Z) uint8 labels and float32 variances
        of the ego grid there. Voxels the map holds nothing for are UNKNOWN."""
        if self.origin is None:
            return (
                torch.full(self.grid.shape, UNKNOWN, dtype=torch.uint8, device=self.device),
                torch.full(self.grid.shape, self.cfg.init_var, device=self.device),
            )
        flat, inside = self._grid_in_map(self._pose(global_from_grid))
        label = torch.where(inside, self.label.view(-1)[flat], UNKNOWN).to(torch.uint8)
        var = torch.where(inside, self.var.view(-1)[flat], self.cfg.init_var)
        return label.view(self.grid.shape), var.view(self.grid.shape)

    def age(self, seconds: float) -> None:
        """Let ``seconds`` pass: grow the variances and forget what is stale."""
        if seconds <= 0:
            return
        cfg = self.cfg
        free = self.label == self.free_label
        movable = self._movable[self.label.long()]
        growth = torch.full_like(self.var, cfg.static_growth)
        growth[free] = cfg.free_growth
        growth[movable] = cfg.movable_growth
        known = self.label != UNKNOWN
        self.var = torch.where(
            known, (self.var + growth * seconds).clamp(max=cfg.init_var), self.var
        )
        self.label[(free | movable) & (self.var >= cfg.init_var)] = UNKNOWN

    @torch.no_grad()
    def update(
        self, obs: Observation, global_from_grid, time: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse one frame into the map.

        Args:
            obs: the frame's observation, in its ego grid.
            global_from_grid: 4x4 pose of that grid.
            time: seconds; the time since the previous update ages the map.

        Returns the fused (label, variance) of the frame's ego grid: the
        observation where it won, the stored map elsewhere.
        """
        pose = self._pose(global_from_grid)
        if time is not None:
            if self.time is not None:
                self.age(time - self.time)
            self.time = time
        self._recentre(pose)
        prior_label, prior_var = self.read(pose)
        take, taken_var = pwta(prior_label, prior_var, obs.label, obs.var, self.cfg, self.generator)
        label = torch.where(take, obs.label, prior_label)
        var = torch.where(take, taken_var, prior_var)
        flat, inside = self._map_in_grid(pose)
        write = inside & take.view(-1)[flat]
        source = flat[write]
        self.label.view(-1)[write] = obs.label.view(-1)[source]
        self.var.view(-1)[write] = taken_var.view(-1)[source]
        return label, var


class SequenceFusion:
    """Runs a :class:`NeuralMap` over frames in time order, afresh for each scene."""

    def __init__(
        self,
        grid: GridSpec,
        cfg: NeuralMapConfig,
        device="cpu",
        variance: str = "confidence",
        *,
        classes: Taxonomy,
    ):
        self.grid, self.cfg, self.variance = grid, cfg, variance
        self.free_label = classes.free_label
        self.map = NeuralMap(grid, cfg, device, classes=classes)
        self.scene: str | None = None

    @torch.no_grad()
    def step(self, out, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse a batch, sample by sample in order.

        Returns (B, X, Y, Z) uint8 fused labels, with unknown voxels set to
        free, and the (B, X, Y, Z) bool mask of those unknown voxels.
        """
        labels, unknown = [], []
        for b in range(out.batch_size):
            scene, time = batch["scene"][b], float(batch["timestamp"][b])
            new_scene = scene != self.scene
            if new_scene or (self.map.time is not None and time < self.map.time):
                self.map.reset()
            self.scene = scene
            obs = frame_observation(
                out,
                b,
                self.grid,
                self.cfg,
                batch["points"][b],
                batch["lidar_origin"][b],
                self.variance,
            )
            label, _ = self.map.update(obs, batch["global_from_grid"][b], time)
            unknown.append(label == UNKNOWN)
            labels.append(torch.where(unknown[-1], self.free_label, label).to(torch.uint8))
        return torch.stack(labels), torch.stack(unknown)
