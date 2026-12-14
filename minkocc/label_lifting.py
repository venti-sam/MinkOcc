"""Lift 2D pseudo-labels into 3D by voting over views (zero-label training).

Occ3D labels its accumulated LiDAR points with nuScenes-lidarseg, i.e. human
point labels. Here those labels are replaced by 2D pseudo-labels voted over
every camera of every keyframe that sees a point:

1. **Own-frame votes.** Each keyframe's points are projected into that
   keyframe's cameras. With semantic dynamics, points whose vote is a movable
   class (car, pedestrian, ...) are *movable*: they are used only in their own
   frame, so moving objects need no 3D boxes and leave no trails. Movable
   points that no other keyframe sees through and several re-observe are
   *parked* (:func:`parked_points`) and go back to the static set, so parked
   vehicles are accumulated from every side.
2. **Scene votes.** Static points of all keyframes (in a common scene frame)
   are projected into every camera of every keyframe (or those within
   ``window`` keyframes of the point's own frame). A point votes from a
   keyframe only where it is visible at that moment, by two tests:

   - *LiDAR range image*: the keyframe's own scan did not return clearly in
     front of the point (in its bin or the bins just above and below). This
     uses the sensor's dense angular sampling, so a moving car occludes the
     road behind it even though its points are not accumulated.
   - *camera z-buffer*: its depth is within a tolerance of the nearest point
     projecting to the same z-buffer cell (the scene's static points plus
     that keyframe's dynamic points), which handles camera parallax.
   - *surfels* (``visibility="surfels"``, the default): the same points as
     oriented discs (:mod:`minkocc.surfels`), so a ray cannot pass between
     sparse points, e.g. on a car beside the ego vehicle that the scan barely
     sampled, to the wall behind it. A keyframe ignores the discs its own scan
     saw through (objects that have left). The own-frame votes of step 1 use
     the keyframe's own points as discs too.
3. **Voxel labels.** A target voxel takes the confidence-weighted majority of
   its points' votes if enough votes agree (:func:`voxel_semantics`).

Dozens of views per point average out much of the per-image noise and the
boundary misalignment of single-view labels. Everything here works on
torch tensors on any device; the build script runs it per scene.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from .constants import IGNORE_LABEL
from .geometry import GridSpec
from .surfels import SurfelConfig, Surfels, make_surfels, render_front
from .taxonomy import OCC3D, Taxonomy


@dataclass
class VoteConfig:
    # The classes a point can vote for (ids 0 .. num_classes - 1; a LiDAR point is
    # never free) and which of them are movable. Defaults: Occ3D's list; use
    # :meth:`for_classes` for the run's own (``classes:`` in the config).
    num_classes: int = OCC3D.num_occupied
    movable: tuple[int, ...] = tuple(int(i) for i in np.flatnonzero(OCC3D.movable_mask()))
    window: int = 0  # keyframes on each side whose cameras vote for a point; 0 = whole scene
    min_depth: float = 1.0  # metres in front of the camera
    max_depth: float = 50.0  # farther points do not vote (small, unreliable masks)
    depth_tol: float = 0.3  # visible if depth <= z-buffer + depth_tol + depth_tol_ratio * depth
    depth_tol_ratio: float = 0.03
    zbuffer_cell: int = 2  # z-buffer cell size in label-map pixels (fills gaps between points)
    # "surfels": the occluding points are also rendered as discs, so rays cannot
    # pass between them; "points": the point z-buffer alone.
    visibility: str = "surfels"
    surfels: SurfelConfig = field(default_factory=SurfelConfig)
    # LiDAR range-image visibility (scene votes): bins of the keyframe's scan.
    range_test: bool = True
    range_el_res: float = 1.4  # degrees (about the nuScenes ring spacing)
    range_az_res: float = 0.4  # degrees
    range_tol: float = 0.5  # occluded if farther than the scan by tol + tol_ratio * range
    range_tol_ratio: float = 0.02
    # Votes from pixels on a label boundary (a different label in the 3x3
    # neighbourhood) are scaled by this: points just behind an object's edge
    # pass the depth test and would otherwise take the object's label.
    edge_weight: float = 0.2
    min_votes: float = 1.0  # summed confidence needed to label a voxel
    min_purity: float = 0.5  # share of the votes the winning class needs
    # Points no camera sees (roofs, far sides) within this many metres of a
    # movable point are movable too, so unseen parts of a moving object are
    # not accumulated as static scene. 0 disables.
    movable_radius: float = 0.6
    # Parked objects: a movable-class point that no other keyframe's scan sees
    # through, and that at least this many other keyframes re-observe, lies on
    # an object that never moves. It is accumulated like static scene, so
    # parked vehicles are seen from every side. 0 keeps every movable point in
    # its own frame.
    parked_min_support: int = 3
    parked_tol: float = 0.5  # metres (+ range_tol_ratio * range) around the point's range

    @classmethod
    def for_classes(cls, classes: Taxonomy, **kwargs) -> VoteConfig:
        return cls(
            num_classes=classes.num_occupied,
            movable=tuple(int(i) for i in np.flatnonzero(classes.movable_mask())),
            **kwargs,
        )

    def __post_init__(self):
        if self.visibility not in ("surfels", "points"):
            raise ValueError(f"visibility must be 'surfels' or 'points', not {self.visibility!r}")

    def movable_mask(self) -> np.ndarray:
        """(num_classes,) bool."""
        mask = np.zeros(self.num_classes, dtype=bool)
        mask[list(self.movable)] = True
        return mask


@dataclass
class CameraView:
    """One camera at one keyframe, at label-map resolution."""

    img_from_scene: (
        torch.Tensor
    )  # (4, 4) scene frame -> [u z, v z, z, 1], pixel centres at integers
    label: torch.Tensor  # (H, W) uint8: a class id, 254 sky, 255 no label
    conf: torch.Tensor  # (H, W) float32 in [0, 1]
    edge: torch.Tensor  # (H, W) bool: a different label in the 3x3 neighbourhood


def label_edges(label: np.ndarray) -> np.ndarray:
    padded = np.pad(label, 1, mode="edge")
    h, w = label.shape
    edge = np.zeros(label.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            edge |= padded[dy : dy + h, dx : dx + w] != label
    return edge


def make_view(img_from_scene, label, conf, device="cpu") -> CameraView:
    label = np.asarray(label)
    return CameraView(
        torch.as_tensor(np.asarray(img_from_scene), dtype=torch.float32, device=device),
        torch.as_tensor(label, dtype=torch.uint8, device=device),
        torch.as_tensor(np.asarray(conf), dtype=torch.float32, device=device),
        torch.as_tensor(label_edges(label), device=device),
    )


def _project(m: torch.Tensor, pts: torch.Tensor):
    p = pts @ m[:3, :3].T + m[:3, 3]
    depth = p[:, 2]
    safe = depth.clamp(min=1e-6)
    return torch.round(p[:, 0] / safe).long(), torch.round(p[:, 1] / safe).long(), depth


def view_votes(
    points: torch.Tensor,
    view: CameraView,
    occluders: torch.Tensor,
    cfg: VoteConfig,
    surfels: Surfels | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Visible points of one view and the label each sees.

    Returns ``(point index, class, confidence)`` for every point that is in
    the image, in range, not occluded (by ``occluders`` or, if given, by
    ``surfels``) and lands on a labelled pixel.
    """
    h, w = view.label.shape
    s = cfg.zbuffer_cell
    hz, wz = math.ceil(h / s), math.ceil(w / s)

    def in_image(u, v, d):
        return (d > cfg.min_depth) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    uo, vo, do = _project(view.img_from_scene, occluders)
    ok = in_image(uo, vo, do)
    zbuf = torch.full((hz * wz,), float("inf"), device=points.device)
    zbuf.scatter_reduce_(0, (vo[ok] // s) * wz + uo[ok] // s, do[ok], reduce="amin")

    u, v, d = _project(view.img_from_scene, points)
    ok = in_image(u, v, d) & (d <= cfg.max_depth)
    idx = torch.nonzero(ok).flatten()
    u, v, d = u[idx], v[idx], d[idx]
    front = zbuf[(v // s) * wz + u // s]
    if surfels is not None and len(surfels):
        discs = render_front(
            surfels, view.img_from_scene, h, w, cfg.surfels, cfg.min_depth, cfg.max_depth
        )
        front = torch.minimum(front, discs[v * w + u])
    visible = d <= front + cfg.depth_tol + cfg.depth_tol_ratio * d
    idx, u, v = idx[visible], u[visible], v[visible]
    label = view.label[v, u].long()
    conf = view.conf[v, u] * torch.where(view.edge[v, u], cfg.edge_weight, 1.0)
    keep = (label < cfg.num_classes) & (conf > 0)
    return idx[keep], label[keep], conf[keep]


@dataclass
class RangeImage:
    """Nearest LiDAR return per (elevation, azimuth) bin of one keyframe's scan."""

    origin: torch.Tensor  # (3,) sensor position, scene frame
    ranges: torch.Tensor  # (n_el, n_az), inf where the bin has no return
    el_min: float  # degrees, lower edge of bin 0


_EL_MIN, _EL_MAX = -45.0, 30.0


def _bins(pts: torch.Tensor, origin: torch.Tensor, cfg: VoteConfig):
    d = pts - origin
    r = d.norm(dim=1).clamp(min=1e-6)
    el = torch.rad2deg(torch.asin((d[:, 2] / r).clamp(-1, 1)))
    az = torch.rad2deg(torch.atan2(d[:, 1], d[:, 0])) + 180.0
    n_az = int(math.ceil(360.0 / cfg.range_az_res))
    ei = torch.floor((el - _EL_MIN) / cfg.range_el_res).long()
    ai = torch.floor(az / cfg.range_az_res).long().clamp(0, n_az - 1)
    return r, ei, ai, n_az


def make_range_image(points: torch.Tensor, origin, cfg: VoteConfig) -> RangeImage:
    origin = torch.as_tensor(origin, dtype=torch.float32, device=points.device)
    n_el = int(math.ceil((_EL_MAX - _EL_MIN) / cfg.range_el_res))
    r, ei, ai, n_az = _bins(points, origin, cfg)
    ok = (ei >= 0) & (ei < n_el)
    ranges = torch.full((n_el * n_az,), float("inf"), device=points.device)
    ranges.scatter_reduce_(0, ei[ok] * n_az + ai[ok], r[ok], reduce="amin")
    return RangeImage(origin, ranges.view(n_el, n_az), _EL_MIN)


def range_visible(ri: RangeImage, pts: torch.Tensor, cfg: VoteConfig) -> torch.Tensor:
    """(N,) bool: the scan has no return clearly in front of the point.

    Occluded only if the point is farther than the nearest return in its bin
    *and* in the bins just above and below (ground seen at grazing angles
    falls between rings; a real occluder covers neighbouring rings too).
    """
    n_el, n_az = ri.ranges.shape
    r, ei, ai, _ = _bins(pts, ri.origin, cfg)
    inside = (ei >= 0) & (ei < n_el)
    reach = torch.full_like(r, float("inf"))
    e = ei[inside]
    a = ai[inside]
    stack = [ri.ranges[(e + k).clamp(0, n_el - 1), a] for k in (-1, 0, 1)]
    reach[inside] = torch.stack(stack).amax(dim=0)
    return r <= reach + cfg.range_tol + cfg.range_tol_ratio * r


def seen_through(ri: RangeImage, pts: torch.Tensor, cfg: VoteConfig) -> torch.Tensor:
    """(N,) bool: the scan's beams passed clearly beyond the point, in its bin and
    in the bins just above and below (so the place was empty at that moment)."""
    n_el, _ = ri.ranges.shape
    r, ei, ai, _ = _bins(pts, ri.origin, cfg)
    inside = (ei >= 0) & (ei < n_el)
    out = torch.zeros(len(pts), dtype=torch.bool, device=pts.device)
    e, a, rr = ei[inside], ai[inside], r[inside]
    reach = torch.stack([ri.ranges[(e + k).clamp(0, n_el - 1), a] for k in (-1, 0, 1)])
    tol = cfg.range_tol + cfg.range_tol_ratio * rr
    out[inside] = torch.isfinite(ri.ranges[e, a]) & (reach.amin(dim=0) > rr + tol)
    return out


def _add_votes(hist: torch.Tensor, idx, label, conf) -> None:
    hist.index_put_((idx, label), conf, accumulate=True)


def own_frame_votes(
    points: torch.Tensor,
    views: Sequence[CameraView | None],
    cfg: VoteConfig,
    surfels: Surfels | None = None,
) -> torch.Tensor:
    """(N, num_classes) votes for one keyframe's points from that keyframe's cameras
    (occluded by the points themselves and, if given, by ``surfels``)."""
    hist = torch.zeros(len(points), cfg.num_classes, device=points.device)
    for view in views:
        if view is not None:
            _add_votes(hist, *view_votes(points, view, points, cfg, surfels))
    return hist


def scene_votes(
    points: torch.Tensor,
    source_frame: torch.Tensor,
    views: Sequence[Sequence[CameraView | None]],
    dynamic_points: Sequence[torch.Tensor],
    cfg: VoteConfig,
    range_images: Sequence[RangeImage] | None = None,
    surfels: Callable[[int], Surfels] | None = None,
) -> torch.Tensor:
    """(M, num_classes) votes for the static points of a scene from every keyframe's cameras.

    Args:
        points: (M, 3) static points of all keyframes, scene frame.
        source_frame: (M,) keyframe each point came from (for ``cfg.window``).
        views: per keyframe, its camera views (None where labels are missing).
        dynamic_points: per keyframe, its dynamic points (scene frame), which
            occlude at that keyframe only.
        range_images: per keyframe, its LiDAR range image (``cfg.range_test``).
        surfels: keyframe index -> the discs that occlude at that keyframe
            (``cfg.visibility == "surfels"``).
    """
    hist = torch.zeros(len(points), cfg.num_classes, device=points.device)
    all_idx = torch.arange(len(points), device=points.device)
    for f, frame_views in enumerate(views):
        if all(v is None for v in frame_views):
            continue
        if cfg.window > 0:
            sel = all_idx[(source_frame - f).abs() <= cfg.window]
        else:
            sel = all_idx
        if range_images is not None:
            sel = sel[range_visible(range_images[f], points[sel], cfg)]
        pts = points[sel]
        occluders = torch.cat([pts, dynamic_points[f]])
        discs = surfels(f) if surfels is not None else None
        for view in frame_views:
            if view is not None:
                idx, label, conf = view_votes(pts, view, occluders, cfg, discs)
                _add_votes(hist, sel[idx], label, conf)
    return hist


def movable_points(votes: torch.Tensor | np.ndarray, cfg: VoteConfig) -> np.ndarray:
    """(N,) bool: points whose winning vote is a movable class."""
    votes = torch.as_tensor(votes)
    best = votes.argmax(dim=1).cpu().numpy()
    has = (votes.sum(dim=1) > 0).cpu().numpy()
    return cfg.movable_mask()[best] & has


def spread_movable(
    points: np.ndarray, movable: np.ndarray, voted: np.ndarray, radius: float
) -> np.ndarray:
    """Mark unvoted points within about ``radius`` of a movable point as movable."""
    if radius <= 0 or not movable.any():
        return movable
    cells = np.floor(np.asarray(points) / radius).astype(np.int64)

    def keys(c):
        c = c + (1 << 20)
        return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]

    offsets = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    near = np.unique(keys((cells[movable][:, None, :] + offsets[None]).reshape(-1, 3)))
    out = movable.copy()
    candidates = ~voted & ~movable
    out[candidates] = np.isin(keys(cells[candidates]), near)
    return out


def parked_points(
    points: Sequence[torch.Tensor],
    movable: Sequence[np.ndarray],
    range_images: Sequence[RangeImage],
    cfg: VoteConfig,
) -> list[np.ndarray]:
    """Per keyframe, (N_f,) bool: its movable points that lie on a parked object.

    Every movable point is compared with every *other* keyframe's scan, in the
    direction of the point from that scan's sensor:

    * a return near the point's range *supports* it: the surface is still there;
    * nearest returns clearly behind it mean the beam went *through* the place
      (the object has moved on, or had not arrived yet);
    * a return clearly in front says nothing (the place is occluded).

    A point is parked if it is never seen through and is supported by at least
    ``cfg.parked_min_support`` other keyframes. An object that stops and later
    drives off is seen through afterwards, so it stays dynamic in every frame.
    """
    device = points[0].device if len(points) else "cpu"
    masks = [torch.as_tensor(m, dtype=torch.bool, device=device) for m in movable]
    pts = torch.cat([p[m] for p, m in zip(points, masks)]) if masks else torch.zeros(0, 3)
    out = [np.zeros(len(m), dtype=bool) for m in masks]
    if cfg.parked_min_support <= 0 or len(pts) == 0:
        return out
    source = torch.cat([torch.full((int(m.sum()),), k, device=device) for k, m in enumerate(masks)])
    support = torch.zeros(len(pts), dtype=torch.long, device=device)
    through = torch.zeros(len(pts), dtype=torch.bool, device=device)
    for k, ri in enumerate(range_images):
        n_el, _ = ri.ranges.shape
        r, ei, ai, _ = _bins(pts, ri.origin, cfg)
        ok = (ei >= 0) & (ei < n_el) & (source != k)
        e, a, rr = ei[ok], ai[ok], r[ok]
        tol = cfg.parked_tol + cfg.range_tol_ratio * rr
        own = ri.ranges[e, a]
        near = (own - rr).abs() <= tol
        # Seen through only if the bins above and below agree (the scan is
        # sparse in elevation, and an object's edge is not a hole).
        reach = torch.stack([ri.ranges[(e + j).clamp(0, n_el - 1), a] for j in (-1, 0, 1)])
        beyond = torch.isfinite(own) & (reach.amin(dim=0) > rr + tol)
        idx = torch.nonzero(ok)[:, 0]
        support[idx] += near.long()
        through[idx] |= beyond & ~near
    parked = (~through & (support >= cfg.parked_min_support)).cpu().numpy()
    start = 0
    for o, m in zip(out, masks):
        n = int(m.sum())
        o[m.cpu().numpy()] = parked[start : start + n]
        start += n
    return out


def voxel_semantics(
    points: np.ndarray,
    votes: np.ndarray,
    grid: GridSpec,
    occupied: np.ndarray,
    cfg: VoteConfig,
) -> np.ndarray:
    """(X, Y, Z) uint8: winning class of each occupied voxel's point votes, 255 if unsure."""
    sem = np.full(grid.shape, IGNORE_LABEL, dtype=np.uint8)
    votes = np.asarray(votes, dtype=np.float64)
    ijk = grid.world_to_index(points)
    ok = grid.in_bounds(ijk) & (votes.sum(axis=1) > 0)
    if not ok.any():
        return sem
    flat = np.ravel_multi_index(ijk[ok].T, grid.shape)
    uniq, inverse = np.unique(flat, return_inverse=True)
    acc = np.stack(
        [
            np.bincount(inverse, weights=votes[ok, c], minlength=len(uniq))
            for c in range(votes.shape[1])
        ],
        axis=1,
    )
    total = acc.sum(axis=1)
    best = acc.argmax(axis=1)
    purity = acc.max(axis=1) / np.maximum(total, 1e-12)
    good = (total >= cfg.min_votes) & (purity >= cfg.min_purity)
    sem.reshape(-1)[uniq[good]] = best[good]
    sem[~occupied] = IGNORE_LABEL
    return sem


def lift_scene(
    frames,
    views: Sequence[Sequence[CameraView | None]],
    cfg: VoteConfig,
    semantic_dynamics: bool,
    origin: np.ndarray,
    device="cpu",
) -> list[np.ndarray]:
    """Per-point votes for every keyframe of a scene (see the module docstring).

    Args:
        frames: :class:`minkocc.lidar_accumulation.Frame` list (global frame).
            With ``semantic_dynamics``, each frame's ``movable`` is set here.
        views: per keyframe, its camera views in the scene frame.
        origin: (3,) global position of the scene frame's origin (keeps float32
            coordinates small).

    Returns one (N_f, num_classes) float32 vote array per keyframe, aligned with
    ``Frame.points``: dynamic points keep their own-frame votes, static points
    get the scene votes.
    """
    origin = np.asarray(origin, dtype=np.float64)

    def to_scene(p):
        return torch.as_tensor(p - origin, dtype=torch.float32, device=device)

    pts = [to_scene(f.points) for f in frames]
    use_surfels = cfg.visibility == "surfels"
    drop_seen = use_surfels and cfg.surfels.drop_seen_through
    own = [
        own_frame_votes(p, v, cfg, make_surfels(p, cfg.surfels) if use_surfels else None)
        for p, v in zip(pts, views)
    ]
    ranges = None
    if cfg.range_test or drop_seen or (semantic_dynamics and cfg.parked_min_support > 0):
        ranges = [make_range_image(p, f.sensor_origin - origin, cfg) for p, f in zip(pts, frames)]
    if semantic_dynamics:
        for f, h in zip(frames, own):
            voted = (h.sum(dim=1) > 0).cpu().numpy()
            f.movable = spread_movable(f.points, movable_points(h, cfg), voted, cfg.movable_radius)
        if cfg.parked_min_support > 0:
            parked = parked_points(pts, [f.movable for f in frames], ranges, cfg)
            for f, p in zip(frames, parked):
                f.parked = p
                f.movable = f.movable & ~p
    dynamic = [torch.as_tensor(f.dynamic_mask(), device=device) for f in frames]
    static_pts = torch.cat([p[~d] for p, d in zip(pts, dynamic)])
    source = torch.cat(
        [torch.full((int((~d).sum()),), k, device=device) for k, d in enumerate(dynamic)]
    )
    dynamic_pts = [p[d] for p, d in zip(pts, dynamic)]
    surfels = None
    if use_surfels:
        static_surfels = make_surfels(static_pts, cfg.surfels)

        def surfels(f: int) -> Surfels:
            """Keyframe f: the static discs its scan did not see through, and its own movers."""
            s = static_surfels
            if drop_seen:
                s = s.select(~seen_through(ranges[f], s.centre, cfg))
            return Surfels.cat([s, make_surfels(dynamic_pts[f], cfg.surfels)])

    scene = scene_votes(
        static_pts,
        source,
        views,
        dynamic_pts,
        cfg,
        ranges if cfg.range_test else None,
        surfels,
    )
    out, start = [], 0
    for h, d in zip(own, dynamic):
        h = h.clone()
        n = int((~d).sum())
        h[~d] = scene[start : start + n]
        start += n
        out.append(h.cpu().numpy().astype(np.float32))
    return out


def frame_views(info: dict, cfg, origin: np.ndarray, device="cpu") -> list[CameraView | None]:
    """Camera views of one keyframe (info record) in the scene frame at ``origin``.

    Pseudo-labels are read with ``data.sup2d_template`` / ``sup2d_label_space``
    at ``data.sup2d_downsample``; cameras without a label file give None.
    """
    from .data.dataset import sup2d_path, sup2d_shape
    from .data.supervision2d import load_label_map
    from .geometry import intrinsics_to_4x4, invert_pose, make_pose, scale_intrinsics

    dcfg = cfg.data
    hw = sup2d_shape(dcfg)
    global_from_lidar = np.asarray(info["ego2global"]) @ np.asarray(info["lidar2ego"])
    global_from_scene = make_pose(np.eye(3), np.asarray(origin, dtype=np.float64))
    views: list[CameraView | None] = []
    for cam in dcfg.cameras:
        loaded = load_label_map(
            sup2d_path(dcfg, info, cam), dcfg.sup2d_label_space, hw, cfg.classes
        )
        if loaded is None:
            views.append(None)
            continue
        cinfo = info["cams"][cam]
        k = scale_intrinsics(
            np.asarray(cinfo["intrinsics"], dtype=np.float64), dcfg.sup2d_downsample
        )
        cam_from_global = invert_pose(global_from_lidar @ np.asarray(cinfo["lidar_from_cam"]))
        views.append(
            make_view(intrinsics_to_4x4(k) @ cam_from_global @ global_from_scene, *loaded, device)
        )
    return views
