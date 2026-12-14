"""Surfels: accumulated LiDAR points as small oriented discs, for camera visibility.

Points alone leave holes: between laser rings, and on objects close to the
sensor or below its roofline, which a scan barely samples. A camera ray through
a hole reaches the points behind it, and they take the label of whatever the
camera sees in front (the wall behind a parked car is voted "car"). Rendered as
discs, the points close those holes for every class alike:

* a disc lies in the plane fitted to its neighbourhood, so a road or a wall does
  not hide itself; where no plane fits (branches, poles, few points) it faces
  the camera;
* its radius grows as the neighbourhood thins out, so sparse surfaces stay closed;
* a point lying on a disc counts as in front of it within the disc's thickness,
  scaled by how obliquely the ray meets the disc (a slope-scaled depth bias, as
  in shadow mapping), so a surface seen at a grazing angle stays visible.

Surfels as rendering primitives: Pfister et al., SIGGRAPH 2000. Everything here
works on torch tensors on any device.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class SurfelConfig:
    voxel: float = 0.15  # metres: points are first averaged per voxel of this size
    cell: float = 0.3  # metres: a disc's neighbourhood is the 3 x 3 x 3 cells around it
    min_points: int = 4  # averaged points the neighbourhood needs to fit a plane
    planarity: float = 0.25  # a plane if the smallest variance < this x the middle one
    # radius = radius_scale x the radius of one point's share of the neighbourhood's
    # area (3 cells squared), clamped: sparse neighbourhoods get wider discs.
    radius_scale: float = 1.5
    min_radius: float = 0.12
    max_radius: float = 0.5
    # Depth bias of a plane disc: (2 x thickness + bias) along the ray, so at most
    # max_bias metres; discs facing the camera get none.
    bias: float = 0.05
    max_bias: float = 4.0
    drop_seen_through: bool = True  # a keyframe ignores the discs its own scan saw through
    chunk: int = 4_000_000  # candidate pixels per batch when rendering (memory)


@dataclass
class Surfels:
    centre: torch.Tensor  # (S, 3)
    normal: torch.Tensor  # (S, 3) unit; zero where no plane fits (the disc faces the camera)
    radius: torch.Tensor  # (S,)
    thickness: torch.Tensor  # (S,) standard deviation of the neighbourhood along the normal

    def __len__(self) -> int:
        return len(self.centre)

    def select(self, mask: torch.Tensor) -> Surfels:
        return Surfels(
            self.centre[mask], self.normal[mask], self.radius[mask], self.thickness[mask]
        )

    @staticmethod
    def cat(parts: Sequence[Surfels]) -> Surfels:
        return Surfels(*(torch.cat([getattr(p, k) for p in parts]) for k in _FIELDS))


_FIELDS = ("centre", "normal", "radius", "thickness")


def _keys(cells: torch.Tensor) -> torch.Tensor:
    """One int64 per integer cell (each coordinate within +-2^20)."""
    c = cells + (1 << 20)
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def make_surfels(points: torch.Tensor, cfg: SurfelConfig) -> Surfels:
    """One disc per occupied ``cfg.voxel`` voxel of ``points`` (N, 3).

    The disc sits at the mean of the voxel's points. Its plane, thickness and
    radius come from the averaged points of the 3 x 3 x 3 ``cfg.cell`` cells
    around it (principal components, in float64).
    """
    dev = points.device
    if len(points) == 0:
        empty = torch.zeros((0, 3), device=dev)
        return Surfels(empty, empty, torch.zeros(0, device=dev), torch.zeros(0, device=dev))
    _, inv = torch.unique(_keys(torch.floor(points / cfg.voxel).long()), return_inverse=True)
    count = torch.bincount(inv).double()
    centre = torch.zeros((len(count), 3), dtype=torch.float64, device=dev)
    centre = centre.index_add_(0, inv, points.double()) / count[:, None]

    # Moments per cell, then summed over each disc's 27 neighbouring cells.
    cell = torch.floor(centre / cfg.cell).long()
    cells, cinv = torch.unique(_keys(cell), return_inverse=True)
    c_n = torch.bincount(cinv, minlength=len(cells)).double()
    c_s1 = torch.zeros((len(cells), 3), dtype=torch.float64, device=dev).index_add_(0, cinv, centre)
    outer = (centre[:, :, None] * centre[:, None, :]).reshape(-1, 9)
    c_s2 = torch.zeros((len(cells), 9), dtype=torch.float64, device=dev).index_add_(0, cinv, outer)
    n = torch.zeros(len(centre), dtype=torch.float64, device=dev)
    s1 = torch.zeros_like(centre)
    s2 = torch.zeros((len(centre), 9), dtype=torch.float64, device=dev)
    offsets = torch.stack(
        torch.meshgrid(*[torch.arange(-1, 2, device=dev)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)
    for o in offsets:
        key = _keys(cell + o)
        pos = torch.searchsorted(cells, key).clamp(max=len(cells) - 1)
        hit = cells[pos] == key
        n += torch.where(hit, c_n[pos], 0.0)
        s1 += torch.where(hit[:, None], c_s1[pos], 0.0)
        s2 += torch.where(hit[:, None], c_s2[pos], 0.0)
    mean = s1 / n[:, None]
    cov = s2.view(-1, 3, 3) / n[:, None, None] - mean[:, :, None] * mean[:, None, :]
    evals = torch.empty((len(cov), 3), dtype=cov.dtype, device=dev)
    evecs = torch.empty_like(cov)
    for i in range(0, len(cov), 200_000):  # batched eigh needs a large workspace: keep it small
        evals[i : i + 200_000], evecs[i : i + 200_000] = torch.linalg.eigh(cov[i : i + 200_000])
    planar = (n >= cfg.min_points) & (evals[:, 0] < cfg.planarity * evals[:, 1])
    normal = torch.where(planar[:, None], evecs[:, :, 0], 0.0)
    area = (3 * cfg.cell) ** 2
    radius = cfg.radius_scale * torch.sqrt(area / (math.pi * n))
    radius = radius.clamp(cfg.min_radius, cfg.max_radius)
    thickness = evals[:, 0].clamp(min=0).sqrt()
    return Surfels(centre.float(), normal.float(), radius.float(), thickness.float())


def render_front(
    surfels: Surfels,
    img_from_scene: torch.Tensor,
    h: int,
    w: int,
    cfg: SurfelConfig,
    min_depth: float,
    max_depth: float,
) -> torch.Tensor:
    """(H * W,) per pixel, the camera depth up to which a point lies on or in front
    of the nearest disc along the pixel's ray: the disc's depth plus its bias. inf
    where no disc is hit.

    ``img_from_scene`` maps scene points to [u z, v z, z, 1] with pixel centres at
    integers. Only hits between ``min_depth`` and ``max_depth`` (plus the disc's
    radius) count.
    """
    dev = surfels.centre.device
    front = torch.full((h * w,), float("inf"), device=dev)
    m = img_from_scene.to(device=dev, dtype=torch.float32)
    a, b = m[:3, :3], m[:3, 3]
    a_inv = torch.linalg.inv(a)
    eye = -a_inv @ b  # camera centre, scene frame
    depth = surfels.centre @ a[2] + b[2]
    s = surfels.select((depth > min_depth) & (depth - surfels.radius < max_depth))
    if len(s) == 0:
        return front
    # Discs that fit no plane face the camera.
    facing = (s.normal == 0).all(dim=1)
    to_disc = s.centre - eye
    normal = torch.where(facing[:, None], to_disc / to_disc.norm(dim=1, keepdim=True), s.normal)
    # Pixel box: the projected square around the disc contains the projected disc.
    up = torch.tensor([0.0, 0.0, 1.0], device=dev)
    side = torch.tensor([1.0, 0.0, 0.0], device=dev)
    ref = torch.where(normal[:, 2:3].abs() < 0.9, up, side)
    e1 = torch.linalg.cross(normal, ref)
    e1 = e1 / e1.norm(dim=1, keepdim=True)
    e2 = torch.linalg.cross(normal, e1)
    r = s.radius[:, None, None]
    signs = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], device=dev)
    corners = (
        s.centre[:, None]
        + r * signs[None, :, :1] * e1[:, None]
        + r * signs[None, :, 1:] * e2[:, None]
    )
    p = corners @ a.T + b
    ok = (p[..., 2] > 0.1).all(dim=1)
    z = p[..., 2].clamp(min=0.1)
    u, v = p[..., 0] / z, p[..., 1] / z
    x0 = torch.ceil(u.min(dim=1).values).long().clamp(min=0)
    x1 = torch.floor(u.max(dim=1).values).long().clamp(max=w - 1)
    y0 = torch.ceil(v.min(dim=1).values).long().clamp(min=0)
    y1 = torch.floor(v.max(dim=1).values).long().clamp(max=h - 1)
    bw = (x1 - x0 + 1).clamp(min=0)
    count = torch.where(ok, bw * (y1 - y0 + 1).clamp(min=0), 0)
    keep = torch.nonzero(count).flatten()
    if len(keep) == 0:
        return front
    centre, normal, radius = s.centre[keep], normal[keep], s.radius[keep]
    slab = torch.where(facing[keep], 0.0, 2 * s.thickness[keep] + cfg.bias)
    x0, y0, bw, count = x0[keep], y0[keep], bw[keep], count[keep]
    plane = (normal * (centre - eye)).sum(dim=1)  # n . (c - eye)
    ends = torch.cumsum(count, 0)

    hits_pix, hits_t, hits_bias = [], [], []
    lo = 0
    while lo < len(count):  # about cfg.chunk candidate pixels at a time
        base = int(ends[lo - 1]) if lo else 0
        limit = torch.tensor(base + cfg.chunk, device=dev)
        hi = max(int(torch.searchsorted(ends, limit, right=True)), lo + 1)
        c = count[lo:hi]
        disc = torch.repeat_interleave(torch.arange(lo, hi, device=dev), c)
        off = torch.arange(int(c.sum()), device=dev) - (ends[disc] - count[disc] - base)
        px = x0[disc] + off % bw[disc]
        py = y0[disc] + off // bw[disc]
        ray = px.float()[:, None] * a_inv[:, 0] + py.float()[:, None] * a_inv[:, 1] + a_inv[:, 2]
        den = (normal[disc] * ray).sum(dim=1)  # the ray has camera depth 1: t is a depth
        safe = torch.where(den.abs() > 1e-6, den, 1e-6)
        t = plane[disc] / safe
        hit = eye + t[:, None] * ray
        inside = (den.abs() > 1e-6) & (t > min_depth)
        inside &= ((hit - centre[disc]) ** 2).sum(dim=1) <= radius[disc] ** 2
        hits_pix.append((py * w + px)[inside])
        hits_t.append(t[inside])
        # The slab of the disc's thickness spans this much depth along the ray.
        hits_bias.append((slab[disc] / safe.abs()).clamp(max=cfg.max_bias)[inside])
        lo = hi
    pix, t, bias = torch.cat(hits_pix), torch.cat(hits_t), torch.cat(hits_bias)
    front.scatter_reduce_(0, pix, t, reduce="amin")
    # The nearest disc's bias (the largest where several tie).
    win = t <= front[pix] + 1e-3
    extra = torch.zeros(h * w, device=dev)
    extra.scatter_reduce_(0, pix[win], bias[win], reduce="amax")
    return front + extra
