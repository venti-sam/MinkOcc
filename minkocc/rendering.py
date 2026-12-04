"""Differentiable volume rendering of sparse semantic voxels.

Replaces the Pulsar sphere renderer. For each camera ray we march through
the occupancy grid in steps of ``step`` metres and alpha-composite the voxels
the samples fall in, front to back::

    alpha_i = 1 - (1 - o_v) ** (step / voxel_size)      (o_v: voxel opacity)
    T_i     = prod_{j < i} (1 - alpha_j)
    w_i     = T_i * alpha_i
    P(c)    = sum_i w_i q_v(c)     coverage A = sum_i w_i

Opacity is scaled by the step, so a ray crossing a voxel accumulates the
voxel's opacity regardless of how many samples land in it. Rays are built
from explicit 4x4 ``cam_from_grid`` matrices and OpenCV intrinsics; there are
no hidden axis conventions, and flips in ``cam_from_grid`` are fine.

Only voxels the model predicts are stored, so empty samples are dropped
before anything differentiable happens: memory scales with the number of
(ray, occupied voxel) hits, not with rays x samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .geometry import GridSpec, ray_aabb


@dataclass
class RenderResult:
    class_mass: torch.Tensor  # (R, C) sum_i w_i q_i(c)
    coverage: torch.Tensor  # (R,) sum_i w_i  (1 - transmittance)
    depth: torch.Tensor  # (R,) sum_i w_i t_i


def dense_index(coords: torch.Tensor, shape) -> torch.Tensor:
    """(X, Y, Z) int64 grid holding the row of each in-range voxel, -1 elsewhere."""
    index = torch.full(tuple(shape), -1, dtype=torch.long, device=coords.device)
    size = torch.tensor(shape, device=coords.device)
    ok = ((coords >= 0) & (coords < size)).all(dim=1)
    rows = torch.arange(coords.shape[0], device=coords.device)
    c = coords[ok]
    index[c[:, 0], c[:, 1], c[:, 2]] = rows[ok]
    return index


@torch.no_grad()
def _ray_hits(origins, dirs, index, grid: GridSpec, step: float, max_samples_per_chunk: int):
    """(ray id, distance, voxel row) of every sample that lands in a stored voxel."""
    t_near, t_far = ray_aabb(origins, dirs, grid.range_min, grid.range_max)
    span = (t_far - t_near).clamp(min=0.0)
    n_rays = origins.shape[0]
    empty = (
        torch.empty(0, dtype=torch.long, device=origins.device),
        torch.empty(0, dtype=origins.dtype, device=origins.device),
        torch.empty(0, dtype=torch.long, device=origins.device),
    )
    if n_rays == 0 or float(span.max()) <= 0:
        return empty
    n_samples = int(math.ceil(float(span.max()) / step))
    chunk = max(1, max_samples_per_chunk // n_samples)
    offsets = (torch.arange(n_samples, device=origins.device, dtype=origins.dtype) + 0.5) * step
    shape = torch.tensor(grid.shape, device=origins.device)
    lo = origins.new_tensor(grid.range_min)
    out_r, out_t, out_v = [], [], []
    for s in range(0, n_rays, chunk):
        e = min(s + chunk, n_rays)
        t = t_near[s:e, None] + offsets[None]  # (r, S)
        valid = t < t_far[s:e, None]
        pos = origins[s:e, None] + dirs[s:e, None] * t[..., None]
        ijk = torch.floor((pos - lo) / grid.voxel_size).long()
        valid &= ((ijk >= 0) & (ijk < shape)).all(dim=-1)
        ijk = torch.where(valid[..., None], ijk, torch.zeros_like(ijk))
        rows = index[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        hit = valid & (rows >= 0)
        r_id, s_id = hit.nonzero(as_tuple=True)  # row-major: sorted by ray, then distance
        out_r.append(r_id + s)
        out_t.append(t[r_id, s_id])
        out_v.append(rows[r_id, s_id])
    return torch.cat(out_r), torch.cat(out_t), torch.cat(out_v)


def render_rays(
    origins: torch.Tensor,
    dirs: torch.Tensor,
    voxel_ijk: torch.Tensor,
    opacity: torch.Tensor,
    class_probs: torch.Tensor,
    grid: GridSpec,
    step: float = 0.2,
    max_samples_per_chunk: int = 1 << 22,
) -> RenderResult:
    """Render rays through one sample's voxels.

    Args:
        origins, dirs: (R, 3) rays in the grid frame (unit directions).
        voxel_ijk: (N, 3) integer voxel indices.
        opacity: (N,) in [0, 1].
        class_probs: (N, C) per-voxel class distribution.
    """
    n_rays, n_cls = origins.shape[0], class_probs.shape[1]
    index = dense_index(voxel_ijk, grid.shape)
    ray_id, t, vox = _ray_hits(origins, dirs, index, grid, step, max_samples_per_chunk)
    mass = class_probs.new_zeros(n_rays, n_cls)
    coverage = opacity.new_zeros(n_rays)
    depth = opacity.new_zeros(n_rays)
    if ray_id.numel() == 0:
        # Keep the graph connected so DDP sees every parameter used.
        zero = opacity.sum() * 0 + class_probs.sum() * 0
        return RenderResult(mass + zero, coverage + zero, depth + zero)
    o = opacity[vox].clamp(0.0, 1.0 - 1e-6)
    log_keep = torch.log1p(-o) * (step / grid.voxel_size)  # log(1 - alpha_i) <= 0
    alpha = -torch.expm1(log_keep)
    # Exclusive cumulative sum of log(1 - alpha) within each ray (float64 for accuracy).
    cs = torch.cumsum(log_keep.double(), dim=0)
    excl = cs - log_keep.double()
    first = torch.ones_like(ray_id, dtype=torch.bool)
    first[1:] = ray_id[1:] != ray_id[:-1]
    seg = torch.cumsum(first.long(), dim=0) - 1
    base = excl[first][seg]
    trans = torch.exp(excl - base).to(alpha.dtype)
    w = trans * alpha
    mass = mass.index_add(0, ray_id, w[:, None] * class_probs[vox])
    coverage = coverage.index_add(0, ray_id, w)
    depth = depth.index_add(0, ray_id, w * t.to(w.dtype))
    return RenderResult(mass, coverage, depth)
