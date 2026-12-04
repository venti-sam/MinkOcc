"""Coordinate frames, the occupancy grid and image augmentation geometry.

Every transform in this code base is a 4x4 matrix acting on column vectors::

    p_dst = T_dst_from_src @ [p_src; 1]

and is named ``<dst>_from_<src>``. There are no transposed (row-vector) layouts.

Frames
------
lidar  nuScenes LIDAR_TOP sensor frame (x right, y forward, z up).
ego    nuScenes ego frame at the LiDAR keyframe timestamp (x forward, y left,
       z up). The Occ3D grid is defined in this frame.
grid   The frame the network sees: the ego frame after BEV augmentation
       (random flips). ``grid_from_ego`` is that augmentation; it is the
       identity at test time. Voxel indices are always indices in this frame.
cam    OpenCV camera frame (x right, y down, z forward).
img    Pixel coordinates, OpenCV convention: pixel centres at integers.

Because augmentation is folded into the matrices handed to the model
(``img_from_grid`` for point-image fusion, ``cam_from_grid`` for rendering),
the model never needs to know which augmentation was applied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Rigid transforms
# ---------------------------------------------------------------------------


def quaternion_to_matrix(q_wxyz) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion (nuScenes order)."""
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        raise ValueError("Zero-norm quaternion")
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def make_pose(rotation, translation) -> np.ndarray:
    """4x4 pose from a 3x3 matrix or (w, x, y, z) quaternion and a translation."""
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape == (4,):
        rotation = quaternion_to_matrix(rotation)
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray(translation, dtype=np.float64)
    return pose


def invert_pose(pose):
    """Inverse of a 4x4 rigid (or general affine) transform."""
    if isinstance(pose, torch.Tensor):
        return torch.linalg.inv(pose)
    return np.linalg.inv(pose)


def apply_transform(transform, points):
    """Apply a 4x4 transform to (..., 3) points (numpy or torch)."""
    return points @ transform[:3, :3].T + transform[:3, 3]


# ---------------------------------------------------------------------------
# Occupancy grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridSpec:
    """Axis-aligned voxel grid. Defaults are the Occ3D-nuScenes grid.

    Voxel ``(i, j, k)`` covers ``range_min + [i, i+1) * voxel_size`` (and the
    same for j, k); its centre is ``range_min + (i + 0.5) * voxel_size``.
    """

    range_min: tuple[float, float, float] = (-40.0, -40.0, -1.0)
    voxel_size: float = 0.4
    shape: tuple[int, int, int] = (200, 200, 16)

    @property
    def range_max(self) -> tuple[float, float, float]:
        return tuple(m + n * self.voxel_size for m, n in zip(self.range_min, self.shape))

    @property
    def point_cloud_range(self) -> tuple[float, ...]:
        return (*self.range_min, *self.range_max)

    def world_to_index(self, xyz):
        """Integer voxel index of metric points (floor). Works for numpy and torch."""
        if isinstance(xyz, torch.Tensor):
            lo = xyz.new_tensor(self.range_min)
            return torch.floor((xyz - lo) / self.voxel_size).long()
        lo = np.asarray(self.range_min)
        return np.floor((np.asarray(xyz) - lo) / self.voxel_size).astype(np.int64)

    def index_to_world(self, ijk):
        """Metric centre of voxel indices. Works for numpy and torch."""
        if isinstance(ijk, torch.Tensor):
            lo = torch.tensor(self.range_min, dtype=torch.float32, device=ijk.device)
            return (ijk.float() + 0.5) * self.voxel_size + lo
        return (np.asarray(ijk, dtype=np.float64) + 0.5) * self.voxel_size + np.asarray(
            self.range_min
        )

    def in_bounds(self, ijk):
        """Boolean mask of indices that fall inside the grid."""
        if isinstance(ijk, torch.Tensor):
            hi = torch.tensor(self.shape, device=ijk.device)
            return ((ijk >= 0) & (ijk < hi)).all(dim=-1)
        return np.all((ijk >= 0) & (ijk < np.asarray(self.shape)), axis=-1)

    def is_symmetric_xy(self) -> bool:
        lo, hi = self.range_min, self.range_max
        return abs(lo[0] + hi[0]) < 1e-6 and abs(lo[1] + hi[1]) < 1e-6


# ---------------------------------------------------------------------------
# BEV (3D) augmentation
# ---------------------------------------------------------------------------


def bev_flip_matrix(flip_x: bool, flip_y: bool) -> np.ndarray:
    """``grid_from_ego`` for random flips. ``flip_y`` mirrors left/right."""
    m = np.eye(4)
    if flip_x:
        m[0, 0] = -1.0
    if flip_y:
        m[1, 1] = -1.0
    return m


def flip_grid(array: np.ndarray, flip_x: bool, flip_y: bool) -> np.ndarray:
    """Apply the same flips as :func:`bev_flip_matrix` to a dense (X, Y, ...) grid.

    Only exact when the grid is symmetric about the ego origin in x and y,
    which holds for Occ3D: x -> -x maps index i to X - 1 - i.
    """
    if flip_x:
        array = array[::-1]
    if flip_y:
        array = array[:, ::-1]
    return np.ascontiguousarray(array)


# ---------------------------------------------------------------------------
# Image augmentation
# ---------------------------------------------------------------------------


def image_aug_matrix(
    scale: float | tuple[float, float],
    crop_xy: tuple[float, float],
    flip: bool,
    rotate_deg: float,
    out_wh: tuple[int, int],
) -> np.ndarray:
    """3x3 matrix mapping original pixel coordinates to augmented ones.

    The image is resized by ``scale``, cropped at ``crop_xy`` (top-left corner
    in resized pixels) to ``out_wh``, flipped horizontally, then rotated by
    ``rotate_deg`` (counter-clockwise as displayed) about the crop centre. All
    coordinates use the OpenCV convention (pixel centres at integers), which
    is also the convention of camera intrinsics, so::

        img_aug_from_cam = A @ K
    """
    sx, sy = (scale, scale) if np.isscalar(scale) else scale
    w, h = out_wh
    resize = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])
    crop = np.array([[1, 0, -crop_xy[0]], [0, 1, -crop_xy[1]], [0, 0, 1.0]])
    mirror = np.eye(3)
    if flip:
        mirror = np.array([[-1, 0, w - 1.0], [0, 1, 0], [0, 0, 1.0]])
    rot = np.eye(3)
    if rotate_deg:
        a = np.deg2rad(rotate_deg)
        c, s = np.cos(a), np.sin(a)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        to_c = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
        from_c = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
        # y points down, so a visually counter-clockwise rotation is this matrix.
        r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        rot = from_c @ r @ to_c
    return rot @ mirror @ crop @ resize


def warp_image(image: np.ndarray, aug: np.ndarray, out_wh: tuple[int, int], nearest=False):
    """Warp an image with an augmentation matrix from :func:`image_aug_matrix`."""
    import cv2

    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(
        image,
        aug[:2].astype(np.float64),
        tuple(int(v) for v in out_wh),
        flags=flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def intrinsics_to_4x4(k: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = k
    return m


def scale_intrinsics(k, downsample: float):
    """Intrinsics for an image downsampled by an integer-ish factor.

    Pixel ``j`` of the downsampled image covers original pixels
    ``[j*s, (j+1)*s)``; its centre is original pixel ``(j + 0.5) * s - 0.5``.
    """
    s = float(downsample)
    if isinstance(k, torch.Tensor):
        k = k.clone()
    else:
        k = np.array(k, dtype=np.float64, copy=True)
    k[..., 0, 0] /= s
    k[..., 1, 1] /= s
    k[..., 0, 2] = (k[..., 0, 2] + 0.5) / s - 0.5
    k[..., 1, 2] = (k[..., 1, 2] + 0.5) / s - 0.5
    return k


# ---------------------------------------------------------------------------
# Projection and rays (torch)
# ---------------------------------------------------------------------------


def project_points(img_from_world: torch.Tensor, points: torch.Tensor):
    """Project (N, 3) points with (..., 4, 4) matrices; returns uv (..., N, 2), depth (..., N)."""
    p = points @ img_from_world[..., :3, :3].transpose(-1, -2) + img_from_world[..., None, :3, 3]
    depth = p[..., 2]
    uv = p[..., :2] / depth.clamp(min=1e-6).unsqueeze(-1)
    return uv, depth


def pixel_rays(cam_from_world: torch.Tensor, intrinsics: torch.Tensor, pixels: torch.Tensor):
    """World-frame rays through pixel centres.

    Args:
        cam_from_world: (4, 4) extrinsics (may contain a reflection from flips).
        intrinsics: (3, 3) camera matrix for the pixel coordinates used.
        pixels: (R, 2) pixel coordinates (u, v).

    Returns:
        origins (R, 3) and unit directions (R, 3) in the world frame.
    """
    world_from_cam = torch.linalg.inv(cam_from_world)
    k_inv = torch.linalg.inv(intrinsics)
    homo = torch.cat([pixels, torch.ones_like(pixels[:, :1])], dim=1)
    d_cam = homo @ k_inv.T
    d_world = d_cam @ world_from_cam[:3, :3].T
    d_world = d_world / d_world.norm(dim=1, keepdim=True).clamp(min=1e-9)
    origins = world_from_cam[:3, 3].expand_as(d_world)
    return origins, d_world


def ray_aabb(origins: torch.Tensor, dirs: torch.Tensor, lo, hi):
    """Slab-method ray/box intersection. Returns t_near, t_far (t_far < t_near: miss)."""
    lo = origins.new_tensor(lo)
    hi = origins.new_tensor(hi)
    safe = torch.where(dirs.abs() < 1e-9, torch.full_like(dirs, 1e-9), dirs)
    t0 = (lo - origins) / safe
    t1 = (hi - origins) / safe
    t_near = torch.minimum(t0, t1).amax(dim=1).clamp(min=0.0)
    t_far = torch.maximum(t0, t1).amin(dim=1)
    return t_near, t_far
