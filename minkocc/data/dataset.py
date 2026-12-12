"""nuScenes / Occ3D dataset for MinkOcc.

Each item is a dict of numpy arrays (see :meth:`NuScenesOccDataset.__getitem__`).
Everything spatial is expressed in the *grid* frame: the ego frame at the
LiDAR keyframe after the (optional) BEV flip. Points, Occ3D labels, LiDAR
targets and camera matrices are all transformed consistently here, so the
model never sees which augmentation was applied.
"""

from __future__ import annotations

import os
import pickle

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import Config
from ..constants import IGNORE_LABEL, STATE_OCCUPIED, STATE_UNKNOWN
from ..geometry import (
    GridSpec,
    apply_transform,
    bev_flip_matrix,
    flip_grid,
    intrinsics_to_4x4,
    invert_pose,
    warp_image,
)
from ..lidar_accumulation import AccumulationConfig
from .augment import jitter_points, normalize_image, photometric_distortion, sample_image_aug
from .splits import labelled_mask, load_or_create_split
from .supervision2d import load_label_map


def load_infos(path: str) -> list[dict]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    infos = data["infos"] if isinstance(data, dict) else data
    return sorted(infos, key=lambda i: (i["scene_name"], i["timestamp"]))


def grid_spec_from_config(cfg: Config) -> GridSpec:
    g = cfg.grid
    return GridSpec(tuple(g.range_min), g.voxel_size, tuple(g.shape))


def occ3d_path(data_cfg, info: dict) -> str:
    """Occ3D-nuScenes ground truth of one keyframe (``data.occ3d_dir``)."""
    return os.path.join(data_cfg.occ3d_dir, info["scene_name"], info["token"], "labels.npz")


def occ3d_available(data_cfg, infos: list[dict], max_checks: int = 50) -> float:
    """Fraction of an even sample of ``infos`` whose Occ3D file exists (0 if none)."""
    if not infos:
        return 0.0
    sample = infos[:: max(len(infos) // max_checks, 1)]
    return sum(os.path.exists(occ3d_path(data_cfg, i)) for i in sample) / len(sample)


def sup2d_path(data_cfg, info: dict, cam: str) -> str:
    """Pseudo-label file of one camera image (``data.sup2d_template``)."""
    stem = os.path.splitext(os.path.basename(info["cams"][cam]["path"]))[0]
    return data_cfg.sup2d_template.format(root=data_cfg.root, cam=cam, stem=stem)


def lidar_depth_map(
    points: np.ndarray, img_from_grid: np.ndarray, image_hw: tuple[int, int], stride: int
) -> np.ndarray:
    """Depth supervision from LiDAR alone: the nearest return in each cell.

    Args:
        points: (P, 3) grid-frame points.
        img_from_grid: (V, 4, 4) grid frame -> (augmented) image pixels.
        image_hw: network input size.
        stride: cell size in pixels (the depth head's FPN stride).

    Returns (V, ceil(H / stride), ceil(W / stride)) float32 depth along the
    camera axis in metres, 0 where no return lands.
    """
    h, w = image_hw
    hd, wd = -(-h // stride), -(-w // stride)
    out = np.zeros((len(img_from_grid), hd, wd), np.float32)
    p = np.concatenate([points.astype(np.float64), np.ones((len(points), 1))], axis=1)
    for v, m in enumerate(np.asarray(img_from_grid, np.float64)):
        q = p @ m.T
        z = q[:, 2]
        front = z > 0.1
        q, z = q[front], z[front]
        u, vv = q[:, 0] / z, q[:, 1] / z
        ok = (u > -0.5) & (u < w - 0.5) & (vv > -0.5) & (vv < h - 0.5)
        col = np.floor((u[ok] + 0.5) / stride).astype(np.int64)
        row = np.floor((vv[ok] + 0.5) / stride).astype(np.int64)
        z = z[ok]
        order = np.argsort(z, kind="stable")  # nearest first
        cells, first = np.unique((row * wd + col)[order], return_index=True)
        out[v].flat[cells] = z[order][first]
    return out


def sup2d_shape(data_cfg) -> tuple[int, int]:
    """(H, W) of the label maps fed to the renderer and the label voting."""
    ds = data_cfg.sup2d_downsample
    return (
        int(round(data_cfg.original_image_size[0] / ds)),
        int(round(data_cfg.original_image_size[1] / ds)),
    )


class NuScenesOccDataset(Dataset):
    """Args:
    cfg: full config.
    split: ``"train"`` or ``"val"``.
    augment: apply training augmentation (defaults to ``split == "train"``).
    load_sup2d / load_lidar_targets: load weak supervision (default: train only).
    load_depth: project the LiDAR keyframe into the cameras as depth targets
        (default: train only, when the model has a depth head).
    """

    def __init__(
        self,
        cfg: Config,
        split: str,
        augment: bool | None = None,
        load_sup2d: bool | None = None,
        load_lidar_targets: bool | None = None,
        infos: list[dict] | None = None,
        load_depth: bool | None = None,
    ):
        if split not in ("train", "val"):
            raise ValueError(split)
        self.cfg = cfg
        self.data_cfg = cfg.data
        self.split = split
        self.train = split == "train"
        self.augment = self.train if augment is None else augment
        self.load_sup2d = self.train if load_sup2d is None else load_sup2d
        self.load_lidar_targets = self.train if load_lidar_targets is None else load_lidar_targets
        has_depth = cfg.model.depth.enabled and cfg.model.voxel.use_image
        self.load_depth = has_depth and (self.train if load_depth is None else load_depth)
        self.depth_stride = 2 ** (cfg.model.depth.level + 2)  # FPN levels have strides 4, 8, ...
        self.grid = grid_spec_from_config(cfg)
        if self.augment and (cfg.data.augment.bev_flip_x_prob or cfg.data.augment.bev_flip_y_prob):
            if not self.grid.is_symmetric_xy():
                raise ValueError("BEV flips need a grid symmetric about the ego origin")
        path = cfg.data.train_info if self.train else cfg.data.val_info
        self.infos = infos if infos is not None else load_infos(path)
        if self.train:
            self.split_info = load_or_create_split(
                cfg.data.split_file, self.infos, cfg.data.labelled_ratio, cfg.data.split_seed
            )
            self.labelled = labelled_mask(self.infos, self.split_info)
        else:
            self.split_info = None
            self.labelled = np.ones(len(self.infos), dtype=bool)

    # ------------------------------------------------------------------ API
    def __len__(self) -> int:
        return len(self.infos)

    @property
    def labelled_indices(self) -> np.ndarray:
        return np.flatnonzero(self.labelled)

    @property
    def unlabelled_indices(self) -> np.ndarray:
        return np.flatnonzero(~self.labelled)

    def _path(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(self.data_cfg.root, rel)

    def occ3d_path(self, info: dict) -> str:
        return occ3d_path(self.data_cfg, info)

    def lidar_target_path(self, info: dict) -> str:
        return os.path.join(
            self.data_cfg.lidar_target_dir, info["scene_name"], f"{info['token']}.npz"
        )

    def sup2d_path(self, info: dict, cam: str) -> str:
        return sup2d_path(self.data_cfg, info, cam)

    # ------------------------------------------------------------- loading
    def load_points(self, info: dict) -> np.ndarray:
        """LiDAR points in the ego frame: (P, 4) x, y, z, intensity [+ time lag]."""
        pts = np.fromfile(self._path(info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :4]
        pts = pts.copy()
        pts[:, 3] *= self.data_cfg.intensity_scale
        clouds = [pts]
        if self.data_cfg.num_sweeps > 1:
            clouds = [np.concatenate([pts, np.zeros((len(pts), 1), np.float32)], axis=1)]
            for sweep in info.get("sweeps", [])[: self.data_cfg.num_sweeps - 1]:
                s = (
                    np.fromfile(self._path(sweep["path"]), dtype=np.float32)
                    .reshape(-1, 5)[:, :4]
                    .copy()
                )
                s = s[np.linalg.norm(s[:, :2], axis=1) > 1.0]  # drop returns from the ego vehicle
                s[:, :3] = apply_transform(np.asarray(sweep["lidar_from_sweep"]), s[:, :3])
                s[:, 3] *= self.data_cfg.intensity_scale
                lag = np.full((len(s), 1), sweep["time_lag"], np.float32)
                clouds.append(np.concatenate([s, lag], axis=1))
        pts = np.concatenate(clouds, axis=0)
        pts[:, :3] = apply_transform(np.asarray(info["lidar2ego"]), pts[:, :3]).astype(np.float32)
        return pts

    def load_occ3d(self, info: dict):
        path = self.occ3d_path(info)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Occ3D ground truth not found: {path} (data.occ3d_dir). Training with "
                "data.labelled_ratio=0 does not read it; labelled frames and evaluation do."
            )
        with np.load(path) as d:
            return (
                d["semantics"].astype(np.uint8),
                d["mask_camera"].astype(bool),
                d["mask_lidar"].astype(bool),
            )

    def load_lidar_target(self, info: dict):
        """``(state, semantics or None)``, or None if the frame has no target."""
        path = self.lidar_target_path(info)
        if not os.path.exists(path):
            return None
        with np.load(path) as d:
            sem = d["semantics"].astype(np.uint8) if "semantics" in d else None
            return d["state"].astype(np.uint8), sem

    def _depth_points(self, points: np.ndarray, grid_from_ego: np.ndarray) -> np.ndarray:
        """Grid-frame keyframe points for depth targets: un-jittered, uncropped
        (returns past the grid still supervise depth), without other sweeps
        (moving objects would smear) and without returns off the ego vehicle."""
        if self.data_cfg.num_sweeps > 1:
            points = points[points[:, 4] == 0]
        xyz = points[:, :3].astype(np.float64)  # ego frame
        box = np.asarray(AccumulationConfig.ego_box)
        on_ego = np.all((xyz >= box[:3]) & (xyz <= box[3:]), axis=1)
        return apply_transform(grid_from_ego, xyz[~on_ego])

    def ego_to_cam(self, info: dict, cam: str) -> np.ndarray:
        """cam_from_ego, motion-compensated to the LiDAR keyframe time."""
        lidar_from_cam = np.asarray(info["cams"][cam]["lidar_from_cam"])
        return invert_pose(lidar_from_cam) @ invert_pose(np.asarray(info["lidar2ego"]))

    # ------------------------------------------------------------ __getitem__
    def __getitem__(self, index: int) -> dict:
        info = self.infos[index]
        dcfg, acfg = self.data_cfg, self.data_cfg.augment
        rng = np.random.default_rng(
            int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.augment else index
        )

        flip_x = self.augment and rng.random() < acfg.bev_flip_x_prob
        flip_y = self.augment and rng.random() < acfg.bev_flip_y_prob
        grid_from_ego = bev_flip_matrix(flip_x, flip_y)
        ego_from_grid = invert_pose(grid_from_ego)

        # Points -> grid frame, jittered, then cropped to the grid (crop last, or
        # jitter pushes points near the boundary out and voxelization rejects
        # them). The 1 mm margin keeps float32 voxelization on the GPU in bounds.
        points = self.load_points(info)
        keyframe = self._depth_points(points, grid_from_ego) if self.load_depth else None
        points[:, :3] = apply_transform(grid_from_ego, points[:, :3])
        if self.augment:
            points = jitter_points(points, acfg.point_jitter_std, acfg.point_jitter_clip, rng)
        lo = np.asarray(self.grid.range_min) + 1e-3
        hi = np.asarray(self.grid.range_max) - 1e-3
        points = points[np.all((points[:, :3] >= lo) & (points[:, :3] <= hi), axis=1)]

        # Cameras.
        out_h, out_w = dcfg.image_size
        img_aug = sample_image_aug(
            acfg, dcfg.original_image_size, (out_h, out_w), self.augment, rng
        )
        images, img_from_grid, cam_from_grid, intrinsics = [], [], [], []
        for cam in dcfg.cameras:
            cinfo = info["cams"][cam]
            bgr = cv2.imread(self._path(cinfo["path"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(self._path(cinfo["path"]))
            rgb = warp_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), img_aug, (out_w, out_h))
            if self.augment:
                rgb = photometric_distortion(rgb, acfg.photometric, rng)
            images.append(normalize_image(rgb))
            k = np.asarray(cinfo["intrinsics"], dtype=np.float64)
            c_from_g = self.ego_to_cam(info, cam) @ ego_from_grid
            # [u z, v z, z, 1] -> augmented: the 3x3 image matrix acts on the
            # first three (homogeneous pixel) components, not on the constant 1.
            aug4 = np.eye(4)
            aug4[:3, :3] = img_aug
            img_from_grid.append(aug4 @ intrinsics_to_4x4(k) @ c_from_g)
            cam_from_grid.append(c_from_g)
            intrinsics.append(k)

        sample = {
            "index": index,
            "token": info["token"],
            "points": points.astype(np.float32),
            "images": np.stack(images),
            "img_from_grid": np.stack(img_from_grid).astype(np.float32),
            "cam_from_grid": np.stack(cam_from_grid).astype(np.float32),
            "intrinsics": np.stack(intrinsics).astype(np.float32),
            "grid_from_ego": grid_from_ego.astype(np.float32),
            "is_labelled": bool(self.labelled[index]),
            # Where and when the frame was taken, for fusing frames over time.
            # Global coordinates are kilometres from the map origin: float64.
            "scene": info["scene_name"],
            "timestamp": float(info["timestamp"]) * 1e-6,  # seconds
            "global_from_grid": np.asarray(info["ego2global"], np.float64) @ ego_from_grid,
            "lidar_origin": (grid_from_ego @ np.asarray(info["lidar2ego"], np.float64))[
                :3, 3
            ].astype(np.float32),
        }

        # Dense Occ3D labels: only for labelled frames, so unlabelled frames
        # cannot leak 3D labels into training.
        shape = tuple(self.grid.shape)
        if self.labelled[index]:
            sem, mask_cam, mask_lidar = self.load_occ3d(info)
            sample["occ3d_semantics"] = flip_grid(sem, flip_x, flip_y)
            sample["occ3d_mask_camera"] = flip_grid(mask_cam, flip_x, flip_y)
            sample["occ3d_mask_lidar"] = flip_grid(mask_lidar, flip_x, flip_y)
            sample["has_occ3d"] = True
        else:
            sample["occ3d_semantics"] = np.full(shape, self.cfg.classes.free_label, np.uint8)
            sample["occ3d_mask_camera"] = np.zeros(shape, bool)
            sample["occ3d_mask_lidar"] = np.zeros(shape, bool)
            sample["has_occ3d"] = False

        target = self.load_lidar_target(info) if self.load_lidar_targets else None
        state, lidar_sem = target if target is not None else (None, None)
        sample["has_lidar"] = state is not None
        sample["lidar_state"] = (
            flip_grid(state, flip_x, flip_y)
            if state is not None
            else np.full(shape, STATE_UNKNOWN, np.uint8)
        )
        if keyframe is not None:
            depth = lidar_depth_map(
                keyframe, sample["img_from_grid"], (out_h, out_w), self.depth_stride
            )
            if self.cfg.model.depth.from_targets and state is not None:
                # The accumulated target's nearest occupied voxel along each pixel, where the
                # keyframe's own returns leave the cell empty (they thin out past 20 m).
                occupied = np.argwhere(sample["lidar_state"] == STATE_OCCUPIED)
                filled = lidar_depth_map(
                    self.grid.index_to_world(occupied),
                    sample["img_from_grid"],
                    (out_h, out_w),
                    self.depth_stride,
                )
                depth = np.where(depth > 0, depth, filled)
            sample["depth_target"] = depth
        # Classes voted from 2D pseudo-labels (zero-label training), 255 = none.
        sample["has_lidar_semantics"] = lidar_sem is not None
        sample["lidar_semantics"] = (
            flip_grid(lidar_sem, flip_x, flip_y)
            if lidar_sem is not None
            else np.full(shape, IGNORE_LABEL, np.uint8)
        )

        h2d, w2d = sup2d_shape(dcfg)
        labels = np.full((len(dcfg.cameras), h2d, w2d), IGNORE_LABEL, np.uint8)
        confs = np.zeros((len(dcfg.cameras), h2d, w2d), np.float32)
        has = np.zeros(len(dcfg.cameras), bool)
        if self.load_sup2d:
            for v, cam in enumerate(dcfg.cameras):
                loaded = load_label_map(
                    self.sup2d_path(info, cam), dcfg.sup2d_label_space, (h2d, w2d), self.cfg.classes
                )
                if loaded is not None:
                    labels[v], confs[v] = loaded
                    has[v] = True
        sample["sup2d_label"] = labels
        sample["sup2d_conf"] = confs
        sample["has_sup2d"] = has
        return sample


_STACK_KEYS = (
    "images",
    "img_from_grid",
    "cam_from_grid",
    "intrinsics",
    "grid_from_ego",
    "global_from_grid",
    "lidar_origin",
    "occ3d_semantics",
    "occ3d_mask_camera",
    "occ3d_mask_lidar",
    "lidar_state",
    "lidar_semantics",
    "depth_target",
    "sup2d_label",
    "sup2d_conf",
    "has_sup2d",
)


def collate(samples: list[dict]) -> dict:
    """Stack fixed-size arrays; keep point clouds as a list."""
    batch = {
        k: torch.from_numpy(np.stack([s[k] for s in samples]))
        for k in _STACK_KEYS
        if k in samples[0]
    }
    batch["points"] = [torch.from_numpy(s["points"]) for s in samples]
    batch["index"] = torch.tensor([s["index"] for s in samples])
    batch["token"] = [s["token"] for s in samples]
    if "scene" in samples[0]:
        batch["scene"] = [s["scene"] for s in samples]
        batch["timestamp"] = torch.tensor([s["timestamp"] for s in samples], dtype=torch.float64)
    for key in ("is_labelled", "has_occ3d", "has_lidar", "has_lidar_semantics"):
        batch[key] = torch.tensor([s[key] for s in samples], dtype=torch.bool)
    return batch


def move_to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            out[k] = [t.to(device, non_blocking=True) for t in v]
        else:
            out[k] = v
    return out
