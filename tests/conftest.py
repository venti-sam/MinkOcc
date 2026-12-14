"""A tiny synthetic nuScenes-like dataset with exact, known geometry.

Calibration mimics nuScenes: the LiDAR frame is rotated -90 deg about z
relative to ego (x right, y forward) and mounted 0.94 m forward, 1.84 m up;
the camera looks forward. The scene contains a "car" block, a "building"
wall and a road patch, labelled in an Occ3D-format grid.
"""

from __future__ import annotations

import os
import pickle

import cv2
import numpy as np
import pytest

from minkocc.config import load_config
from minkocc.constants import FREE_LABEL, OCC3D_CLASSES, STATE_FREE, STATE_OCCUPIED
from minkocc.data.supervision2d import save_label_map
from minkocc.geometry import GridSpec, apply_transform, invert_pose, make_pose

GRID = GridSpec((-12.8, -12.8, -1.0), 0.4, (64, 64, 16))
IMG_HW = (180, 320)
CAR, WALL, ROAD = (
    OCC3D_CLASSES.index("car"),
    OCC3D_CLASSES.index("manmade"),
    OCC3D_CLASSES.index("driveable_surface"),
)

LIDAR2EGO = make_pose([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [0.94, 0.0, 1.84])
CAM2EGO = make_pose([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], [1.5, 0.0, 1.5])  # OpenCV axes -> ego
K = np.array([[160.0, 0, 159.5], [0, 160.0, 89.5], [0, 0, 1]])


def scene_semantics() -> np.ndarray:
    sem = np.full(GRID.shape, FREE_LABEL, np.uint8)
    centres = GRID.index_to_world(
        np.stack(np.meshgrid(*[np.arange(n) for n in GRID.shape], indexing="ij"), -1)
    )
    x, y, z = centres[..., 0], centres[..., 1], centres[..., 2]
    sem[(x > 6) & (x < 10) & (y > -3.0) & (y < -1.0) & (z < 0.6)] = CAR
    sem[(x > 11.6) & (x < 12.4) & (y > 0.5) & (y < 6.0) & (z < 4.0)] = WALL
    sem[(z < -0.6) & (x > 2.0) & (x < 12.0) & (y > -6) & (y < 6) & (sem == FREE_LABEL)] = ROAD
    return sem


def surface_points(sem: np.ndarray, rng) -> np.ndarray:
    occ = np.argwhere(sem != FREE_LABEL)
    pts = GRID.index_to_world(occ)[:, None, :] + rng.uniform(-0.14, 0.14, size=(len(occ), 3, 3))
    return pts.reshape(-1, 3)


def splat_labels(sem, cam_from_ego, k, hw, downsample, n=6):
    """Independent z-buffer projection of the label grid (no ray marching)."""
    from minkocc.constants import SKY_LABEL
    from minkocc.geometry import scale_intrinsics

    h, w = hw[0] // downsample, hw[1] // downsample
    kd = scale_intrinsics(k, downsample)
    occ = np.argwhere(sem != FREE_LABEL)
    lattice = (
        np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
    ) / n - 0.5
    pts = GRID.index_to_world(occ)[:, None] + lattice[None] * GRID.voxel_size
    cls = np.repeat(sem[occ[:, 0], occ[:, 1], occ[:, 2]], len(lattice))
    p = apply_transform(cam_from_ego, pts.reshape(-1, 3))
    front = p[:, 2] > 0.1
    p, cls = p[front], cls[front]
    uv = p @ kd.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, cls = u[ok], v[ok], p[ok, 2], cls[ok]
    order = np.argsort(-z)  # far first, near overwrites
    label = np.full((h, w), SKY_LABEL, np.uint8)
    label[v[order], u[order]] = cls[order]
    return label, np.ones((h, w), np.float32)


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("nuscenes")
    rng = np.random.default_rng(0)
    sem = scene_semantics()
    infos = []
    for f in range(4):
        token = f"tok{f}"
        scene = f"scene-{f // 2:04d}"
        # LiDAR points (written in the LiDAR frame, like nuScenes .pcd.bin)
        pts_ego = surface_points(sem, rng)
        pts_lidar = apply_transform(invert_pose(LIDAR2EGO), pts_ego)
        cloud = np.zeros((len(pts_lidar), 5), np.float32)
        cloud[:, :3] = pts_lidar
        cloud[:, 3] = 100.0
        os.makedirs(root / "samples/LIDAR_TOP", exist_ok=True)
        cloud.tofile(root / f"samples/LIDAR_TOP/{token}.bin")
        # Camera image: red = original u, green = original v (to check fusion sampling)
        u, v = np.meshgrid(np.arange(IMG_HW[1]), np.arange(IMG_HW[0]))
        img = np.zeros((*IMG_HW, 3), np.uint8)
        img[..., 2] = (u * 255 / (IMG_HW[1] - 1)).astype(np.uint8)  # BGR: red channel
        img[..., 1] = (v * 255 / (IMG_HW[0] - 1)).astype(np.uint8)
        os.makedirs(root / "samples/CAM_FRONT", exist_ok=True)
        cv2.imwrite(str(root / f"samples/CAM_FRONT/{token}.png"), img)
        # Occ3D labels
        os.makedirs(root / f"gts/{scene}/{token}", exist_ok=True)
        np.savez(
            root / f"gts/{scene}/{token}/labels.npz",
            semantics=sem,
            mask_camera=np.ones(GRID.shape, np.uint8),
            mask_lidar=np.ones(GRID.shape, np.uint8),
        )
        infos.append(
            {
                "token": token,
                "scene_name": scene,
                "timestamp": f,
                "lidar_path": f"samples/LIDAR_TOP/{token}.bin",
                "lidar2ego": LIDAR2EGO,
                "ego2global": np.eye(4),
                "sweeps": [],
                "cams": {
                    "CAM_FRONT": {
                        "path": f"samples/CAM_FRONT/{token}.png",
                        "intrinsics": K,
                        "lidar_from_cam": invert_pose(LIDAR2EGO) @ CAM2EGO,
                        "cam2ego": CAM2EGO,
                    }
                },
            }
        )
        label, conf = splat_labels(sem, invert_pose(CAM2EGO), K, IMG_HW, downsample=2)
        save_label_map(str(root / f"pseudo2d/CAM_FRONT/{token}.npz"), label, conf)
    with open(root / "infos.pkl", "wb") as fh:
        pickle.dump({"infos": infos}, fh)
    return root


def make_test_config(root, **overrides):
    sets = [
        f"data.root={root}",
        f"data.train_info={root}/infos.pkl",
        f"data.val_info={root}/infos.pkl",
        f"data.occ3d_dir={root}/gts",
        f"data.lidar_target_dir={root}/lidar_targets",
        "data.sup2d_template='{root}/pseudo2d/{cam}/{stem}.npz'",
        f"data.split_file={root}/split.json",
        "data.labelled_ratio=0.5",
        "data.cameras=[CAM_FRONT]",
        f"data.original_image_size=[{IMG_HW[0]}, {IMG_HW[1]}]",
        "data.image_size=[88, 160]",
        "data.sup2d_downsample=2",
        "data.batch_size=2",
        "data.num_workers=0",
        f"grid.range_min=[{GRID.range_min[0]}, {GRID.range_min[1]}, {GRID.range_min[2]}]",
        f"grid.shape=[{GRID.shape[0]}, {GRID.shape[1]}, {GRID.shape[2]}]",
        "model.image.backbone=resnet",
        "model.image.depth=18",
        "model.image.pretrained=''",
        "model.image.fpn_channels=16",
        "model.image.checkpointing=false",
        "model.voxel.feat_channels=[8, 8]",
        "model.voxel.fusion_mid_channels=8",
        "model.voxel.fusion_out_channels=8",
        "model.backbone.in_planes=8",
        "model.backbone.planes=[8, 16, 16, 32]",
        "model.backbone.blocks=[1, 1, 1, 1]",
        "model.backbone.se_reduction=4",
        "model.decoder.head_hidden=16",
        "model.fusion.embed_dim=16",
        "model.fusion.points=2",
        "model.fusion.final_channels=8",
        "model.depth.mid_channels=16",
        "model.depth.bins=[1.0, 31.0, 1.0]",
        "loss.class_weights.type=none",
        "render.rays_per_view=512",
    ]
    sets += [f"{k}={v}" for k, v in overrides.items()]
    return load_config(None, sets)


@pytest.fixture()
def lidar_targets(synthetic_root):
    sem = scene_semantics()
    state = np.where(sem != FREE_LABEL, STATE_OCCUPIED, STATE_FREE).astype(np.uint8)
    for f in range(4):
        os.makedirs(synthetic_root / f"lidar_targets/scene-{f // 2:04d}", exist_ok=True)
        np.savez_compressed(
            synthetic_root / f"lidar_targets/scene-{f // 2:04d}/tok{f}.npz", state=state
        )
    return synthetic_root
