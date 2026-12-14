"""Time and memory of a config on a synthetic scene of full size. No dataset needed.

    python scripts/benchmark.py configs/minkocc_zero.yaml
    python scripts/benchmark.py configs/ablations/sparse_conv.yaml train.amp=true
    python scripts/benchmark.py configs/minkocc_zero.yaml --device cpu --steps 3

The scene is a road between two walls with a few cars, seen by a 32-beam
LiDAR (about 30k returns) and six cameras with random images. It measures

* one inference frame (batch 1), and the image encoder's share of it;
* one training step at ``data.batch_size`` with the losses of the config's
  last phase that do not need a teacher;
* one update of the neural map (``eval.neural_map``).

Random weights and random images: the numbers are costs, not accuracy. The
cost depends on how many voxels the decoder keeps, and an untrained decoder
keeps almost none or almost all. So its occupancy classifiers are overridden
to answer as trained ones would: occupied exactly where the scene is
(``--untrained-pruning`` turns that off).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minkocc.config import load_config  # noqa: E402
from minkocc.constants import FREE_LABEL, IGNORE_LABEL, OCC3D_CLASSES, SKY_LABEL  # noqa: E402
from minkocc.data import move_to_device  # noqa: E402
from minkocc.data.dataset import grid_spec_from_config, lidar_depth_map, sup2d_shape  # noqa: E402
from minkocc.eval.rayiou import cast  # noqa: E402
from minkocc.geometry import intrinsics_to_4x4, invert_pose  # noqa: E402
from minkocc.losses import Objective  # noqa: E402
from minkocc.models import MinkOcc  # noqa: E402
from minkocc.neural_map import SequenceFusion  # noqa: E402
from minkocc.targets import PooledOccupancy, build_targets  # noqa: E402

CAR, ROAD, WALL = (OCC3D_CLASSES.index(c) for c in ("car", "driveable_surface", "manmade"))
LIDAR = np.array([0.94, 0.0, 1.84])  # nuScenes LIDAR_TOP in the ego frame


def scene_semantics(grid) -> np.ndarray:
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in grid.shape], indexing="ij"), -1)
    x, y, z = np.moveaxis(grid.index_to_world(idx), -1, 0)
    sem = np.full(grid.shape, FREE_LABEL, np.uint8)
    sem[(z > -0.4) & (z < 0.0)] = ROAD
    sem[(np.abs(np.abs(y) - 15.0) < 0.4) & (z > 0.0) & (z < 5.0)] = WALL
    for cx, cy in ((8.0, -3.5), (-12.0, 3.5), (20.0, 3.5), (-25.0, -3.5), (5.0, 9.0)):
        sem[(np.abs(x - cx) < 2.3) & (np.abs(y - cy) < 1.0) & (z > 0.0) & (z < 1.6)] = CAR
    return sem


def lidar_points(sem: torch.Tensor, grid, rng) -> np.ndarray:
    """First hits of a 32-beam scan: (P, 4) x, y, z, intensity."""
    elev = np.deg2rad(np.linspace(-30.0, 10.0, 32))
    azim = np.deg2rad(np.arange(0.0, 360.0, 1.0 / 3.0))
    e, a = np.meshgrid(elev, azim, indexing="ij")
    dirs = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    label, depth = cast(sem, torch.tensor(LIDAR), torch.tensor(dirs, dtype=torch.float32), grid)
    hit = (label != FREE_LABEL).cpu().numpy()
    pts = LIDAR + dirs[hit] * depth.cpu().numpy()[hit, None]
    pts += rng.normal(0.0, 0.02, pts.shape)
    lo, hi = np.asarray(grid.range_min) + 1e-3, np.asarray(grid.range_max) - 1e-3
    pts = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]  # as the dataset crops
    return np.concatenate([pts, rng.uniform(0, 1, (len(pts), 1))], 1).astype(np.float32)


def cameras(cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V, 4, 4) img_from_grid at the network input size, cam_from_grid, (V, 3, 3) intrinsics."""
    oh, ow = cfg.data.original_image_size
    h, w = cfg.data.image_size
    k = np.array([[1266.0, 0.0, ow / 2], [0.0, 1266.0, oh / 2], [0.0, 0.0, 1.0]])
    scale = np.diag([w / ow, h / oh, 1.0, 1.0])
    img, cam, intr = [], [], []
    for yaw in np.deg2rad([0.0, -55.0, 55.0, 180.0, 110.0, -110.0])[: len(cfg.data.cameras)]:
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        down = np.array([0.0, 0.0, -1.0])
        grid_from_cam = np.eye(4)
        grid_from_cam[:3, :3] = np.stack([np.cross(down, forward), down, forward], axis=1)
        grid_from_cam[:3, 3] = [1.5 * math.cos(yaw), 1.5 * math.sin(yaw), 1.5]
        cam.append(invert_pose(grid_from_cam))
        img.append(scale @ intrinsics_to_4x4(k) @ cam[-1])
        intr.append(k)
    return np.stack(img), np.stack(cam), np.stack(intr)


def make_batch(cfg, batch_size: int, seed: int = 0) -> dict:
    grid = grid_spec_from_config(cfg)
    rng = np.random.default_rng(seed)
    sem = scene_semantics(grid)
    img_from_grid, cam_from_grid, intrinsics = cameras(cfg)
    views = len(img_from_grid)
    h, w = cfg.data.image_size
    h2, w2 = sup2d_shape(cfg.data)
    points = [lidar_points(torch.from_numpy(sem), grid, rng) for _ in range(batch_size)]
    occupied = sem != FREE_LABEL
    state = occupied.astype(np.uint8)
    state[rng.uniform(size=sem.shape) < 0.3] = 255  # unknown, as behind occluders
    state[occupied] = 1
    votes = np.where(occupied, sem, np.where(state == 0, FREE_LABEL, IGNORE_LABEL)).astype(np.uint8)
    depth_stride = 2 ** (cfg.model.depth.level + 2)

    def stack(a, dtype=None):
        t = torch.from_numpy(np.stack([a] * batch_size))
        return t if dtype is None else t.to(dtype)

    labels = rng.choice([ROAD, WALL, CAR, SKY_LABEL], size=(views, h2, w2)).astype(np.uint8)
    batch = {
        "points": [torch.from_numpy(p) for p in points],
        "images": torch.randn(batch_size, views, 3, h, w),
        "img_from_grid": stack(img_from_grid, torch.float32),
        "cam_from_grid": stack(cam_from_grid, torch.float32),
        "intrinsics": stack(intrinsics, torch.float32),
        "grid_from_ego": stack(np.eye(4), torch.float32),
        "global_from_grid": stack(np.eye(4)),
        "lidar_origin": stack(LIDAR, torch.float32),
        "occ3d_semantics": stack(np.full(grid.shape, FREE_LABEL, np.uint8)),
        "occ3d_mask_camera": stack(np.zeros(grid.shape, bool)),
        "occ3d_mask_lidar": stack(np.zeros(grid.shape, bool)),
        "lidar_state": stack(state),
        "lidar_semantics": stack(votes),
        "sup2d_label": stack(labels),
        "sup2d_conf": stack(np.ones((views, h2, w2), np.float32)),
        "has_sup2d": stack(np.ones(views, bool)),
        "depth_target": torch.from_numpy(
            np.stack(
                [lidar_depth_map(p[:, :3], img_from_grid, (h, w), depth_stride) for p in points]
            )
        ),
        "index": torch.arange(batch_size),
        "token": [f"bench{i}" for i in range(batch_size)],
        "scene": ["bench"] * batch_size,
        "timestamp": torch.arange(batch_size, dtype=torch.float64) * 0.5,
    }
    for key in ("has_lidar", "has_lidar_semantics"):
        batch[key] = torch.ones(batch_size, dtype=torch.bool)
    for key in ("is_labelled", "has_occ3d"):
        batch[key] = torch.zeros(batch_size, dtype=torch.bool)
    if cfg.data.num_sweeps > 1:  # the time-lag channel of multi-sweep input
        batch["points"] = [torch.cat([p, torch.zeros(len(p), 1)], 1) for p in batch["points"]]
    return batch


class TrainedPruning(torch.nn.Module):
    """A decoder occupancy classifier that answers as a trained one would. The
    real classifier still runs and stays in the graph, so its cost is measured."""

    def __init__(self, classifier: torch.nn.Module, occupied: torch.Tensor):
        super().__init__()
        self.classifier = classifier
        self.occupied = PooledOccupancy(occupied)

    def forward(self, x):
        y = self.classifier(x)
        answer = torch.where(self.occupied(x.coords, x.stride), 4.0, -4.0)
        return y.replace_feats(y.feats * 0 + answer[:, None].to(y.feats.dtype))


def timed(fn, steps: int, device: torch.device) -> tuple[float, float]:
    """Median milliseconds of ``fn`` over ``steps`` calls (after 2 warm-up
    calls), and the peak GPU memory in GiB."""
    cuda = device.type == "cuda"
    for _ in range(2):
        fn()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
    return float(np.median(times)) * 1e3, peak


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--untrained-pruning", action="store_true", help="keep the random occupancy classifiers"
    )
    args = parser.parse_intermixed_args(argv)
    cfg = load_config(args.config, [*args.overrides, "model.image.pretrained=''"])
    if cfg.classes.names != OCC3D_CLASSES:
        raise SystemExit(
            "the synthetic scene uses Occ3D's classes: run it with the default `classes`"
        )
    device = torch.device(args.device)
    amp = torch.float16 if cfg.train.amp and device.type == "cuda" else None
    torch.manual_seed(0)
    model = MinkOcc(cfg).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    phase = dataclasses.replace(cfg.train.phases[-1], teacher=False, occ3d=False)
    objective = Objective(cfg, model.grid, None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=amp is not None)
    one = move_to_device(make_batch(cfg, 1), device)
    batch = move_to_device(make_batch(cfg, cfg.data.batch_size), device)
    if not args.untrained_pruning:
        occupied = batch["lidar_state"] == 1
        dec = model.decoder
        dec.cls = torch.nn.ModuleList(TrainedPruning(c, occupied) for c in dec.cls)
        dec.final_cls = TrainedPruning(dec.final_cls, occupied)
    print(f"{args.config}: {params:.1f} M parameters, {len(one['points'][0])} LiDAR points,")
    print(f"  {one['images'].shape[1]} cameras at {tuple(one['images'].shape[-2:])}, {device}")

    def autocast():
        return torch.autocast(device.type, dtype=amp or torch.float32, enabled=amp is not None)

    voxels = []

    def infer():
        with torch.no_grad(), autocast():
            voxels.append(len(model(one).coords))

    def encode_images():
        with torch.no_grad(), autocast():
            model.image_encoder(one["images"].flatten(0, 1))

    def train_step():
        targets = build_targets(batch, phase, cfg.data.ignore_unobserved)
        with autocast():
            out = model(batch, occupied_target=targets.occupied)
            loss = sum(objective(out, batch, targets, phase).values())
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    model.eval()
    ms, peak = timed(infer, args.steps, device)
    scene = int((one["lidar_state"] == 1).sum())
    print(
        f"inference, 1 frame:     {ms:7.1f} ms   {peak:5.2f} GiB   {voxels[-1]} voxels kept "
        f"({100 * voxels[-1] / scene:.0f}% of the {scene} occupied in the scene)"
    )
    if model.image_encoder is not None:
        print(f"  of which images:      {timed(encode_images, args.steps, device)[0]:7.1f} ms")
    with torch.no_grad(), autocast():
        out = model(one)
    fusion = SequenceFusion(model.grid, cfg.eval.neural_map, device, classes=cfg.classes)
    ms, _ = timed(lambda: fusion.step(out, one), args.steps, device)
    print(f"neural map, 1 frame:    {ms:7.1f} ms   map {tuple(fusion.map.shape)}")
    model.train()
    ms, peak = timed(train_step, args.steps, device)
    losses = ", ".join(k for k in ("lidar", "lidar_semantics", "render") if getattr(phase, k))
    print(
        f"training step, batch {cfg.data.batch_size}: {ms:7.1f} ms   {peak:5.2f} GiB   "
        f"({'fp16' if amp else 'fp32'}; {losses})"
    )


if __name__ == "__main__":
    main()
