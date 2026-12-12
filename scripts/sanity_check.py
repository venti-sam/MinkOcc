"""The guideline's two alignment checks on real data (gaps #1-#5).

    python scripts/sanity_check.py configs/minkocc_zero.yaml --num-frames 8 --out-dir work_dirs/sanity
    python scripts/sanity_check.py configs/minkocc_zero.yaml --augment     # through the augmentation path
    python scripts/sanity_check.py configs/labelled/semi10.yaml            # against Occ3D instead of the voted LiDAR targets

Through the same dataset code that feeds training, against a 3D reference:
Occ3D on labelled frames, or (``--reference lidar``, the default when the
split has no labelled frames) the voted LiDAR targets of
``scripts/build_lidar_targets.py --semantics``:

1. LiDAR vs the reference: the fraction of LiDAR points that fall in
   occupied reference voxels, at the true alignment and with the points
   shifted by one voxel. If the grid is aligned, the zero shift scores
   clearly best. (The LiDAR targets are built from the same points, so
   against them this checks the dataset's transforms and flips, not the
   Occ3D grid.)
2. The reference rendered into every camera vs the 2D pseudo-labels:
   per-pixel agreement where both have a class, plus an overlay image per
   camera (image with LiDAR projected by the fusion matrix | pseudo-labels |
   rendered reference). The overlay needs no labels at all.

Synthetic versions of both checks run in tests/test_alignment.py.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch

from minkocc.config import load_config
from minkocc.constants import IGNORE_LABEL, SKY_LABEL, STATE_OCCUPIED
from minkocc.data import NuScenesOccDataset, grid_spec_from_config
from minkocc.data.augment import IMAGENET_MEAN, IMAGENET_STD
from minkocc.geometry import pixel_rays, project_points, scale_intrinsics
from minkocc.rendering import render_rays

SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def reference_grid(sample: dict, reference: str, free: int) -> np.ndarray:
    """(X, Y, Z) uint8 class per voxel: ``free`` where empty, IGNORE_LABEL
    where occupied without a class (unsure votes)."""
    if reference == "occ3d":
        return sample["occ3d_semantics"]
    occupied = sample["lidar_state"] == STATE_OCCUPIED
    out = np.full(occupied.shape, free, np.uint8)
    out[occupied] = sample["lidar_semantics"][occupied]
    return out


def lidar_overlap(sem: np.ndarray, sample: dict, grid, free: int) -> dict[tuple[int, int], float]:
    ijk = grid.world_to_index(sample["points"][:, :3])
    out = {}
    for dx, dy in SHIFTS:
        q = ijk + np.array([dx, dy, 0])
        ok = grid.in_bounds(q)
        hit = sem[q[ok, 0], q[ok, 1], q[ok, 2]] != free
        out[(dx, dy)] = float(hit.mean()) if ok.any() else float("nan")
    return out


def render_reference(
    ref: np.ndarray, sample: dict, view: int, grid, downsample: int, device, free: int
) -> np.ndarray:
    sem = torch.from_numpy(ref.astype(np.int64)).to(device)
    occ = torch.nonzero(sem != free)
    cls = sem[occ[:, 0], occ[:, 1], occ[:, 2]]
    known = cls < free  # occupied voxels without a class block rays but have no colour
    probs = torch.zeros(len(occ), free, device=device)
    probs[known] = torch.nn.functional.one_hot(cls[known], free).float()
    h, w = sample["sup2d_label"].shape[1:]
    vv, uu = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    uv = torch.stack([uu.flatten(), vv.flatten()], 1).float()
    k = (
        scale_intrinsics(torch.from_numpy(sample["intrinsics"][view]).double(), downsample)
        .float()
        .to(device)
    )
    o, d = pixel_rays(torch.from_numpy(sample["cam_from_grid"][view]).to(device), k, uv)
    res = render_rays(
        o, d, occ, torch.full((len(occ),), 0.999, device=device), probs, grid, step=0.1
    )
    label = torch.where(
        res.coverage > 0.5,
        res.class_mass.argmax(1),
        torch.full_like(res.coverage, SKY_LABEL).long(),
    )
    unsure = (res.coverage > 0.5) & (res.class_mass.sum(1) < 0.5 * res.coverage)
    label = torch.where(unsure, torch.full_like(label, IGNORE_LABEL), label)
    return label.reshape(h, w).cpu().numpy().astype(np.uint8)


def colorize(label: np.ndarray, palette: np.ndarray) -> np.ndarray:
    lut = np.zeros((256, 3), np.uint8)
    lut[: len(palette)] = palette
    lut[SKY_LABEL] = (135, 206, 235)
    lut[IGNORE_LABEL] = (40, 40, 40)
    return lut[label]


def lidar_overlay(sample: dict, view: int) -> np.ndarray:
    img = sample["images"][view].transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img, 0, 255).astype(np.uint8).copy()
    uv, depth = project_points(
        torch.from_numpy(sample["img_from_grid"][view]), torch.from_numpy(sample["points"][:, :3])
    )
    uv, depth = uv.numpy(), depth.numpy()
    h, w = img.shape[:2]
    ok = (depth > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    colors = cv2.applyColorMap(
        np.clip(depth[ok] * 255 / 50, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET
    )[:, 0]
    for (u, v), c in zip(uv[ok].astype(int), colors[:, ::-1]):
        cv2.circle(img, (int(u), int(v)), 1, tuple(int(x) for x in c), -1)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument(
        "--augment", action="store_true", help="apply training augmentation (with BEV flips)"
    )
    parser.add_argument("--out-dir", default="work_dirs/sanity")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reference",
        choices=["auto", "occ3d", "lidar"],
        default="auto",
        help="3D labels to check against: Occ3D, or the voted LiDAR targets "
        "(auto: Occ3D if the split has labelled frames)",
    )
    args = parser.parse_intermixed_args()

    cfg = load_config(args.config, args.overrides)
    grid = grid_spec_from_config(cfg)
    ds = NuScenesOccDataset(
        cfg, "train", augment=args.augment, load_sup2d=True, load_lidar_targets=True
    )
    reference = args.reference
    if reference == "auto":
        reference = "occ3d" if len(ds.labelled_indices) else "lidar"
    if reference == "occ3d":
        pool = ds.labelled_indices
        if len(pool) == 0:
            raise SystemExit("no labelled frames in this split: use --reference lidar")
    else:
        pool = np.array(
            [i for i in range(len(ds)) if os.path.exists(ds.lidar_target_path(ds.infos[i]))]
        )
        if len(pool) == 0:
            raise SystemExit(
                f"no LiDAR targets under {cfg.data.lidar_target_dir}: "
                "run scripts/build_lidar_targets.py --semantics first"
            )
    print(f"reference: {'Occ3D' if reference == 'occ3d' else 'voted LiDAR targets'}")
    rng = np.random.default_rng(args.seed)
    frames = rng.choice(pool, size=min(args.num_frames, len(pool)), replace=False)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    free, palette = cfg.classes.free_label, cfg.classes.palette()
    overlaps, agree_num, agree_den = [], 0, 0
    for n, idx in enumerate(frames):
        s = ds[int(idx)]
        ref = reference_grid(s, reference, free)
        ov = lidar_overlap(ref, s, grid, free)
        overlaps.append([ov[k] for k in SHIFTS])
        print(
            f"[{n + 1}/{len(frames)}] {s['token']}: LiDAR in occupied voxels "
            + ", ".join(f"{k}: {v:.3f}" for k, v in ov.items())
        )
        for v, cam in enumerate(cfg.data.cameras):
            if not s["has_sup2d"][v]:
                print(f"   {cam}: no pseudo-labels")
                continue
            rendered = render_reference(
                ref, s, v, grid, cfg.data.sup2d_downsample, args.device, free
            )
            pseudo = s["sup2d_label"][v]
            both = (pseudo < free) & (rendered < free)
            agree = int((pseudo[both] == rendered[both]).sum())
            agree_num, agree_den = agree_num + agree, agree_den + int(both.sum())
            print(
                f"   {cam}: rendered reference vs pseudo-labels agree on {agree / max(both.sum(), 1):.3f} of {both.sum()} pixels"
            )
            panels = [lidar_overlay(s, v)]
            hw = panels[0].shape[1::-1]
            panels += [
                cv2.resize(colorize(x, palette), hw, interpolation=cv2.INTER_NEAREST)
                for x in (pseudo, rendered)
            ]
            cv2.imwrite(
                os.path.join(args.out_dir, f"{s['token']}_{cam}.jpg"),
                cv2.cvtColor(np.concatenate(panels, axis=0), cv2.COLOR_RGB2BGR),
            )
    mean = np.nanmean(np.asarray(overlaps), axis=0)
    print(
        "\nmean LiDAR-in-occupied by shift (voxels): "
        + ", ".join(f"{k}: {v:.3f}" for k, v in zip(SHIFTS, mean))
    )
    if not mean[0] >= mean[1:].max():
        print(
            "WARNING: a shifted grid fits the LiDAR better than the unshifted one: check the alignment"
        )
    if agree_den:
        print(f"rendered reference vs pseudo-labels: {agree_num / agree_den:.3f} pixel agreement")
    print(f"overlays in {args.out_dir}")


if __name__ == "__main__":
    main()
