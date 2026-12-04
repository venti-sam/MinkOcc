"""End-to-end alignment checks through the real dataset code (gaps #1-#5).

These are the guideline's two sanity tests, on synthetic data with known
geometry: (1) LiDAR voxelised into the grid overlaps the occupancy labels,
(2) labels rendered into the camera match the 2D pseudo-labels. A third test
checks that point-image fusion samples the right pixel after augmentation.
Run ``scripts/sanity_check.py`` for the same checks on real nuScenes data.
"""

import os

import numpy as np
import pytest
import torch

from minkocc.constants import FREE_LABEL, SKY_LABEL
from minkocc.data import NuScenesOccDataset, collate
from minkocc.data.augment import IMAGENET_MEAN, IMAGENET_STD
from minkocc.geometry import (
    apply_transform,
    invert_pose,
    pixel_rays,
    project_points,
    scale_intrinsics,
)
from minkocc.rendering import render_rays

from .conftest import CAM2EGO, GRID, IMG_HW, K, make_test_config


def _dataset(root, augment, **over):
    cfg = make_test_config(root, **over)
    return NuScenesOccDataset(cfg, "train", augment=augment, load_sup2d=True), cfg


@pytest.mark.parametrize("augment,seed", [(False, 0), (True, 1), (True, 2), (True, 3)])
def test_lidar_lands_in_occupied_voxels(synthetic_root, augment, seed):
    ds, _ = _dataset(
        synthetic_root,
        augment,
        **{"data.augment.bev_flip_y_prob": 0.5, "data.augment.bev_flip_x_prob": 0.5},
    )
    torch.manual_seed(seed)
    s = ds[0]
    assert s["has_occ3d"]
    ijk = GRID.world_to_index(s["points"][:, :3])
    hit = s["occ3d_semantics"][ijk[:, 0], ijk[:, 1], ijk[:, 2]] != FREE_LABEL
    assert hit.mean() == 1.0
    occ = np.argwhere(s["occ3d_semantics"] != FREE_LABEL)
    seen = set(map(tuple, ijk.tolist()))
    assert np.mean([tuple(c) in seen for c in occ.tolist()]) > 0.95


@pytest.mark.parametrize("seed", range(10))
def test_fusion_projection_samples_the_right_pixel(synthetic_root, seed):
    ds, cfg = _dataset(
        synthetic_root,
        True,
        **{
            "data.augment.photometric.prob": 0.0,
            "data.augment.bev_flip_y_prob": 0.5,
            "data.augment.resize_range": [-0.05, 0.05],
        },
    )
    torch.manual_seed(seed)
    s = ds[0]
    img = s["images"][0].transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN  # RGB, 0-255
    pts = torch.from_numpy(s["points"][:, :3])
    uv, depth = project_points(torch.from_numpy(s["img_from_grid"][0]), pts)
    h, w = img.shape[:2]
    uf, vf = uv[:, 0].numpy().astype(np.float64), uv[:, 1].numpy().astype(np.float64)
    # Independent path: grid -> ego -> camera -> original pixel.
    ego = apply_transform(
        invert_pose(s["grid_from_ego"].astype(np.float64)), s["points"][:, :3].astype(np.float64)
    )
    cam = apply_transform(invert_pose(CAM2EGO), ego)
    pix = cam @ K.T
    u_orig, v_orig = pix[:, 0] / pix[:, 2], pix[:, 1] / pix[:, 2]
    in_orig = (
        (cam[:, 2] > 0.5)
        & (u_orig > 1)
        & (u_orig < IMG_HW[1] - 2)
        & (v_orig > 1)
        & (v_orig < IMG_HW[0] - 2)
    )
    ok = in_orig & (depth.numpy() > 0.5) & (uf >= 1) & (uf < w - 2) & (vf >= 1) & (vf < h - 2)
    assert ok.sum() > 100
    # The image's red channel stores the original pixel column (truncated to uint8,
    # so it reads 0-1 units low). Sample it bilinearly at the projected position.
    expected_red = u_orig[ok] * 255 / (IMG_HW[1] - 1)
    got_red = _bilinear(img[..., 0], uf[ok], vf[ok])
    err = expected_red - got_red
    # Truncation plus the warp's own rounding keep the error within about
    # [-0.5, 1.5] red units; one augmented pixel is ~1.6 units here.
    assert -0.5 < np.median(err) < 1.0
    assert np.percentile(np.abs(err), 99) < 1.6


def _bilinear(channel, u, v):
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = u - u0, v - v0
    c = channel.astype(np.float64)
    top = c[v0, u0] * (1 - du) + c[v0, u0 + 1] * du
    bottom = c[v0 + 1, u0] * (1 - du) + c[v0 + 1, u0 + 1] * du
    return top * (1 - dv) + bottom * dv


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rendered_labels_match_pseudo_labels(synthetic_root, seed):
    ds, cfg = _dataset(
        synthetic_root,
        True,
        **{"data.augment.bev_flip_y_prob": 0.5, "data.augment.bev_flip_x_prob": 0.5},
    )
    torch.manual_seed(seed)
    s = ds[1]
    assert s["has_sup2d"].all()
    sem = torch.from_numpy(s["occ3d_semantics"].astype(np.int64))
    occ = torch.nonzero(sem != FREE_LABEL)
    probs = torch.nn.functional.one_hot(sem[occ[:, 0], occ[:, 1], occ[:, 2]], FREE_LABEL).float()
    label = torch.from_numpy(s["sup2d_label"][0])
    h, w = label.shape
    vv, uu = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    uv = torch.stack([uu.flatten(), vv.flatten()], 1).float()
    kd = scale_intrinsics(
        torch.from_numpy(s["intrinsics"][0]).double(), cfg.data.sup2d_downsample
    ).float()
    o, d = pixel_rays(torch.from_numpy(s["cam_from_grid"][0]), kd, uv)
    res = render_rays(o, d, occ, torch.full((len(occ),), 0.999), probs, GRID, step=0.05)
    rendered = torch.where(
        res.coverage > 0.5,
        res.class_mass.argmax(1),
        torch.full_like(res.coverage, SKY_LABEL).long(),
    )
    agree = (rendered == label.flatten().long()).float().mean().item()
    assert agree > 0.95


def test_collate_and_masks(synthetic_root):
    ds, _ = _dataset(synthetic_root, True)
    batch = collate([ds[0], ds[2]])
    assert batch["images"].shape[:2] == (2, 1)
    assert batch["has_occ3d"].tolist() == ds.labelled[[0, 2]].tolist()
    # Unlabelled frames carry no Occ3D labels at all.
    for b, lab in enumerate(batch["has_occ3d"].tolist()):
        if not lab:
            assert (batch["occ3d_semantics"][b] == FREE_LABEL).all()
            assert not batch["occ3d_mask_camera"][b].any()


def test_sanity_check_script_on_synthetic_data(synthetic_root, tmp_path):
    import subprocess
    import sys

    import yaml

    cfg = make_test_config(synthetic_root, **{"data.augment.bev_flip_x_prob": 0.5})
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "sanity_check.py")
    out = subprocess.run(
        [
            sys.executable,
            script,
            str(path),
            "--augment",
            "--num-frames",
            "2",
            "--out-dir",
            str(tmp_path / "o"),
            "--device",
            "cpu",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "WARNING" not in out
    agreement = float(out.split("pseudo-labels: ")[-1].split()[0])
    assert agreement > 0.95
    assert len(os.listdir(tmp_path / "o")) == 2


def test_points_at_the_grid_boundary_stay_inside_after_jitter(synthetic_root):
    """Regression: jitter used to run after the crop, so points near the grid
    boundary (the 5.4 m ceiling, the +-40 m edges) left the grid and the voxel
    encoder raised on the first real batch."""
    import numpy as np
    import torch

    from minkocc.data import NuScenesOccDataset

    from .conftest import GRID, make_test_config

    cfg = make_test_config(synthetic_root, **{"data.augment.point_jitter_std": 0.2})
    ds = NuScenesOccDataset(cfg, "train", augment=True, load_sup2d=False, load_lidar_targets=False)
    lo, hi = np.asarray(GRID.range_min), np.asarray(GRID.range_max)
    rng = np.random.default_rng(0)
    xyz = rng.uniform(lo, hi, size=(4000, 3))
    axis = rng.integers(0, 3, len(xyz))
    side = rng.random(len(xyz)) < 0.5
    rows = np.arange(len(xyz))
    xyz[rows, axis] = np.where(
        side, hi[axis] - rng.uniform(0, 0.02, len(xyz)), lo[axis] + rng.uniform(0, 0.02, len(xyz))
    )
    xyz[:8] = hi - 1e-6  # float32 rounds these to the boundary itself
    pts = np.concatenate([xyz, np.zeros((len(xyz), 1))], 1).astype(np.float32)
    ds.load_points = lambda info: pts.copy()
    for _ in range(10):
        p = torch.from_numpy(ds[0]["points"][:, :3])
        assert len(p) > 0
        assert GRID.in_bounds(GRID.world_to_index(p)).all()
