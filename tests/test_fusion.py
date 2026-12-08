"""Deformable camera attention, the depth head and its LiDAR depth targets."""

import numpy as np
import pytest
import torch

from minkocc.config import DepthConfig, FusionConfig, PhaseConfig
from minkocc.data import NuScenesOccDataset, collate
from minkocc.data.dataset import lidar_depth_map
from minkocc.geometry import GridSpec, intrinsics_to_4x4, make_pose
from minkocc.losses import Objective, depth_loss
from minkocc.models import MinkOcc
from minkocc.models.fusion import (
    CameraContext,
    CameraFusionLayer,
    DeformableCameraAttention,
    depth_bin_centres,
    depth_cues,
)
from minkocc.sparse import SparseTensor
from minkocc.targets import build_targets

from .conftest import GRID, make_test_config

H, W = 32, 48
K = np.array([[40.0, 0, 23.5], [0, 40.0, 15.5], [0, 0, 1]])
FORWARD = make_pose([[0, -1, 0], [0, 0, -1], [1, 0, 0]], [0, 0, 0])  # camera z along grid +x
BACKWARD = make_pose([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], [0, 0, 0])  # camera z along grid -x


def _img_from_grid(*poses):
    k4 = intrinsics_to_4x4(K)
    return torch.from_numpy(np.stack([k4 @ p for p in poses])).float()


def _coord_map(stride):
    """Each cell holds the input-pixel position (u, v) of its centre."""
    ys, xs = torch.meshgrid(torch.arange(H // stride), torch.arange(W // stride), indexing="ij")
    return torch.stack([(xs + 0.5) * stride - 0.5, (ys + 0.5) * stride - 0.5]).float()


def _expected_uv(pts):
    cam = pts @ torch.from_numpy(FORWARD[:3, :3]).float().T
    return (cam @ torch.from_numpy(K).float().T)[:, :2] / cam[:, 2:]


def test_deformable_attention_samples_the_projected_pixel_and_averages_cameras():
    cfg = FusionConfig(embed_dim=2, heads=1, points=1, levels=(0, 1))
    grid = GridSpec((-20.0, -20.0, -5.0), 0.4, (100, 100, 25))
    attn = DeformableCameraAttention(2, 2, 2, grid, cfg, depth_aware=False)
    with torch.no_grad():  # identity value / output maps, no offsets, uniform weights
        for conv in attn.value_proj:
            conv.weight.copy_(torch.eye(2)[:, :, None, None])
            conv.bias.zero_()
        attn.offsets.bias.zero_()
        attn.out.weight.copy_(torch.eye(2))
        attn.out.bias.zero_()
    # Three views: forward (u, v), backward (a constant it must never see) and
    # a second forward camera whose features are (u + 10, v + 10).
    feats = [
        torch.stack([_coord_map(s), torch.full_like(_coord_map(s), 1000.0), _coord_map(s) + 10])
        for s in (4, 8)
    ]
    ctx = CameraContext(feats, _img_from_grid(FORWARD, BACKWARD, FORWARD)[None], (H, W))
    pts = torch.tensor([[10.0, 1.0, 0.5], [8.0, -2.0, -1.0], [12.0, 3.0, 2.0], [0.05, 0.0, 0.0]])
    coords = torch.zeros(4, 4, dtype=torch.long)
    out = attn(torch.randn(4, 2), coords, 1, ctx, ref_xyz=pts)
    # Mean of the two forward cameras at the projected pixel, on both levels.
    torch.testing.assert_close(out[:3], _expected_uv(pts[:3]) + 5.0, atol=1e-3, rtol=0)
    assert (out[3] == 0).all()  # in front of no camera: no image features


def test_fusion_layer_starts_as_the_identity():
    cfg = FusionConfig(embed_dim=8, heads=2, points=2, levels=(0,))
    layer = CameraFusionLayer(6, 4, GRID, cfg, depth_aware=False)
    feats = [torch.randn(1, 4, H // 4, W // 4)]
    ctx = CameraContext(feats, _img_from_grid(FORWARD)[None], (H, W))
    coords = torch.tensor([[0, 40, 32, 8], [0, 50, 30, 8]])
    x = SparseTensor(coords, torch.randn(2, 6), 1, 1)
    y = layer(x, ctx)
    torch.testing.assert_close(y.feats, x.feats)
    y.feats.sum().backward()
    assert layer.attn.out.weight.grad.abs().sum() > 0  # but it learns


def test_depth_cues_split_surface_and_front():
    cfg = DepthConfig(bins=(1.0, 61.0, 0.5))
    centres = depth_bin_centres(cfg)
    d = len(centres)

    def one_hot(metres):
        p = torch.zeros(1, d)
        p[0, int((metres - 1.0) / 0.5)] = 1.0
        return p

    depth = torch.tensor([10.25])
    s, f = depth_cues(one_hot(10.25), depth, 0.2, centres, 0.5)  # the surface is the voxel
    assert s.item() == pytest.approx(1.0) and f.item() == 0.0
    s, f = depth_cues(one_hot(5.25), depth, 0.2, centres, 0.5)  # an occluder in front
    assert s.item() == 0.0 and f.item() == pytest.approx(1.0)
    s, f = depth_cues(one_hot(20.25), depth, 0.2, centres, 0.5)  # the surface is behind
    assert s.item() == 0.0 and f.item() == 0.0
    prob = torch.rand(64, d).softmax(1)
    s, f = depth_cues(prob, torch.rand(64) * 50 + 2, 0.8, centres, 0.5)
    assert ((s >= 0) & (f >= 0) & (s + f <= 1 + 1e-5)).all()


def test_lidar_depth_map_keeps_the_nearest_return():
    m = _img_from_grid(FORWARD).numpy()
    ray = np.array([10.0, 1.0, 0.5])
    pts = np.stack(
        [
            ray,
            ray * 2.0,  # same pixel, farther: hidden
            [10.0, 30.0, 0.0],  # outside the image
            [-10.0, 1.0, 0.5],  # behind the camera
        ]
    )
    out = lidar_depth_map(pts, m, (H, W), 8)
    assert out.shape == (1, 4, 6)
    u, v = _expected_uv(torch.tensor(ray[None]).float())[0].tolist()
    assert out[0, int((v + 0.5) // 8), int((u + 0.5) // 8)] == pytest.approx(10.0)
    assert (out > 0).sum() == 1


def test_depth_loss_prefers_the_right_bin():
    bins = (1.0, 31.0, 1.0)
    target = torch.zeros(1, 1, 2, 3)
    target[0, 0, 0, 0] = 4.5  # bin 3
    target[0, 0, 1, 2] = 40.0  # out of range: ignored
    right = torch.zeros(1, 30, 2, 3)
    right[:, 3] = 10.0
    wrong = torch.zeros(1, 30, 2, 3)
    wrong[:, 7] = 10.0
    assert depth_loss(right, target, bins) < 0.01 < depth_loss(wrong, target, bins)
    assert depth_loss(right, torch.zeros_like(target), bins) == 0.0
    with pytest.raises(ValueError, match="model.depth.level"):
        depth_loss(right, torch.zeros(1, 1, 3, 3), bins)


def test_dataset_depth_targets_and_gradients(synthetic_root):
    cfg = make_test_config(synthetic_root)
    ds = NuScenesOccDataset(cfg, "train", augment=False, load_sup2d=True)
    sample = ds[0]
    target = sample["depth_target"]
    assert target.shape == (1, 11, 20)  # 88 x 160 input, stride 8
    assert (target > 0).mean() > 0.2
    # The car's front face (x = 6 m, camera at x = 1.5 m) is the nearest
    # surface where the car's centre projects.
    q = sample["img_from_grid"][0].astype(np.float64) @ np.array([8.0, -2.0, 0.0, 1.0])
    u, v = q[0] / q[2], q[1] / q[2]
    assert 4.3 < target[0, int((v + 0.5) // 8), int((u + 0.5) // 8)] < 5.0
    assert "depth_target" not in NuScenesOccDataset(cfg, "val")[0]

    torch.manual_seed(0)
    batch = collate([ds[0], ds[1]])
    model = MinkOcc(cfg).train()
    phase = PhaseConfig(occ3d=True, lidar=False, render=False)
    targets = build_targets(batch, phase)
    out = model(batch, occupied_target=targets.occupied)
    assert out.depth_logits.shape[-2:] == target.shape[-2:]
    losses = Objective(cfg, GRID, None)(out, batch, targets, phase)
    assert losses["depth"] > 0
    sum(losses.values()).backward()
    # The stride-8 camera attention lives in the dense bottleneck's layers.
    stride8 = model.decoder.bottleneck.layers[0].camera
    for module in (model.depth_head, model.input_fusion, stride8, model.final_fusion):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_point_fusion_without_depth_still_builds(synthetic_root):
    cfg = make_test_config(
        synthetic_root, **{"model.fusion.type": "point", "model.depth.enabled": False}
    )
    ds = NuScenesOccDataset(cfg, "train", augment=False, load_sup2d=False)
    sample = ds[0]
    assert "depth_target" not in sample
    model = MinkOcc(cfg)
    assert model.input_fusion is None and model.depth_head is None and model.final_fusion is None
    out = model(collate([sample]))
    assert out.depth_logits is None
