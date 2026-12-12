"""The 3D neural map: fusing single-frame predictions over time."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from minkocc.config import NeuralMapConfig
from minkocc.constants import FREE_LABEL, OCC3D_CLASSES
from minkocc.data import NuScenesOccDataset, collate
from minkocc.eval import build_val_loader, evaluate, format_metrics
from minkocc.models import OccOutput
from minkocc.neural_map import UNKNOWN, NeuralMap, Observation, frame_observation, pwta
from minkocc.taxonomy import OCC3D

from .conftest import GRID, LIDAR2EGO, make_test_config

CAR, WALL = OCC3D_CLASSES.index("car"), OCC3D_CLASSES.index("manmade")
# Far from the global origin, like nuScenes, and off the cell lattice.
BASE = (1000.1, -2000.3)


def pose(x=0.0, y=0.0, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:2, 3] = [BASE[0] + x, BASE[1] + y]
    return m


def empty(cfg):
    return Observation(
        torch.full(GRID.shape, UNKNOWN, dtype=torch.uint8), torch.full(GRID.shape, cfg.init_var)
    )


def observe(cfg, *boxes):
    """Observation with ``(slices, label, variance)`` boxes."""
    obs = empty(cfg)
    for where, label, var in boxes:
        obs.label[where] = label
        obs.var[where] = var
    return obs


def test_pwta_follows_the_ame2_rule():
    cfg = NeuralMapConfig(stochastic=False)
    prior_label = torch.tensor([UNKNOWN, WALL, WALL, WALL, WALL], dtype=torch.uint8)
    prior_var = torch.tensor([1.0, 0.2, 0.2, 0.2, 0.2])
    obs_label = torch.tensor([CAR, CAR, CAR, CAR, UNKNOWN], dtype=torch.uint8)
    obs_var = torch.tensor([0.9, 0.02, 0.15, 0.25, 0.01])
    take, var = pwta(prior_label, prior_var, obs_label, obs_var, cfg)
    # nothing stored: taken; surer: taken; less sure: kept; not observed: kept
    assert take.tolist() == [True, True, True, False, False]
    # R_eff = max(R, tau_min * P): confidence builds up over frames, not at once
    torch.testing.assert_close(var[:3], torch.tensor([0.9, 0.1, 0.15]))

    cfg = NeuralMapConfig(stochastic=True)
    n = 20000
    prior_label = torch.full((n,), WALL, dtype=torch.uint8)
    obs_label = torch.full((n,), CAR, dtype=torch.uint8)
    generator = torch.Generator().manual_seed(0)

    def win_rate(p, r):
        take, _ = pwta(
            prior_label, torch.full((n,), p), obs_label, torch.full((n,), r), cfg, generator
        )
        return float(take.float().mean())

    assert abs(win_rate(0.2, 0.2) - 1 / 2) < 0.02  # equally sure: a coin flip
    assert abs(win_rate(0.2, 0.05) - 2 / 3) < 0.02  # R_eff = 0.1: (1/0.1) / (1/0.1 + 1/0.2)
    assert win_rate(0.2, 0.4) == 0.0  # R_eff >= valid_ratio * P: ignored
    assert win_rate(0.02, 0.035) > 0.3  # ... unless it is below valid_abs_var
    unknown = torch.full((n,), UNKNOWN, dtype=torch.uint8)
    take, _ = pwta(unknown, torch.ones(n), obs_label, torch.full((n,), 0.9), cfg, generator)
    assert take.all()  # a cell holding nothing always takes the observation


def test_map_keeps_what_a_later_frame_cannot_see():
    cfg = NeuralMapConfig(stochastic=False)
    m = NeuralMap(GRID, cfg, classes=OCC3D)
    assert m.shape == (96, 96, 24)  # the 64 x 64 grid at any heading, plus the margins
    wall = (slice(40, 42), slice(20, 30), slice(2, 6))
    road = (slice(10, 30), slice(20, 30), slice(0, 1))
    first = observe(cfg, (wall, WALL, 0.1), (road, FREE_LABEL, 0.2))
    fused, var = m.update(first, pose(), 0.0)
    assert torch.equal(fused, first.label)  # nothing stored yet: the frame itself
    assert float(var[wall].max()) == 0.5  # tau_min * init_var on first sight

    # Two metres (five voxels) further on, a frame that sees nothing at all.
    fused, var = m.update(empty(cfg), pose(x=2.0), 0.5)
    assert (fused[35:37, 20:30, 2:6] == WALL).all()
    assert int((fused == WALL).sum()) == 2 * 10 * 4
    assert (fused[5:25, 20:30, 0] == FREE_LABEL).all()
    assert int((fused == UNKNOWN).sum()) == fused.numel() - 80 - 200  # the third state
    # A surer frame replaces the wall's class; a less sure one does not.
    fused, _ = m.update(observe(cfg, ((35, 20, 2), CAR, 0.01)), pose(x=2.0), 0.5)
    assert fused[35, 20, 2] == CAR and fused[35, 21, 2] == WALL
    fused, _ = m.update(observe(cfg, ((35, 22, 2), CAR, 0.9)), pose(x=2.0), 0.5)
    assert fused[35, 22, 2] == WALL
    assert torch.equal(m.read(pose(x=2.0))[0], fused)


def test_map_is_world_aligned_under_rotation():
    cfg = NeuralMapConfig(stochastic=False)
    m = NeuralMap(GRID, cfg, classes=OCC3D)
    block = (slice(40, 46), slice(30, 36), slice(4, 8))
    obs = observe(cfg, (block, WALL, 0.1))
    m.update(obs, pose(), 0.0)
    # Seen from a pose turned by 30 degrees and moved: a voxel is in the block
    # exactly if its centre is, so the block is where it is in the world.
    there = pose(x=1.3, y=-0.7, yaw=math.radians(30))
    label, _ = m.read(there)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in GRID.shape], indexing="ij"), -1)
    centres = GRID.index_to_world(idx.reshape(-1, 3))
    in_first = (np.linalg.inv(pose()) @ there @ np.c_[centres, np.ones(len(centres))].T).T[:, :3]
    inside = GRID.world_to_index(in_first)
    lo, hi = np.array([40, 30, 4]), np.array([46, 36, 8])
    expected = np.all((inside >= lo) & (inside < hi), axis=1).reshape(GRID.shape)
    assert expected.sum() > 100
    assert np.array_equal((label == WALL).numpy(), expected)

    # A frame taken at an angle comes back as itself from update(); the copy
    # stored in the map is resampled once (nearest cell), so close but not equal.
    turned = NeuralMap(GRID, cfg, classes=OCC3D)
    fused, _ = turned.update(obs, there, 0.0)
    assert torch.equal(fused, obs.label)
    stored = turned.read(there)[0] == WALL
    truth = obs.label == WALL
    iou = float((stored & truth).sum() / (stored | truth).sum())
    assert 0.6 < iou < 1.0
    near = F.max_pool3d(truth[None, None].float(), 3, 1, 1)[0, 0] > 0
    assert not (stored & ~near).any()  # never more than one voxel off


def test_map_follows_the_vehicle():
    cfg = NeuralMapConfig(stochastic=False)
    m = NeuralMap(GRID, cfg, classes=OCC3D)
    wall = (slice(40, 42), slice(20, 30), slice(2, 6))
    m.update(observe(cfg, (wall, WALL, 0.1)), pose(), 0.0)
    start = m.origin.clone()
    for step in range(1, 6):  # 4 m forward in 0.8 m steps
        m.update(empty(cfg), pose(x=0.8 * step), 0.0)
    assert (m.origin - start).tolist() == [10, 0, 0]
    assert int((m.read(pose())[0] == WALL).sum()) == 80  # still at its place in the world
    m.update(empty(cfg), pose(x=100.0), 0.0)  # further than the map is wide: no overlap
    assert int((m.label != UNKNOWN).sum()) == 0
    m.update(observe(cfg, (wall, WALL, 0.1)), pose(), 0.0)
    m.update(empty(cfg), pose(x=18.0), 0.0)  # the wall is behind the grid but inside the map
    assert int((m.label == WALL).sum()) == 80
    assert int((m.read(pose(x=18.0))[0] == WALL).sum()) == 0
    assert int((m.read(pose())[0] == WALL).sum()) == 80  # looking back: still there
    m.reset()
    assert m.origin is None and int((m.read(pose())[0] != UNKNOWN).sum()) == 0


def test_movers_and_free_space_are_forgotten_and_statics_kept():
    cfg = NeuralMapConfig(stochastic=False, movable_growth=0.2, free_growth=0.1)
    m = NeuralMap(GRID, cfg, classes=OCC3D)
    car, wall, road = (30, 30, 3), (40, 30, 3), (20, 30, 3)
    obs = observe(cfg, (car, CAR, 0.1), (wall, WALL, 0.1), (road, FREE_LABEL, 0.2))
    m.update(obs, pose(), 10.0)

    def now():
        label, var = m.read(pose())
        return [int(label[c]) for c in (car, wall, road)], [
            float(var[c]) for c in (car, wall, road)
        ]

    assert now()[0] == [CAR, WALL, FREE_LABEL]
    m.update(empty(cfg), pose(), 11.0)  # one second later
    labels, var = now()
    assert labels == [CAR, WALL, FREE_LABEL]
    np.testing.assert_allclose(var, [0.7, 0.5, 0.6], atol=1e-6)
    m.update(empty(cfg), pose(), 13.0)
    assert now()[0] == [UNKNOWN, WALL, FREE_LABEL]  # the car may have driven off
    m.update(empty(cfg), pose(), 16.0)
    labels, var = now()
    assert labels == [UNKNOWN, WALL, UNKNOWN]  # ... and something may have driven in
    assert var[1] == 0.5  # static: kept as it was

    # A LiDAR ray through a voxel clears what was seen once, but not what
    # several frames agreed on.
    m = NeuralMap(GRID, cfg, classes=OCC3D)
    for _ in range(4):
        m.update(observe(cfg, (wall, WALL, 0.05)), pose(), 0.0)
    m.update(observe(cfg, (car, CAR, 0.05)), pose(), 0.0)
    through = observe(cfg, (car, FREE_LABEL, cfg.free_var), (wall, FREE_LABEL, cfg.free_var))
    fused, _ = m.update(through, pose(), 0.0)
    assert fused[car] == FREE_LABEL and fused[wall] == WALL


def test_frame_observation():
    cfg = NeuralMapConfig()
    coords = torch.tensor(
        [
            [0, 50, 32, 5],  # car, the network is sure
            [0, 45, 32, 5],  # wall, on the ray to the car
            [0, 40, 32, 5],  # free, on the ray
            [0, 40, 10, 5],  # free, off the ray
            [0, 99, 0, 0],  # outside the grid
            [1, 20, 20, 5],  # another sample
        ]
    )
    cls = torch.tensor([CAR, WALL, FREE_LABEL, FREE_LABEL, CAR, CAR])
    logits = F.one_hot(cls, 18).float() * 4.0
    conf = torch.tensor([3.0, 0.0, 0.0, 0.0, 3.0, 3.0])
    out = OccOutput(coords, logits, torch.ones(6), [], 2, None, conf)
    origin = torch.tensor([0.0, 0.2, 1.2])  # voxel (32, 32, 5)
    points = torch.tensor([[7.4, 0.2, 1.2, 0.0], [-3.0, 0.2, 1.2, 0.0]])  # voxels 50 and 24
    obs = frame_observation(out, 0, GRID, cfg, points, origin)
    row = obs.label[:, 32, 5]
    assert row[50] == CAR and row[45] == WALL
    assert obs.var[50, 32, 5] == 1 - torch.sigmoid(torch.tensor(3.0))
    assert obs.var[45, 32, 5] == 0.5
    # Crossed by a ray: free, up to the stop margin before each return.
    assert (row[26:45] == FREE_LABEL).all() and (row[46:49] == FREE_LABEL).all()
    assert (obs.var[26:45, 32, 5] == cfg.free_var).all()  # the ray is surer than the network
    assert row[24] == UNKNOWN and row[51] == UNKNOWN  # at and behind a return: not observed
    assert obs.label[40, 10, 5] == FREE_LABEL and obs.var[40, 10, 5] == 0.5
    assert int((obs.label != UNKNOWN).sum()) == int((row != UNKNOWN).sum()) + 1
    assert obs.label[20, 20, 5] == UNKNOWN  # the other sample's voxel

    # No LiDAR and no confidence head: the network's voxels, with the class probability.
    out = OccOutput(coords, logits, torch.ones(6), [], 2, None, None)
    obs = frame_observation(out, 1, GRID, cfg)
    assert int((obs.label != UNKNOWN).sum()) == 1 and obs.label[20, 20, 5] == CAR
    expected = 1 - logits[5].softmax(0)[CAR]
    torch.testing.assert_close(obs.var[20, 20, 5], expected)

    # With a confidence head, variance_from class_prob still takes the class probability.
    out = OccOutput(coords, logits, torch.ones(6), [], 2, None, conf)
    obs = frame_observation(out, 1, GRID, cfg, variance="class_prob")
    torch.testing.assert_close(obs.var[20, 20, 5], expected)
    with pytest.raises(ValueError):
        frame_observation(out, 1, GRID, cfg, variance="entropy")


class HalfBlind(torch.nn.Module):
    """Predicts the ground truth, but only one half of the grid: the first
    frame of a scene sees y < 0 (the car), the second y >= 0 (the wall)."""

    def __init__(self):
        super().__init__()
        self.grid = GRID
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        sem = batch["occ3d_semantics"]
        coords, labels = [], []
        for b in range(len(sem)):
            keep = sem[b] != FREE_LABEL
            half = GRID.shape[1] // 2
            if int(batch["index"][b]) % 2 == 0:
                keep[:, half:] = False
            else:
                keep[:, :half] = False
            ijk = keep.nonzero()
            coords.append(torch.cat([torch.full((len(ijk), 1), b), ijk], dim=1))
            labels.append(sem[b][keep].long())
        coords, labels = torch.cat(coords), torch.cat(labels)
        logits = F.one_hot(labels, 18).float() * 8.0
        conf = torch.full((len(coords),), 3.0)
        return OccOutput(coords, logits, torch.ones(len(coords)), [], len(sem), None, conf)


def test_dataset_gives_pose_scene_and_time(synthetic_root):
    cfg = make_test_config(synthetic_root)
    ds = NuScenesOccDataset(cfg, "val")
    batch = collate([ds[0], ds[3]])
    assert batch["scene"] == ["scene-0000", "scene-0001"]
    assert batch["timestamp"].dtype == torch.float64 and batch["timestamp"][1] == 3e-6
    assert batch["global_from_grid"].shape == (2, 4, 4)
    assert batch["global_from_grid"].dtype == torch.float64
    torch.testing.assert_close(
        batch["lidar_origin"][0], torch.as_tensor(LIDAR2EGO[:3, 3], dtype=torch.float32)
    )


def test_evaluation_scores_the_fused_predictions(synthetic_root, tmp_path):
    cfg = make_test_config(
        synthetic_root, **{"eval.neural_map.enabled": "true", "eval.batch_size": 2}
    )
    result = evaluate(
        HalfBlind(), build_val_loader(cfg), cfg, torch.device("cpu"), save_dir=str(tmp_path)
    )
    fused = result["neural_map"]
    assert result["num_frames"] == fused["num_frames"] == 4
    # Each frame alone has half the scene. Fused, the second frame of each
    # scene has all of it; the map starts afresh for the second scene.
    assert 30 < result["geometry_IoU"] < 70
    assert fused["geometry_IoU"] > result["geometry_IoU"] + 15
    assert fused["mIoU"] > result["mIoU"] + 10 and fused["RayIoU"] > result["RayIoU"]
    assert 0 < fused["unknown_fraction"] < 1
    text = format_metrics(result)
    assert "With the neural map" in text and "unknown voxels" in text
    with np.load(tmp_path / "tok1.npz") as d:
        sem = d["semantics"]
        assert (sem[:, :32] == FREE_LABEL).all()
        assert (d["semantics_fused"][:, :32] == CAR).any()  # remembered from the frame before
        assert d["unknown"].dtype == bool
    assert "variance from the confidence head" in text
    # A second variance source fuses the same predictions again.
    both = make_test_config(
        synthetic_root,
        **{
            "eval.neural_map.enabled": "true",
            "eval.neural_map.variance_from": "[confidence, class_prob]",
        },
    )
    compared = evaluate(HalfBlind(), build_val_loader(both), both, torch.device("cpu"))
    other = compared["neural_map_class_prob"]
    assert other["variance_from"] == "class_prob" and other["num_frames"] == 4
    assert compared["neural_map"]["mIoU"] == fused["mIoU"]
    assert other["geometry_IoU"] > result["geometry_IoU"] + 15
    assert "variance from the class probability" in format_metrics(compared)
    for bad in ("[]", "[confidence, confidence]", "[entropy]"):
        with pytest.raises(ValueError):
            make_test_config(synthetic_root, **{"eval.neural_map.variance_from": bad})
    # Without the map the result and the files are as before.
    plain = make_test_config(synthetic_root)
    again = evaluate(HalfBlind(), build_val_loader(plain), plain, torch.device("cpu"))
    assert "neural_map" not in again and again["mIoU"] == result["mIoU"]
