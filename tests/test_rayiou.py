import numpy as np
import pytest
import torch

from minkocc.constants import FREE_LABEL
from minkocc.eval.rayiou import RayIoU, RayOrigins, first_hit, lidar_ray_directions
from minkocc.geometry import GridSpec, make_pose

GRID = GridSpec((-12.8, -12.8, -1.0), 0.4, (64, 64, 16))


def test_ray_pattern():
    dirs = lidar_ray_directions()
    assert dirs.shape[1] == 3 and dirs.shape[0] % 360 == 0
    torch.testing.assert_close(dirs.norm(dim=1), torch.ones(len(dirs)))
    pitch = torch.asin(dirs[::360, 2])
    assert pitch[0] == pytest.approx(-np.pi / 4, abs=1e-6) and 0.21 <= pitch[-1] < 0.35


def _brute_force(occ, o, d, step=1e-3, t_max=200.0):
    t = torch.arange(0, t_max, step, dtype=torch.float64)
    pts = o[None] + t[:, None] * d[None]
    ijk = torch.floor(pts).long()
    size = torch.tensor(occ.shape)
    inside = ((ijk >= 0) & (ijk < size)).all(dim=1)
    first_out = int(torch.nonzero(~inside)[0]) if (~inside).any() else len(t)
    ijk = ijk[:first_out]
    hits = occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    if not hits.any():
        return None
    v = ijk[int(torch.nonzero(hits)[0])]
    exit_t = torch.where(
        d != 0, (v + (d > 0).long() - o) / d, torch.full_like(d, float("inf"))
    ).min()
    return v, float(exit_t)


def test_traversal_matches_dense_sampling():
    gen = torch.Generator().manual_seed(0)
    occ = torch.rand((20, 20, 8), generator=gen) < 0.04
    o = torch.tensor([10.3, 9.7, 4.2], dtype=torch.float64)
    d = torch.randn((200, 3), generator=gen, dtype=torch.float64)
    d = d / d.norm(dim=1, keepdim=True)
    depth, ijk, hit = first_hit(occ, o, d)
    checked = 0
    for r in range(len(d)):
        ref = _brute_force(occ, o, d[r])
        assert bool(hit[r]) == (ref is not None)
        if ref is not None:
            assert ijk[r].tolist() == ref[0].tolist()
            assert float(depth[r]) == pytest.approx(ref[1], abs=1e-6)
            checked += 1
    assert checked > 50


def _wall_scene(x_index):
    sem = torch.full(GRID.shape, FREE_LABEL, dtype=torch.uint8)
    sem[x_index, :, :] = 15  # manmade wall across the grid
    sem[:, :, 0] = 11  # road
    return sem


def test_rayiou_perfect_and_shifted():
    origins = np.array([[0.0, 0.0, 1.8], [2.0, 0.0, 1.8]], np.float32)
    gt = _wall_scene(50)
    m = RayIoU(GRID)
    m.update(gt, gt, origins)
    r = m.compute()
    assert r["RayIoU"] == pytest.approx(100.0) and r["num_frames"] == 1
    # The wall 3 voxels (1.2 m) too far: along a ray hitting it at angle a the
    # depth error is 1.2 / cos(a), so almost no wall ray is within 1 m, most are
    # within 2 m and nearly all within 4 m.
    m = RayIoU(GRID)
    m.update(_wall_scene(53), gt, origins)
    iou = m.counts[2:, 15] / (m.counts[0, 15] + m.counts[1, 15] - m.counts[2:, 15])
    assert iou[0] < 0.05 < iou[1] < iou[2] and iou[2] > 0.9
    r = m.compute()
    assert r["RayIoU@1"] < r["RayIoU@2"] < r["RayIoU@4"] < 100.0


def test_ray_origins():
    infos = []
    for f in range(12):
        ego = make_pose(np.eye(3), [10.0 * f, 0.0, 0.0])
        lidar = make_pose(np.eye(3), [1.0, 0.0, 1.8])
        infos.append(
            {
                "scene_name": "s",
                "timestamp": f,
                "token": str(f),
                "ego2global": ego,
                "lidar2ego": lidar,
            }
        )
    origins = RayOrigins(infos)(infos[5])
    # Frames within 39 m of frame 5's ego (x = 50): x in (11, 89) -> frames 2..8.
    assert len(origins) == 7
    np.testing.assert_allclose(
        origins[:, 0], [10.0 * k - 50.0 + 1.0 for k in range(2, 9)], atol=1e-5
    )
    np.testing.assert_allclose(origins[:, 2], 1.8, atol=1e-6)
    many = RayOrigins(infos, max_xy=1000)(infos[0])
    assert len(many) == 8
