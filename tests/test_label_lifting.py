"""Zero-label targets: 2D pseudo-labels voted into 3D, box-free dynamics, ghosts."""

import json

import numpy as np
import pytest
import torch

from minkocc.constants import (
    FREE_LABEL,
    IGNORE_LABEL,
    OCC3D_CLASSES,
    STATE_FREE,
    STATE_OCCUPIED,
    STATE_UNKNOWN,
)
from minkocc.data.splits import load_or_create_split, make_scene_split
from minkocc.geometry import apply_transform, intrinsics_to_4x4, invert_pose
from minkocc.label_lifting import (
    VoteConfig,
    frame_views,
    lift_scene,
    make_range_image,
    make_view,
    movable_points,
    parked_points,
    view_votes,
    voxel_semantics,
)
from minkocc.lidar_accumulation import (
    AccumulationConfig,
    accumulate_points,
    build_target,
    make_frame,
)
from minkocc.losses import compute_lidar_class_counts

from .conftest import GRID, LIDAR2EGO, make_test_config, scene_semantics

CAR = OCC3D_CLASSES.index("car")
ROAD = OCC3D_CLASSES.index("driveable_surface")


def test_view_votes_skip_occluded_points():
    k = np.array([[10.0, 0, 9.5], [0, 10.0, 9.5], [0, 0, 1]])
    view = make_view(intrinsics_to_4x4(k), np.full((20, 20), CAR, np.uint8), np.ones((20, 20)))
    pts = torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 10.0], [5.0, 0.0, 10.0], [0.0, 0.0, 80.0]])
    idx, label, conf = view_votes(pts, view, pts, VoteConfig())
    # 0 is in front, 1 is hidden behind it, 2 is visible elsewhere, 3 is beyond max_depth.
    assert sorted(idx.tolist()) == [0, 2]
    assert (label == CAR).all() and (conf == 1).all()


def test_voxel_semantics_takes_the_confident_majority():
    pts = GRID.index_to_world(np.array([[10, 10, 5]] * 4 + [[20, 20, 5]] * 2 + [[30, 30, 5]]))
    votes = np.zeros((7, FREE_LABEL), np.float32)
    votes[:3, CAR] = 1.0  # voxel A: 3 car votes, 1 road vote -> car
    votes[3, ROAD] = 1.0
    votes[4, CAR] = votes[5, ROAD] = 1.0  # voxel B: a tie -> purity 0.5 < 0.6 -> unsure
    votes[6, ROAD] = 1.0  # voxel C: not occupied in the state grid
    occupied = np.zeros(GRID.shape, bool)
    occupied[10, 10, 5] = occupied[20, 20, 5] = True
    sem = voxel_semantics(pts, votes, GRID, occupied, VoteConfig(min_purity=0.6))
    assert sem[10, 10, 5] == CAR
    assert sem[20, 20, 5] == IGNORE_LABEL and sem[30, 30, 5] == IGNORE_LABEL
    assert movable_points(votes, VoteConfig()).tolist() == [True] * 3 + [False, True, False, False]


def _scan(sem, seed=0):
    """A 32-beam scan of the label grid from the LiDAR (first hits only, like
    a real sweep; the conftest clouds also fill occluded voxels)."""
    el = np.radians(np.linspace(-30.67, 10.67, 32))
    az = np.radians(np.linspace(-180, 180, 1084, endpoint=False))
    e, a = np.meshgrid(el, az, indexing="ij")
    d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    d = torch.tensor(d, dtype=torch.float32)
    o = torch.tensor(LIDAR2EGO[:3, 3], dtype=torch.float32)
    occ = torch.from_numpy(sem != FREE_LABEL)
    ts = torch.arange(0.5, 25.0, 0.02)
    out = []
    for i in range(0, len(d), 4096):
        p = o + d[i : i + 4096, None] * ts[None, :, None]
        ijk = GRID.world_to_index(p)
        ok = GRID.in_bounds(ijk)
        hit = torch.zeros(ok.shape, dtype=torch.bool)
        q = ijk[ok]
        hit[ok] = occ[q[:, 0], q[:, 1], q[:, 2]]
        any_hit, first = hit.any(1), hit.float().argmax(1)
        # A little inside the surface, so the return lands in the hit voxel.
        out.append(p[any_hit, first[any_hit]] + 0.1 * d[i : i + 4096][any_hit])
    pts = torch.cat(out).numpy().astype(np.float64)
    return pts + np.random.default_rng(seed).normal(0, 0.02, pts.shape)


def _scan_frames(tokens, acc):
    lidar_pts = apply_transform(invert_pose(LIDAR2EGO), _scan(scene_semantics()))
    return [make_frame(tok, lidar_pts, LIDAR2EGO, np.eye(4), [], acc) for tok in tokens]


@pytest.mark.parametrize("visibility", ["surfels", "points"])
def test_voted_semantics_match_the_scene(synthetic_root, visibility):
    """End to end on the synthetic scene: perfect 2D labels in, voxel classes out."""
    import pickle

    cfg = make_test_config(synthetic_root)
    infos = pickle.loads((synthetic_root / "infos.pkl").read_bytes())["infos"][:2]  # scene-0000
    acc = AccumulationConfig(ghost_passes=3)
    frames = _scan_frames([i["token"] for i in infos], acc)
    origin = np.zeros(3)
    views = [frame_views(i, cfg, origin) for i in infos]
    assert all(v is not None for vs in views for v in vs)
    votes = lift_scene(frames, views, VoteConfig(visibility=visibility), True, origin)
    # The car's points are movable (kept in their own frame only), including
    # unseen ones next to seen ones. Other movable points are only road near
    # the car (unseen, or on a pixel the car's label bleeds into, plus the
    # spread around those); the rest of the scene stays static.
    sem_gt = scene_semantics()
    for f in frames:
        ijk = GRID.world_to_index(f.points)
        on_car = sem_gt[tuple(ijk.T)] == CAR
        assert f.movable[on_car].mean() > 0.9
        other = f.points[f.movable & ~on_car]
        # The car occupies x 6-10, y -3 to -1; allow 3 m around it.
        near_car = (
            (other[:, 0] > 3.0) & (other[:, 0] < 13.0) & (other[:, 1] > -6.0) & (other[:, 1] < 2.0)
        )
        assert near_car.all() and len(other) < 0.15 * (~on_car).sum()

    target = build_target(frames, 0, GRID, acc, votes=votes, vote_cfg=VoteConfig())
    occ = target.state == STATE_OCCUPIED
    assert target.semantics[~occ].max() == IGNORE_LABEL
    # Score on voxels occupied in both (grazing ground returns also land in
    # the free voxel above the road, a geometry effect, not a voting one).
    both = occ & (sem_gt != FREE_LABEL)
    labelled = both & (target.semantics != IGNORE_LABEL)
    # Surfels label a little less of the road here: it is sampled by single
    # laser rings 0.6 m apart, whose discs hide some of the road just behind
    # them at grazing angles (on nuScenes the road share drops from 45 to 41%).
    assert labelled.sum() > (0.6 if visibility == "points" else 0.55) * both.sum()
    assert (target.semantics[labelled] == sem_gt[labelled]).mean() > 0.97


def _wall(x):
    return np.stack(
        np.meshgrid([x], np.arange(-3, 3, 0.1), np.arange(-0.8, 2.0, 0.1), indexing="ij"), -1
    ).reshape(-1, 3)


def _block(centre):
    g = np.arange(-0.5, 0.5, 0.1)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + centre


def _hidden_by_block(points, sensor, centre):
    """(N,) bool: the segment sensor -> point crosses the block (slab test)."""
    lo, hi = np.asarray(centre) - 0.5, np.asarray(centre) + 0.4
    d = points - sensor
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (lo - sensor) / d, (hi - sensor) / d
    near, far = np.minimum(t0, t1).max(axis=1), np.maximum(t0, t1).min(axis=1)
    return (near < far) & (far > 0) & (near < 1)


def _frames_with_mover(acc, mover_movable, first_hits=False):
    """Frame 0: a block at x=5 (the mover) in front of a wall at x=10. Frame 1:
    the block has left; the wall is seen through where it was. With
    ``first_hits`` frame 0 has no wall returns behind the block, as a real scan."""
    frames = []
    for f in range(2):
        wall = _wall(10.0)
        if f == 0 and first_hits:
            sensor = LIDAR2EGO[:3, 3]
            wall = wall[~_hidden_by_block(wall, sensor, [5.0, 0.0, 0.6])]
        pts = [wall] + ([_block([5.0, 0.0, 0.6])] if f == 0 else [])
        pts = np.concatenate(pts)
        lidar_pts = apply_transform(invert_pose(LIDAR2EGO), pts)
        frame = make_frame(f"f{f}", lidar_pts, LIDAR2EGO, np.eye(4), [], acc)
        frame.movable = np.zeros(len(frame.points), bool)
        if f == 0 and mover_movable:
            frame.movable[np.abs(frame.points[:, 0] - 5.0) < 1.0] = True
        frames.append(frame)
    return frames


def test_movable_points_stay_in_their_own_frame():
    acc = AccumulationConfig()
    frames = _frames_with_mover(acc, mover_movable=True)
    at0 = accumulate_points(frames, 0, acc)
    at1 = accumulate_points(frames, 1, acc)
    assert (np.abs(at0[:, 0] - 5.0) < 1.0).any()  # frame 0 keeps its own mover
    assert not (np.abs(at1[:, 0] - 5.0) < 1.0).any()  # no trail at frame 1


def test_ghost_voxels_crossed_by_rays_become_unknown():
    # The mover is mislabelled static, so it is accumulated into frame 1.
    centre = tuple(GRID.world_to_index(np.array([[5.0, 0.0, 0.6]]))[0])
    without = build_target(
        _frames_with_mover(AccumulationConfig(), False), 1, GRID, AccumulationConfig()
    )
    assert without.state[centre] == STATE_OCCUPIED  # a ghost
    acc = AccumulationConfig(ghost_passes=3)
    cleared = build_target(_frames_with_mover(acc, False), 1, GRID, acc)
    assert cleared.state[centre] == STATE_UNKNOWN
    wall = tuple(GRID.world_to_index(np.array([[10.0, 0.0, 0.6]]))[0])
    assert cleared.state[wall] == STATE_OCCUPIED  # hit at frame 1 itself: kept


def test_space_behind_a_mover_is_unknown_not_free():
    """Frame 1's rays cross where the block is at frame 0. Without a shadow the
    block's unseen far side is free at frame 0; with one it is unknown."""
    behind = tuple(GRID.world_to_index(np.array([[6.2, 0.0, 0.3]]))[0])  # just past the block
    far = tuple(GRID.world_to_index(np.array([[9.0, 0.0, 0.6]]))[0])  # past the shadow
    beside = tuple(GRID.world_to_index(np.array([[5.0, 1.0, 0.6]]))[0])  # frame 0 sees through
    front = tuple(GRID.world_to_index(np.array([[3.0, 0.0, 0.6]]))[0])
    plain = AccumulationConfig()
    state = build_target(_frames_with_mover(plain, True, True), 0, GRID, plain).state
    assert state[behind] == STATE_FREE  # the error this option removes
    acc = AccumulationConfig(mover_shadow=2.0)
    state = build_target(_frames_with_mover(acc, True, True), 0, GRID, acc).state
    assert state[behind] == STATE_UNKNOWN
    assert state[far] == STATE_FREE and state[beside] == STATE_FREE and state[front] == STATE_FREE
    # At frame 1 the block is gone: nothing is shadowed there.
    state = build_target(_frames_with_mover(acc, True, True), 1, GRID, acc).state
    assert state[behind] == STATE_FREE


def test_parked_points_are_found_without_boxes():
    """Five scans from a moving sensor. One block stays put, one is there in
    the first scan only: the beams of later scans pass through its place."""
    cfg = VoteConfig()
    # Only the faces towards the sensors, as a scan returns them.
    face = _block([0.0, 0.0, 0.6])
    face = face[face[:, 0] < -0.45]
    parked_block, gone_block = face + [8.0, -1.5, 0.0], face + [8.0, 1.5, 0.0]
    points, movable, ranges = [], [], []
    for f in range(5):
        parts = [_wall(20.0), parked_block] + ([gone_block] if f == 0 else [])
        pts = torch.tensor(np.concatenate(parts), dtype=torch.float32)
        points.append(pts)
        movable.append((pts[:, 0] < 15).numpy())
        ranges.append(make_range_image(pts, [0.5 * f, 0.0, 1.8], cfg))
    parked = parked_points(points, movable, ranges, cfg)
    first = points[0].numpy()
    stays = movable[0] & (first[:, 1] < 0)
    leaves = movable[0] & (first[:, 1] > 0)
    assert parked[0][stays].mean() > 0.9
    assert not parked[0][leaves].any()
    assert all(p[m].mean() > 0.9 for p, m in zip(parked[1:], movable[1:]))
    assert not any(p[~m].any() for p, m in zip(parked, movable))
    # Too few other keyframes: nothing is called parked.
    few = parked_points(points[:2], movable[:2], ranges[:2], cfg)
    assert not any(p.any() for p in few)
    off = parked_points(points, movable, ranges, VoteConfig(parked_min_support=0))
    assert not any(p.any() for p in off)


def test_zero_ratio_split_has_no_labelled_scenes(tmp_path):
    infos = [{"scene_name": f"scene-{s}", "token": f"{s}-{f}"} for s in range(5) for f in range(3)]
    assert load_or_create_split(str(tmp_path / "s.json"), infos, 0.0, 0)["labelled_scenes"] == []
    assert make_scene_split(infos, 0.0, 0)["labelled_scenes"] == []


def test_class_counts_from_voted_targets(tmp_path):
    state = np.zeros(GRID.shape, np.uint8)
    sem = np.full(GRID.shape, IGNORE_LABEL, np.uint8)
    state[0, 0, :4] = STATE_OCCUPIED
    sem[0, 0, :3] = CAR  # the 4th occupied voxel has no confident vote
    np.savez(tmp_path / "a.npz", state=state, semantics=sem)
    np.savez(tmp_path / "b.npz", state=state)  # geometry-only targets are skipped
    counts = compute_lidar_class_counts([str(tmp_path / "a.npz"), str(tmp_path / "b.npz")], 18)
    assert counts["num_frames"] == 1
    assert counts["counts"][CAR] == 3 and counts["counts"][FREE_LABEL] == state.size - 4
    json.dumps(counts)
