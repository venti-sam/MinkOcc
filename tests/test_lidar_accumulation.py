"""LiDAR accumulation: static alignment, box-compensated dynamics, free space."""

import numpy as np
import torch

from minkocc.constants import STATE_FREE, STATE_OCCUPIED, STATE_UNKNOWN
from minkocc.geometry import GridSpec, apply_transform, invert_pose, make_pose
from minkocc.lidar_accumulation import AccumulationConfig, make_frame, raycast_free, target_state

GRID = GridSpec((-12.8, -12.8, -1.0), 0.4, (64, 64, 16))
LIDAR2EGO = make_pose([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [0.94, 0.0, 1.84])


def _yaw(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def _quat_yaw(deg):
    return [np.cos(np.radians(deg) / 2), 0.0, 0.0, np.sin(np.radians(deg) / 2)]


EGO2GLOBAL = [make_pose(np.eye(3), [0.0, 0.0, 0.0]), make_pose(_yaw(10), [2.0, 0.5, 0.0])]
CAR_CENTRE = [np.array([3.0, -6.0, 0.0]), np.array([8.0, -6.0, 0.0])]  # moves 5 m
CAR_SIZE_WLH = (2.0, 4.0, 1.5)


def _grid_pts(*axes):
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _wall():  # static, facing the sensor, global frame
    return _grid_pts([10.0], np.arange(-2, 6, 0.1), np.arange(-0.8, 2.0, 0.1))


def _back_wall():  # static, behind where the car is at frame 1
    return _grid_pts(np.arange(4.0, 12.0, 0.1), [-9.0], np.arange(-0.8, 1.5, 0.1))


def _car_side(f):  # frame 0 sees the rear half, frame 1 the front half
    xs = np.arange(-1.95, 0.0, 0.1) if f == 0 else np.arange(0.05, 2.0, 0.1)
    local = _grid_pts(xs, [0.95], np.arange(-0.7, 0.7, 0.1))
    return local + CAR_CENTRE[f]


def _frames(cfg):
    frames = []
    for f in range(2):
        pts = [_wall(), _car_side(f)]
        if f == 0:
            pts.append(_back_wall())  # occluded by the car at frame 1
        ego_hit = apply_transform(EGO2GLOBAL[f], np.array([[1.0, 0.0, 0.3], [2.5, 0.5, 0.8]]))
        pts = np.concatenate(pts + [ego_hit])
        lidar_pts = apply_transform(invert_pose(EGO2GLOBAL[f] @ LIDAR2EGO), pts)
        ann = {
            "instance_token": "car-1",
            "translation": CAR_CENTRE[f].tolist(),
            "size": list(CAR_SIZE_WLH),
            "rotation": _quat_yaw(0),
        }
        frames.append(make_frame(f"f{f}", lidar_pts, LIDAR2EGO, EGO2GLOBAL[f], [ann], cfg))
    return frames


def _ego1_index(global_xyz):
    return tuple(
        GRID.world_to_index(apply_transform(invert_pose(EGO2GLOBAL[1]), np.asarray([global_xyz])))[
            0
        ]
    )


def test_accumulated_target_state():
    cfg = AccumulationConfig(free_window=1, box_margin=0.1)
    frames = _frames(cfg)
    assert all((f.instance >= 0).sum() == len(_car_side(0)) for f in frames)
    state = target_state(frames, 1, GRID, cfg)

    # Static wall lands where it is in the frame-1 ego frame.
    wall = GRID.world_to_index(apply_transform(invert_pose(EGO2GLOBAL[1]), _wall()))
    wall = wall[GRID.in_bounds(wall)]
    assert (state[tuple(wall.T)] == STATE_OCCUPIED).all()

    # The car's rear half (seen only at frame 0) follows the car to its frame-1 pose.
    rear_now = _car_side(0) - CAR_CENTRE[0] + CAR_CENTRE[1]
    idx = GRID.world_to_index(apply_transform(invert_pose(EGO2GLOBAL[1]), rear_now))
    assert (state[tuple(idx.T)] == STATE_OCCUPIED).all()
    # ... and leaves no trail where it was.
    old = GRID.world_to_index(apply_transform(invert_pose(EGO2GLOBAL[1]), _car_side(0)))
    assert not (state[tuple(old.T)] == STATE_OCCUPIED).any()

    # Ego-vehicle returns are removed.
    assert state[_ego1_index([2.0 + 1.0, 0.5 + 0.17, 0.3])] != STATE_OCCUPIED

    # Free in front of the wall, unknown behind it.
    assert state[_ego1_index([7.0, 2.0, 1.0])] == STATE_FREE
    assert state[_ego1_index([11.5, 2.0, 1.0])] == STATE_UNKNOWN
    # Frame-0 rays cross where the car is now: still not free there, free beside it.
    assert state[_ego1_index([8.0, -6.2, 0.0])] != STATE_FREE
    assert state[_ego1_index([8.0, -8.2, 0.0])] == STATE_FREE


def test_raycast_stops_before_the_hit():
    grid = GridSpec((0.0, 0.0, 0.0), 1.0, (10, 3, 3))
    free = raycast_free(
        [0.5, 1.5, 1.5], torch.tensor([[8.5, 1.5, 1.5]]), grid, step=0.1, stop_margin=1.0
    )
    # Traversed up to x = 7.5 (1 m before the return at 8.5): voxels 0-7.
    assert free[:, 1, 1].tolist() == [True] * 8 + [False] * 2
    assert free.sum() == 8
