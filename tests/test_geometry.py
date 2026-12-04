import numpy as np
import pytest
import torch

from minkocc.geometry import (
    GridSpec,
    apply_transform,
    bev_flip_matrix,
    flip_grid,
    image_aug_matrix,
    pixel_rays,
    project_points,
    quaternion_to_matrix,
    scale_intrinsics,
    warp_image,
)


def _blob(h, w, cx, cy, sigma=4.0):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)).astype(np.float32)


def _centroid(img):
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    s = img.sum()
    return np.array([(xx * img).sum() / s, (yy * img).sum() / s])


@pytest.mark.parametrize(
    "scale,crop,flip,rot",
    [
        (0.44, (20, 12), False, 0.0),
        (0.47, (5, 30), True, 0.0),
        (0.5, (10, 10), True, 5.4),
        (1.0, (120, 100), False, -12.0),
    ],
)
def test_image_aug_matrix_matches_warp(scale, crop, flip, rot):
    """Points projected with A @ K land where the warped image puts them (gap #4)."""
    h, w = 300, 400
    out_wh = (160, 120)
    cx, cy = 210.0, 150.0
    img = _blob(h, w, cx, cy)
    a = image_aug_matrix(scale, crop, flip, rot, out_wh)
    warped = warp_image(img, a, out_wh)
    expected = (a @ np.array([cx, cy, 1.0]))[:2]
    np.testing.assert_allclose(_centroid(warped), expected, atol=0.3)


def test_quaternion_to_matrix_yaw():
    yaw = np.deg2rad(30)
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    r = quaternion_to_matrix(q)
    np.testing.assert_allclose(r @ [1, 0, 0], [np.cos(yaw), np.sin(yaw), 0], atol=1e-12)


def test_grid_index_and_centre_roundtrip():
    g = GridSpec()
    assert g.range_max == (40.0, 40.0, 5.4)
    ijk = np.array([[0, 0, 0], [199, 199, 15], [100, 57, 3]])
    centres = g.index_to_world(ijk)
    np.testing.assert_array_equal(g.world_to_index(centres), ijk)
    np.testing.assert_allclose(centres[0], [-39.8, -39.8, -0.8])


@pytest.mark.parametrize("flip_x,flip_y", [(False, True), (True, False), (True, True)])
def test_bev_flip_matches_grid_flip(flip_x, flip_y):
    """Flipping points and flipping the label grid agree (gap #3)."""
    g = GridSpec()
    rng = np.random.default_rng(0)
    pts = rng.uniform(g.range_min, g.range_max, size=(5000, 3))
    occ = np.zeros(g.shape, bool)
    i = g.world_to_index(pts)
    occ[i[:, 0], i[:, 1], i[:, 2]] = True
    flipped_pts = apply_transform(bev_flip_matrix(flip_x, flip_y), pts)
    occ_f = np.zeros(g.shape, bool)
    j = g.world_to_index(flipped_pts)
    occ_f[j[:, 0], j[:, 1], j[:, 2]] = True
    np.testing.assert_array_equal(occ_f, flip_grid(occ, flip_x, flip_y))


def test_scale_intrinsics_matches_pixel_centres():
    k = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    p = np.array([1.0, -0.5, 10.0])
    uv = (k @ p)[:2] / p[2]
    kd = scale_intrinsics(k, 4)
    uvd = (kd @ p)[:2] / p[2]
    np.testing.assert_allclose(uvd, (uv + 0.5) / 4 - 0.5)


def test_pixel_rays_pass_through_projected_point():
    torch.manual_seed(0)
    k = torch.tensor([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    # A camera at (1, 2, 1.5) looking along +x of the world (x forward, y left, z up).
    cam_from_world = torch.eye(4)
    r = torch.tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])  # world -> OpenCV camera axes
    cam_from_world[:3, :3] = r
    cam_from_world[:3, 3] = -r @ torch.tensor([1.0, 2.0, 1.5])
    # Include a BEV flip: the renderer must cope with reflections.
    cam_from_world = cam_from_world @ torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0]))
    pts = torch.tensor([[10.0, -2.0, 1.0], [6.0, -3.5, 0.2]])
    img_from_world = torch.eye(4)
    img_from_world[:3, :3] = k
    uv, depth = project_points(img_from_world @ cam_from_world, pts)
    assert (depth > 0).all()
    o, d = pixel_rays(cam_from_world, k, uv)
    t = ((pts - o) * d).sum(1, keepdim=True)
    torch.testing.assert_close(o + t * d, pts, atol=1e-4, rtol=0)
