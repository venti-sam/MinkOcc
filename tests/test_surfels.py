"""Surfel visibility: discs close the holes between sparse points, not the surfaces they lie on."""

import numpy as np
import pytest
import torch

from minkocc.constants import OCC3D_CLASSES
from minkocc.geometry import intrinsics_to_4x4
from minkocc.label_lifting import (
    VoteConfig,
    make_range_image,
    make_view,
    seen_through,
    view_votes,
)
from minkocc.surfels import SurfelConfig, Surfels, make_surfels, render_front

CAR = OCC3D_CLASSES.index("car")


def _view():
    """A 200 x 200 label map, all "car"; the scene frame is the camera's (z forward, y down)."""
    k = np.array([[100.0, 0, 100.0], [0, 100.0, 100.0], [0, 0, 1]])
    return make_view(intrinsics_to_4x4(k), np.full((200, 200), CAR, np.uint8), np.ones((200, 200)))


def _tensor(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32)


def test_discs_lie_in_the_plane_of_their_points():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-3, 3, (4000, 2))
    pts = _tensor(np.c_[xy, rng.normal(0, 0.01, len(xy))])  # the plane z = 0
    cfg = SurfelConfig()
    s = make_surfels(pts, cfg)
    assert (s.normal[:, 2].abs() > 0.95).float().mean() > 0.95
    assert ((s.radius >= cfg.min_radius) & (s.radius <= cfg.max_radius)).all()
    assert s.thickness.max() < 0.05
    # The same plane sampled more sparsely gets wider discs.
    assert make_surfels(pts[::8], cfg).radius.median() > s.radius.median() + 0.05
    # A lone point fits no plane: its disc faces the camera.
    lone = make_surfels(_tensor([[10.0, 10.0, 10.0]]), cfg)
    assert len(lone) == 1 and (lone.normal == 0).all()
    both = Surfels.cat([s, lone])
    assert len(both) == len(s) + 1 and len(both.select(both.radius > 1.0)) == 0


def test_discs_close_the_holes_between_sparse_points():
    """A wall sampled every 0.3 m, 5 m ahead, and a point 10 m ahead whose ray
    passes between the wall's points."""
    g = np.arange(-1.5, 1.51, 0.3)
    wall = np.stack(np.meshgrid(g, g, [5.0], indexing="ij"), -1).reshape(-1, 3)
    pts = _tensor(np.concatenate([wall, [[0.15, 0.15, 10.0]]]))
    behind = len(wall)
    view, cfg = _view(), VoteConfig()
    idx, label, _ = view_votes(pts, view, pts, cfg)
    assert behind in idx.tolist()  # the point z-buffer lets it through
    discs = make_surfels(pts[:behind], cfg.surfels)
    idx, label, _ = view_votes(pts, view, pts, cfg, discs)
    assert sorted(idx.tolist()) == list(range(behind))  # the wall stays visible
    assert (label == CAR).all()
    front = render_front(discs, view.img_from_scene, 200, 200, cfg.surfels, 1.0, 50.0)
    assert torch.isfinite(front).sum() > 0.8 * 61 * 61  # the wall covers about 61 x 61 pixels
    assert (front[torch.isfinite(front)] - 5.0).abs().max() < 0.2


def test_a_surface_seen_at_a_grazing_angle_stays_visible():
    """A road 1.5 m below the camera, 3 to 30 m ahead. Its discs are nearly
    parallel to the rays; the slope-scaled bias keeps its points visible."""
    rng = np.random.default_rng(0)
    n = 40000
    road = np.c_[rng.uniform(-3, 3, n), 1.5 + rng.normal(0, 0.02, n), rng.uniform(3, 30, n)]
    pts = _tensor(road)
    view, cfg = _view(), VoteConfig()
    discs = make_surfels(pts, cfg.surfels)

    def on_or_before_discs(surfel_cfg):
        front = render_front(discs, view.img_from_scene, 200, 200, surfel_cfg, 1.0, 50.0)
        u, v, d = pts[:, 0] / pts[:, 2] * 100 + 100, pts[:, 1] / pts[:, 2] * 100 + 100, pts[:, 2]
        pix = torch.round(v).long() * 200 + torch.round(u).long()
        return (d <= front[pix] + cfg.depth_tol + cfg.depth_tol_ratio * d).float().mean()

    assert on_or_before_discs(cfg.surfels) > 0.98
    assert on_or_before_discs(SurfelConfig(max_bias=0.0)) < 0.9  # without the bias
    # The votes: about as many road points as with the point z-buffer alone.
    plain = len(view_votes(pts, view, pts, cfg)[0])
    assert len(view_votes(pts, view, pts, cfg, discs)[0]) > 0.95 * plain


def test_seen_through_needs_the_beams_to_pass_beyond():
    cfg = VoteConfig()
    y, z = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(-1, 1, 0.02), indexing="ij")
    wall = _tensor(np.c_[np.full(y.size, 10.0), y.ravel(), z.ravel()])  # 10 m ahead of the sensor
    ri = make_range_image(wall, [0.0, 0.0, 0.0], cfg)
    pts = _tensor([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    # In front of the wall: the beams went through. On it, behind it, or where no
    # beam returned: no evidence.
    assert seen_through(ri, pts, cfg).tolist() == [True, False, False, False]


def test_visibility_must_be_known():
    with pytest.raises(ValueError):
        VoteConfig(visibility="rays")
