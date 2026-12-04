import torch

from minkocc.geometry import GridSpec
from minkocc.rendering import render_rays

GRID = GridSpec((-8.0, -8.0, -1.0), 0.4, (40, 40, 16))


def _wall(i, cls, n_cls=3):
    """A wall of voxels at x-index i spanning all y and z."""
    j, k = torch.meshgrid(torch.arange(40), torch.arange(16), indexing="ij")
    ijk = torch.stack([torch.full_like(j, i), j, k], -1).reshape(-1, 3)
    probs = torch.zeros(ijk.shape[0], n_cls)
    probs[:, cls] = 1.0
    return ijk, probs


def _rays(n=5):
    origins = torch.tensor([[-7.0, 0.0, 1.0]]).repeat(n, 1)
    dirs = torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1)
    dirs[:, 1] = torch.linspace(-0.2, 0.2, n)
    return origins, dirs / dirs.norm(dim=1, keepdim=True)


def test_opaque_wall_renders_its_class_and_depth():
    ijk, probs = _wall(25, cls=2)
    opacity = torch.full((ijk.shape[0],), 0.999)
    o, d = _rays()
    res = render_rays(o, d, ijk, opacity, probs, GRID, step=0.05)
    assert torch.all(res.coverage > 0.99)
    torch.testing.assert_close(res.class_mass[:, 2], res.coverage)
    # Wall front face at x = -8 + 25 * 0.4 = 2.0, i.e. 9 m from the origin along x.
    expected = 9.0 / d[:, 0]
    assert torch.all((res.depth / res.coverage - expected).abs() < 0.1)


def test_near_surface_occludes_far_surface():
    a_ijk, a_p = _wall(15, cls=0)
    b_ijk, b_p = _wall(30, cls=1)
    ijk = torch.cat([a_ijk, b_ijk])
    probs = torch.cat([a_p, b_p])
    opacity = torch.full((ijk.shape[0],), 0.99)
    o, d = _rays()
    res = render_rays(o, d, ijk, opacity, probs, GRID)
    assert torch.all(res.class_mass[:, 0] > 0.98)
    assert torch.all(res.class_mass[:, 1] < 0.02)


def test_opacity_is_step_independent():
    ijk, probs = _wall(20, cls=1)
    opacity = torch.full((ijk.shape[0],), 0.5)
    o, d = _rays(1)
    fine = render_rays(o, d, ijk, opacity, probs, GRID, step=0.01).coverage
    coarse = render_rays(o, d, ijk, opacity, probs, GRID, step=0.1).coverage
    torch.testing.assert_close(fine, torch.tensor([0.5]), atol=0.02, rtol=0)
    torch.testing.assert_close(coarse, torch.tensor([0.5]), atol=0.02, rtol=0)


def test_gradients_reach_opacity_and_classes():
    ijk, probs = _wall(20, cls=1)
    logits = torch.zeros(ijk.shape[0], 3, requires_grad=True)
    occ = torch.zeros(ijk.shape[0], requires_grad=True)
    o, d = _rays()
    res = render_rays(o, d, ijk, torch.sigmoid(occ), logits.softmax(1), GRID)
    (-torch.log(res.class_mass[:, 1] + 1e-6)).sum().backward()
    assert occ.grad.abs().sum() > 0 and logits.grad.abs().sum() > 0


def test_rays_that_miss_give_zero_and_keep_graph():
    ijk, probs = _wall(20, cls=1)
    opacity = torch.full((ijk.shape[0],), 0.9, requires_grad=True)
    o = torch.tensor([[-7.0, 0.0, 1.0]])
    d = torch.tensor([[-1.0, 0.0, 0.0]])  # pointing away from the wall
    res = render_rays(o, d, ijk, opacity, probs, GRID)
    assert res.coverage.item() == 0.0
    res.coverage.sum().backward()
