"""Forward/backward through the full model and every loss on the synthetic scene."""

import torch

from minkocc.config import PhaseConfig
from minkocc.constants import FREE_LABEL, IGNORE_LABEL
from minkocc.data import NuScenesOccDataset, collate
from minkocc.losses import Objective
from minkocc.models import EMATeacher, MinkOcc
from minkocc.targets import PooledOccupancy, build_targets, pool_grid

from .conftest import GRID, make_test_config


def _setup(root, **over):
    cfg = make_test_config(root, **over)
    ds = NuScenesOccDataset(cfg, "train", augment=True, load_sup2d=True)
    lab, unl = ds.labelled_indices, ds.unlabelled_indices
    assert len(lab) and len(unl)
    torch.manual_seed(0)
    batch = collate([ds[int(lab[0])], ds[int(unl[0])]])
    return cfg, MinkOcc(cfg), batch


def test_forward_backward_all_losses(synthetic_root):
    cfg, model, batch = _setup(synthetic_root)
    model.train()
    phase = PhaseConfig(occ3d=True, lidar=True, render=True)
    targets = build_targets(
        batch, phase, cfg.data.ignore_unobserved, free_label=cfg.classes.free_label
    )
    out = model(batch, occupied_target=targets.occupied)
    assert out.coords.shape[1] == 4 and out.logits.shape == (
        len(out.coords),
        cfg.classes.num_classes,
    )
    assert set(out.coords[:, 0].tolist()) <= {0, 1}
    # Training keeps target voxels alive through the intermediate levels, so the
    # last level scores all of them (it prunes by prediction only, as in
    # Minkowski generative completion).
    occ = targets.occupied.nonzero()
    scored = {tuple(c) for c in out.levels[-1].coords.tolist()}
    assert all(tuple(c) in scored for c in occ.tolist())
    assert [lv.stride for lv in out.levels] == [8, 4, 2, 1]

    objective = Objective(cfg, GRID, class_weight=None)
    losses = objective(out, batch, targets, phase)
    assert {"bce", "ce3d", "render_sem", "render_cov"} <= set(losses)
    for name, value in losses.items():
        assert torch.isfinite(value), name
    assert losses["render_sem"] > 0 and losses["ce3d"] > 0
    sum(losses.values()).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    # Every part of the network receives gradient: image encoder (through
    # fusion), voxel encoder, sparse encoder, decoder and head.
    for module in (
        model.image_encoder,
        model.voxel_encoder,
        model.encoder,
        model.decoder,
        model.head,
    ):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_training_caps_the_voxels_an_untrained_decoder_keeps(synthetic_root):
    """An unlucky initialisation keeps nearly every voxel. Training bounds that
    (memory), keeps the target voxels first, and inference is left alone."""
    over = {"model.decoder.max_train_voxels": 0}
    cfg, model, batch = _setup(synthetic_root, **over)
    for cls in [*model.decoder.cls, model.decoder.final_cls]:  # the unlucky draw: all occupied
        torch.nn.init.constant_(cls.weight, 0.0)
        torch.nn.init.constant_(cls.bias, 1.0)
    targets = build_targets(
        batch,
        PhaseConfig(occ3d=True),
        cfg.data.ignore_unobserved,
        free_label=cfg.classes.free_label,
    )
    # Per frame, at full resolution. At stride 2 the room is a quarter of it,
    # which is half of the target voxels there (the batch has 2 frames).
    cap = int(pool_grid(targets.occupied, 2).sum())
    model.train()
    unbounded = model(batch, occupied_target=targets.occupied)
    assert len(unbounded.coords) > 2 * cap

    model.decoder.max_train_voxels = cap
    out = model(batch, occupied_target=targets.occupied)
    assert len(out.coords) == 2 * cap
    # The target voxels all stay, beyond the room, and nothing else does.
    level = out.levels[-2]
    target = PooledOccupancy(targets.occupied)(level.coords, level.stride)
    assert int(target.sum()) == cap
    children = {tuple(c) for c in out.levels[-1].coords.tolist()}
    parents = {(b, x // 2 * 2, y // 2 * 2, z // 2 * 2) for b, x, y, z in children}
    assert parents == {tuple(c) for c in level.coords[target].tolist()}

    model.eval()
    with torch.no_grad():
        assert len(model(batch).coords) == len(unbounded.coords)


def test_render_loss_alone_reaches_the_semantic_head(synthetic_root):
    cfg, model, batch = _setup(synthetic_root)
    phase = PhaseConfig(occ3d=False, lidar=False, render=True)
    targets = build_targets(batch, phase, free_label=cfg.classes.free_label)
    out = model(batch, occupied_target=targets.occupied)
    losses = Objective(cfg, GRID, None)(out, batch, targets, phase)
    # No 3D targets: CE is zero; BCE only pushes out-of-grid voxels to empty.
    assert losses["ce3d"].item() == 0.0
    (losses["render_sem"] + losses["render_cov"]).backward()
    assert model.head[-1].weight.grad.abs().sum() > 0


def test_predict_and_teacher(synthetic_root):
    cfg, model, batch = _setup(synthetic_root)
    model.eval()
    pred = model.predict(batch)
    assert pred.shape == (2, *GRID.shape) and pred.dtype == torch.uint8
    assert int(pred.max()) <= FREE_LABEL

    teacher = EMATeacher(model)
    pseudo = teacher.pseudo_labels(batch, threshold=0.0, shape=GRID.shape)
    assert pseudo.shape == (2, *GRID.shape)
    assert ((pseudo == IGNORE_LABEL) | (pseudo < FREE_LABEL)).all()

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    before = [p.clone() for p in teacher.model.parameters()]
    teacher.update(model, momentum=0.9)
    for b, t, s in zip(before, teacher.model.parameters(), model.parameters()):
        torch.testing.assert_close(t, 0.9 * b + 0.1 * s)


def test_fusion_samples_projected_pixel_and_ignores_blind_cameras():
    from minkocc.geometry import intrinsics_to_4x4, make_pose
    from minkocc.models.voxel_encoder import PointImageFusion

    h, w = 32, 48
    fusion = PointImageFusion(2, 4, 2, 4, levels=(0, 1))
    with torch.no_grad():
        for conv in fusion.lateral:  # identity 3x3 convs
            conv.weight.zero_()
            conv.bias.zero_()
            conv.weight[0, 0, 1, 1] = conv.weight[1, 1, 1, 1] = 1.0

    def coord_map(stride):  # each cell holds the input-pixel position of its centre
        ys, xs = torch.meshgrid(torch.arange(h // stride), torch.arange(w // stride), indexing="ij")
        return torch.stack([(xs + 0.5) * stride - 0.5, (ys + 0.5) * stride - 0.5]).float()

    feats = {0: torch.stack([coord_map(1)] * 2), 1: torch.stack([coord_map(2)] * 2)}  # 2 views
    k = torch.tensor([[40.0, 0, 23.5], [0, 40.0, 15.5], [0, 0, 1]])
    forward = make_pose([[0, -1, 0], [0, 0, -1], [1, 0, 0]], [0, 0, 0])  # cam z along grid +x
    backward = make_pose([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], [0, 0, 0])  # cam z along grid -x
    k4 = torch.from_numpy(intrinsics_to_4x4(k.double().numpy())).float()
    img_from_grid = torch.stack([k4 @ torch.from_numpy(p).float() for p in (forward, backward)])[
        None
    ]
    pts = torch.tensor([[10.0, 1.0, 0.5], [8.0, -2.0, -1.0], [12.0, 3.0, 2.0]])
    out = fusion.sample(feats, [pts], img_from_grid, (h, w))
    # Expected pixel from the forward camera only (the backward one cannot see the points).
    cam = pts @ torch.from_numpy(forward[:3, :3]).float().T
    uv = (cam @ k.T)[:, :2] / cam[:, 2:]
    torch.testing.assert_close(out[:, :2], uv, atol=1e-4, rtol=0)
    torch.testing.assert_close(out[:, 2:], uv, atol=1e-4, rtol=0)
