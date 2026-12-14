"""Dense transformer bottleneck, window attention and the confidence head."""

import pytest
import torch

from minkocc.config import BottleneckConfig, PhaseConfig, WindowAttentionConfig
from minkocc.constants import FREE_LABEL, IGNORE_LABEL
from minkocc.data import NuScenesOccDataset, collate
from minkocc.losses import Objective, confidence_loss
from minkocc.models import MinkOcc, OccOutput
from minkocc.models.voxel_transformer import DenseBottleneck, WindowAttentionBlock
from minkocc.sparse import SparseTensor, encode_coords
from minkocc.targets import build_targets

from .conftest import GRID, make_test_config


def _randomise(module):
    """Undo the zero initialisation, so the attention actually does something."""
    torch.manual_seed(0)
    for p in module.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.2)


def test_bottleneck_makes_the_level_dense_and_starts_as_the_identity():
    cfg = BottleneckConfig(stride=8, layers=2, heads=2)
    neck = DenseBottleneck(8, 0, GRID, cfg, None, False)
    assert neck.shape == (8, 8, 2) and neck.num_cells == 128
    coords = torch.tensor(
        [[0, 8, 16, 0], [0, 56, 0, 8], [1, 0, 0, 0], [1, 64, 0, 0], [0, -8, 0, 0]]
    )
    x = SparseTensor(coords, torch.randn(5, 8), 8, 2)
    y, empty = neck(x)
    assert len(y) == 2 * 128 and y.stride == 8 and y.batch_size == 2
    assert int((~empty).sum()) == 3  # the two voxels outside the grid are dropped
    row = y.index.lookup(coords[:3])
    torch.testing.assert_close(y.feats[row], x.feats[:3])  # reached cells: unchanged
    assert (y.feats[empty] == 0).all()  # the mask token starts at zero
    y.feats.sum().backward()
    assert neck.mask_token.grad.abs().sum() > 0


def test_bottleneck_attention_is_global():
    cfg = BottleneckConfig(stride=8, layers=1, heads=2)
    neck = DenseBottleneck(8, 0, GRID, cfg, None, False).eval()
    _randomise(neck)
    coords = torch.tensor([[0, 0, 0, 0], [0, 56, 56, 8]])  # opposite corners of the grid
    feats = torch.randn(2, 8)
    far = neck.cell_coords(1, "cpu")
    far = int(torch.nonzero((far[:, 1:] == torch.tensor([56, 56, 8])).all(1))[0])
    with torch.no_grad():
        a = neck(SparseTensor(coords, feats, 8, 1))[0].feats
        changed = feats.clone()
        changed[0] += torch.randn(8)  # not a constant: LayerNorm removes those
        b = neck(SparseTensor(coords, changed, 8, 1))[0].feats
    assert (a[far] - b[far]).abs().max() > 1e-4  # the far corner sees the change


def test_untrained_bottleneck_model_matches_the_sparse_conv_model(synthetic_root):
    """Zero-initialised attention and rejected empty cells: the transformer
    model starts as the sparse-conv network, so the ablation is clean.

    The one difference is that the bottleneck drops the voxels the decoder
    grew outside the grid. They only touch the grid's border, so the voxels
    both models produce agree closely rather than exactly below stride 8."""
    plain = make_test_config(
        synthetic_root,
        **{"model.bottleneck.type": "none", "model.window_attention.strides": "[]"},
    )
    full = make_test_config(synthetic_root)
    ds = NuScenesOccDataset(full, "train", augment=False, load_sup2d=False)
    batch = collate([ds[0], ds[1]])
    torch.manual_seed(0)
    a = MinkOcc(plain).eval()
    b = MinkOcc(full).eval()
    assert a.decoder.bottleneck is None and len(a.decoder.window_attention) == 0
    assert b.decoder.bottleneck is not None and "4" in b.decoder.window_attention
    with torch.no_grad():  # open the classifiers, so voxels survive to the finest level
        for cls in [*a.decoder.cls, a.decoder.final_cls]:
            for p in cls.parameters():
                if p.dim() == 1:
                    p.fill_(1.0)
    # Same weights wherever the two share a module. The stride-8 camera layer
    # sits in the decoder's fusers in one model and in the bottleneck in the other.
    moved = {
        k.replace("decoder.fusers.8.", "decoder.bottleneck.layers.0.camera."): v
        for k, v in a.state_dict().items()
    }
    missing, unexpected = b.load_state_dict(moved, strict=False)
    assert not unexpected
    assert all(k.startswith(("decoder.bottleneck", "decoder.window_attention")) for k in missing)
    with torch.no_grad():
        out_a, out_b = a(batch), b(batch)
    assert [lv.stride for lv in out_b.levels] == [8, 4, 2, 1]
    assert len(out_b.levels[0].coords) == 2 * 128  # every cell of the grid is scored
    for level_a, level_b in zip(out_a.levels, out_b.levels):
        key_a, key_b = encode_coords(level_a.coords), encode_coords(level_b.coords)
        in_a, in_b = torch.isin(key_a, key_b), torch.isin(key_b, key_a)
        logits_a = level_a.logits[in_a][key_a[in_a].argsort()]
        logits_b = level_b.logits[in_b][key_b[in_b].argsort()]
        if level_b.stride == 8:
            # Cells a voxel had reached: untouched. The others: rejected.
            assert 0 < int(in_b.sum()) < len(key_b)
            torch.testing.assert_close(logits_a, logits_b, atol=1e-6, rtol=0)
            assert (level_b.logits[in_b] > 0).all() and (level_b.logits[~in_b] < 0).all()
        else:
            assert in_b.all() and len(key_b) > 1000  # nothing new below the bottleneck
            torch.testing.assert_close(logits_a, logits_b, atol=5e-3, rtol=0)


def test_bottleneck_proposes_cells_no_voxel_reached(synthetic_root):
    cfg = make_test_config(synthetic_root)
    ds = NuScenesOccDataset(cfg, "train", augment=False, load_sup2d=True)
    batch = collate([ds[0], ds[1]])
    torch.manual_seed(0)
    model = MinkOcc(cfg).eval()
    with torch.no_grad():
        before = model(batch)
        model.decoder.bottleneck.empty_logit.fill_(5.0)  # accept every empty cell
        after = model(batch)
    assert len(after.coords) > len(before.coords)

    model.train()
    phase = PhaseConfig(occ3d=True, lidar=False, render=False)
    targets = build_targets(batch, phase, free_label=cfg.classes.free_label)
    out = model(batch, occupied_target=targets.occupied)
    losses = Objective(cfg, GRID, None)(out, batch, targets, phase)
    sum(losses.values()).backward()
    neck = model.decoder.bottleneck
    assert neck.empty_logit.grad.abs() > 0 and neck.mask_token.grad.abs().sum() > 0
    for module in (neck.layers[0].attn, neck.pos, model.decoder.window_attention["4"]):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_window_attention_stays_inside_its_window():
    cfg = WindowAttentionConfig(strides=(4,), window=(4, 4, 4), heads=2, blocks=1)
    block = WindowAttentionBlock(8, GRID, cfg, shifted=False).eval()
    # Cells 0-3 form one window along x, cells 4-7 the next (stride 4 -> coords * 4).
    coords = torch.tensor([[0, 0, 0, 0], [0, 12, 0, 0], [0, 16, 0, 0], [0, 28, 4, 0], [1, 0, 0, 0]])
    feats = torch.randn(5, 8)
    x = SparseTensor(coords, feats, 4, 2)
    torch.testing.assert_close(block(x).feats, feats)  # zero init: the identity
    _randomise(block)
    with torch.no_grad():
        base = block(x).feats
        changed = feats.clone()
        changed[0] += torch.randn(8)  # not a constant: LayerNorm removes those
        out = block(SparseTensor(coords, changed, 4, 2)).feats
        perm = torch.tensor([3, 0, 4, 2, 1])
        shuffled = block(SparseTensor(coords[perm], feats[perm], 4, 2)).feats
    moved = (out - base).abs().amax(dim=1) > 1e-5
    assert moved.tolist() == [True, True, False, False, False]  # same window and sample only
    torch.testing.assert_close(shuffled, base[perm], atol=1e-5, rtol=1e-5)
    # Shifted by half a window, cells 2-5 share a window instead.
    shifted = WindowAttentionBlock(8, GRID, cfg, shifted=True).eval()
    _randomise(shifted)
    with torch.no_grad():
        base = shifted(x).feats
        changed = feats.clone()
        changed[1] += torch.randn(8)  # cell 3
        out = shifted(SparseTensor(coords, changed, 4, 2)).feats
    assert ((out - base).abs().amax(dim=1) > 1e-5).tolist() == [False, True, True, False, False]


def test_attention_runs_under_mixed_precision():
    """Half-precision outputs meet full-precision buffers in both modules."""
    coords = torch.tensor([[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 8, 0], [1, 24, 8, 8]])
    feats = torch.randn(4, 8)
    window = WindowAttentionBlock(8, GRID, WindowAttentionConfig(heads=2), shifted=True)
    neck = DenseBottleneck(8, 0, GRID, BottleneckConfig(layers=1, heads=2), None, False)
    _randomise(window)
    _randomise(neck)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        half = feats.to(torch.bfloat16)
        a = window(SparseTensor(coords, half, 8, 2)).feats
        b, _ = neck(SparseTensor(coords, half, 8, 2))
    assert a.dtype == torch.bfloat16 and b.feats.dtype == torch.bfloat16
    exact = window(SparseTensor(coords, feats, 8, 2)).feats
    assert (a.float() - exact).abs().max() < 0.3  # bfloat16 has 8 bits of mantissa


def test_confidence_head_learns_whether_the_class_is_right(synthetic_root):
    coords = torch.tensor([[0, 1, 1, 1], [0, 2, 2, 2], [0, 3, 3, 3], [1, 1, 1, 1]])
    logits = torch.zeros(4, 18)
    logits[0, 4] = logits[1, 4] = logits[2, 4] = logits[3, 4] = 5.0  # all predict class 4
    semantics = torch.full((2, 8, 8, 8), IGNORE_LABEL, dtype=torch.long)
    semantics[0, 1, 1, 1] = 4  # right
    semantics[0, 2, 2, 2] = FREE_LABEL  # wrong: the target is free
    semantics[1, 1, 1, 1] = 4  # right, but this sample has no targets
    has_target = torch.tensor([True, False])

    def loss(conf):
        out = OccOutput(coords, logits, torch.zeros(4), [], 2, None, torch.tensor(conf))
        return confidence_loss(out, semantics, has_target)

    good, bad = loss([5.0, -5.0, 9.0, -9.0]), loss([-5.0, 5.0, 9.0, -9.0])
    assert good < 0.01 < bad
    assert loss([5.0, -5.0, -9.0, 9.0]) == pytest.approx(float(good))  # voxels 2, 3 ignored

    cfg = make_test_config(synthetic_root)
    ds = NuScenesOccDataset(cfg, "train", augment=False, load_sup2d=True)
    batch = collate([ds[0], ds[1]])
    model = MinkOcc(cfg).train()
    phase = PhaseConfig(occ3d=True, lidar=False, render=False)
    targets = build_targets(batch, phase, free_label=cfg.classes.free_label)
    out = model(batch, occupied_target=targets.occupied)
    assert out.conf_logits.shape == (len(out.coords),)
    losses = Objective(cfg, GRID, None)(out, batch, targets, phase)
    losses["confidence"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.conf_head.parameters())
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.head.parameters())
    off = MinkOcc(make_test_config(synthetic_root, **{"model.confidence": "false"}))
    assert off.conf_head is None and off(batch).conf_logits is None


def test_transformer_config_is_validated(synthetic_root):
    with pytest.raises(ValueError, match="bottleneck.stride"):
        make_test_config(synthetic_root, **{"model.bottleneck.stride": 16})
    with pytest.raises(ValueError, match="bottleneck.type"):
        make_test_config(synthetic_root, **{"model.bottleneck.type": "conv"})
    with pytest.raises(ValueError, match="heads"):
        make_test_config(synthetic_root, **{"model.window_attention.heads": 3})
