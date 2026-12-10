"""Learned keep thresholds of the generative decoder, and the depth cue inside the model."""

import pytest
import torch

from minkocc.config import DecoderConfig, PhaseConfig, load_config
from minkocc.data import NuScenesOccDataset, collate
from minkocc.losses import Objective
from minkocc.models import MinkOcc
from minkocc.models.sparse_unet import KEEP_FLOOR, GenerativeDecoder
from minkocc.targets import build_targets

from .conftest import GRID, make_test_config


def _decoder(**kw):
    cfg = DecoderConfig(keep_recall=(0.9, 0.9, 0.9), keep_momentum=0.0, **kw)
    return GenerativeDecoder((8, 16, 16, 32), cfg)


def test_threshold_tracks_the_logit_that_keeps_the_recall():
    dec = _decoder()
    logits = torch.linspace(-4, 4, 1001)
    target = torch.ones(1001, dtype=torch.bool)
    dec._track(0, logits, target)
    assert dec.keep_threshold[0].item() == pytest.approx(-3.2, abs=0.01)  # 10% lie below
    assert dec.keep_threshold[1:].abs().sum() == 0

    dec._track(1, torch.linspace(2, 6, 1001), target)  # positives all above 0: stays at p = 0.5
    assert dec.keep_threshold[1].item() == 0.0
    dec._track(2, torch.linspace(-40, -30, 1001), target)  # never below the floor
    assert dec.keep_threshold[2].item() == KEEP_FLOOR

    before = dec.keep_threshold.clone()
    few = torch.zeros(1001, dtype=torch.bool)
    few[:5] = True  # too few positives to say anything
    dec._track(0, logits - 9, few)
    assert torch.equal(dec.keep_threshold, before)
    # Only the target voxels count, and a running average moves it gradually.
    slow = GenerativeDecoder(
        (8, 16, 16, 32), DecoderConfig(keep_recall=(0.9, 0.9, 0.9), keep_momentum=0.5)
    )
    slow._track(0, torch.cat([logits, torch.full((500,), 50.0)]), torch.arange(1501) < 1001)
    assert slow.keep_threshold[0].item() == pytest.approx(-1.6, abs=0.01)


def test_zero_recall_and_no_recall_leave_the_threshold_alone():
    off = GenerativeDecoder((8, 16, 16, 32), DecoderConfig())
    off._track(0, torch.randn(100) - 5, torch.ones(100, dtype=torch.bool))
    assert off.keep_threshold.abs().sum() == 0
    part = GenerativeDecoder(
        (8, 16, 16, 32), DecoderConfig(keep_recall=(0.0, 0.9, 0.0), keep_momentum=0.0)
    )
    for i in range(3):
        part._track(i, torch.linspace(-4, 4, 100), torch.ones(100, dtype=torch.bool))
    assert part.keep_threshold[0] == 0 and part.keep_threshold[2] == 0
    assert part.keep_threshold[1] < -3


def test_model_with_thresholds_and_depth_cues_trains_and_keeps_its_thresholds(synthetic_root):
    cfg = make_test_config(
        synthetic_root,
        **{
            "model.decoder.keep_recall": "[0.99, 0.99, 0.99]",
            "model.decoder.keep_momentum": 0.5,
            "model.depth_cue.strides": "[4, 2, 1]",
            "model.depth_cue.hidden": 8,
        },
    )
    ds = NuScenesOccDataset(cfg, "train", augment=False, load_sup2d=True)
    batch = collate([ds[0], ds[1]])
    torch.manual_seed(0)
    model = MinkOcc(cfg).train()
    assert set(model.decoder.depth_cues.keys()) == {"4", "2", "1"}
    phase = PhaseConfig(occ3d=True, lidar=False, render=False)
    targets = build_targets(batch, phase, free_label=cfg.classes.free_label)
    out = model(batch, occupied_target=targets.occupied)
    losses = Objective(cfg, GRID, None)(out, batch, targets, phase)
    sum(losses.values()).backward()
    assert model.decoder.keep_threshold.min() <= 0 and model.decoder.keep_threshold.abs().sum() > 0
    for s in ("4", "2", "1"):
        assert model.decoder.depth_cues[s].mlp[-1].weight.grad.abs().sum() > 0

    state = model.state_dict()
    assert "decoder.keep_threshold" in state  # the thresholds are in the checkpoint
    other = MinkOcc(cfg).eval()
    other.load_state_dict(state)
    assert torch.equal(other.decoder.keep_threshold, model.decoder.keep_threshold)
    with torch.no_grad():  # a lower cut keeps at least as many voxels at inference
        model.eval()
        kept = len(model(batch).coords)
        model.decoder.keep_threshold.zero_()
        assert len(model(batch).coords) <= kept


def test_threshold_and_cue_configs_are_validated():
    base = ["data.root=x"]
    load_config(None, [*base, "model.decoder.keep_recall=[0.99, 0.99, 0.98]"])
    load_config(None, [*base, "model.depth_cue.strides=[4, 2, 1]"])
    for bad in (
        "model.decoder.keep_recall=[0.99, 0.99]",  # one per intermediate level
        "model.decoder.keep_recall=[0.99, 1.0, 0.9]",
        "model.decoder.keep_momentum=1.0",
        "loss.class_weights.min_count=-1",
        "model.depth_cue.strides=[3]",
        "model.depth_cue.strides=[2, 2]",
    ):
        with pytest.raises(ValueError):
            load_config(None, [*base, bad])
    no_depth = ["model.depth.enabled=false", "model.fusion.depth_aware=false"]
    with pytest.raises(ValueError, match="depth_cue"):
        load_config(None, [*base, "model.depth_cue.strides=[2]", *no_depth])
    with pytest.raises(ValueError, match="from_targets"):
        load_config(None, [*base, "model.depth.from_targets=true", *no_depth])
