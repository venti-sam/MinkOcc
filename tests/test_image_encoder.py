"""The image backbones behind ``model.image.backbone`` (random weights, no download)."""

import pytest
import torch
from torch import nn

from minkocc.config import ImageEncoderConfig
from minkocc.engine.trainer import param_groups
from minkocc.models.image_encoder import ImageEncoder

VIT = "vit_small_patch16_dinov3.lvd1689m"
CONVNEXT = "convnext_atto.d2_in1k"


def _encoder(**kwargs) -> ImageEncoder:
    if kwargs.get("backbone") == "timm":
        pytest.importorskip("timm")
    return ImageEncoder(ImageEncoderConfig(pretrained="", fpn_channels=16, **kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backbone": "timm", "name": VIT},
        {"backbone": "timm", "name": CONVNEXT},
        {"backbone": "resnet", "depth": 18},
    ],
    ids=["vit", "convnext", "resnet"],
)
def test_every_backbone_gives_the_same_pyramid_and_trains(kwargs):
    enc = _encoder(**kwargs).train()
    feats = enc(torch.randn(2, 3, 64, 96))
    assert [tuple(f.shape[1:]) for f in feats] == [
        (16, 16, 24),
        (16, 8, 12),
        (16, 4, 6),
        (16, 2, 3),
        (16, 1, 2),
    ]
    sum(f.mean() for f in feats).backward()
    # No dead parameters: DistributedDataParallel would stop on one.
    dead = [n for n, p in enc.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not dead, dead


def test_frozen_backbone_trains_only_the_pyramid_and_fpn():
    enc = _encoder(backbone="timm", name=VIT, frozen=True).train()
    backbone = enc.backbone_parameters()
    assert backbone and not any(p.requires_grad for p in backbone)
    assert not enc.backbone.body.training and enc.backbone.pyramid.training and enc.fpn.training
    sum(f.mean() for f in enc(torch.randn(1, 3, 64, 96))).backward()
    trained = {id(p) for p in enc.parameters() if p.grad is not None}
    assert trained and not trained & {id(p) for p in backbone}


def test_pretrained_backbone_gets_its_own_learning_rate():
    enc = _encoder(backbone="timm", name=VIT)
    model = nn.ModuleDict({"image_encoder": enc, "head": nn.Linear(4, 4)})
    assert len(param_groups(model, 1.0)) == 1
    fast, slow = param_groups(model, 0.1)
    assert slow["lr_scale"] == 0.1 and "lr_scale" not in fast
    backbone = {id(p) for p in enc.backbone_parameters()}
    assert {id(p) for p in slow["params"]} == backbone
    # The ViT pyramid and the FPN start from random weights: full learning rate.
    assert {id(p) for p in fast["params"]} >= {id(p) for p in enc.fpn.parameters()}
    assert {id(p) for p in fast["params"]} >= {id(p) for p in enc.backbone.pyramid.parameters()}
    # Nothing to slow down once the backbone is frozen.
    frozen = nn.ModuleDict({"image_encoder": _encoder(backbone="timm", name=VIT, frozen=True)})
    assert len(param_groups(frozen, 0.1)) == 1


def test_patch_14_vit_is_refused():
    pytest.importorskip("timm")
    with pytest.raises(ValueError, match="patch size 14"):
        _encoder(backbone="timm", name="vit_small_patch14_dinov2.lvd142m")
