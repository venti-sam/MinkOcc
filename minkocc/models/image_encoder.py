"""ResNet + FPN image encoder (torchvision)."""

from __future__ import annotations

import logging

import torch
import torchvision
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

from ..config import ImageEncoderConfig

log = logging.getLogger(__name__)

_STAGE_CHANNELS = {
    18: (64, 128, 256, 512),
    34: (64, 128, 256, 512),
    50: (256, 512, 1024, 2048),
    101: (256, 512, 1024, 2048),
}


class ImageEncoder(nn.Module):
    """Returns 5 FPN levels (strides 4, 8, 16, 32, 64), each with ``fpn_channels``."""

    def __init__(self, cfg: ImageEncoderConfig):
        super().__init__()
        if cfg.depth not in _STAGE_CHANNELS:
            raise ValueError(f"unsupported ResNet depth {cfg.depth}")
        weights = None
        if cfg.pretrained == "torchvision":
            weights = torchvision.models.get_weight(f"ResNet{cfg.depth}_Weights.IMAGENET1K_V1")
        resnet = getattr(torchvision.models, f"resnet{cfg.depth}")(weights=weights)
        if cfg.pretrained and cfg.pretrained != "torchvision":
            state = torch.load(cfg.pretrained, map_location="cpu")
            state = state.get("state_dict", state)
            missing, unexpected = resnet.load_state_dict(state, strict=False)
            log.info(
                "loaded %s (missing %d, unexpected %d keys)",
                cfg.pretrained,
                len(missing),
                len(unexpected),
            )
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stages = nn.ModuleList([resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4])
        self.fpn = FeaturePyramidNetwork(
            list(_STAGE_CHANNELS[cfg.depth]), cfg.fpn_channels, extra_blocks=LastLevelMaxPool()
        )
        self.out_channels = cfg.fpn_channels
        self.frozen_bn = cfg.frozen_bn
        self.checkpointing = cfg.checkpointing

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen_bn:
            # Keep ImageNet statistics (batch size 2 x 6 views is too small to re-estimate them).
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(images)
        feats = {}
        for i, stage in enumerate(self.stages):
            if self.checkpointing and self.training and x.requires_grad:
                x = checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
            feats[str(i)] = x
        return list(self.fpn(feats).values())
