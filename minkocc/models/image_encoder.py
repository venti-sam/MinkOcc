"""Image encoder: a pretrained backbone and an FPN.

``model.image.backbone`` picks the backbone:

* ``timm``: any timm model, named by ``model.image.name``. The default is a
  DINOv3 ViT: self-supervised, so there are no human labels behind the image
  features either. A hierarchical network (ConvNeXt, Swin) gives its stages
  at strides 4 to 32. A plain ViT has one resolution, so four blocks spread
  over its depth are resampled to those strides, shallow blocks to the fine
  levels (as in DPT), with the widths of ViTDet's simple feature pyramid.
* ``resnet``: torchvision ResNet-``depth``, the paper's ResNet-50
  (configs/ablations/resnet50.yaml).

The images arrive ImageNet-normalised (:func:`minkocc.data.augment.normalize_image`),
which is what both kinds of weights expect.
"""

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
_PUBLISHED = (
    "default",
    "torchvision",
    "timm",
)  # values of ``pretrained`` that mean "the published weights"
_STRIDES = (4, 8, 16, 32)


class _ResNet(nn.Module):
    """torchvision ResNet: the outputs of its four stages."""

    def __init__(self, cfg: ImageEncoderConfig):
        super().__init__()
        if cfg.depth not in _STAGE_CHANNELS:
            raise ValueError(f"unsupported ResNet depth {cfg.depth}")
        weights = None
        if cfg.pretrained in _PUBLISHED:
            weights = torchvision.models.get_weight(f"ResNet{cfg.depth}_Weights.IMAGENET1K_V1")
        resnet = getattr(torchvision.models, f"resnet{cfg.depth}")(weights=weights)
        if cfg.pretrained and cfg.pretrained not in _PUBLISHED:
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
        self.channels = list(_STAGE_CHANNELS[cfg.depth])
        self.checkpointing = cfg.checkpointing

    def pretrained_modules(self) -> list[nn.Module]:
        return [self.stem, self.stages]

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(images)
        feats = []
        for stage in self.stages:
            if self.checkpointing and self.training and x.requires_grad:
                x = checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
            feats.append(x)
        return feats


class _SimplePyramid(nn.Module):
    """Four ViT maps at the patch stride p -> strides p/4, p/2, p and 2p."""

    def __init__(self, width: int):
        super().__init__()
        half, quarter = width // 2, width // 4
        self.channels = [quarter, half, width, width]
        self.ops = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(width, half, 2, stride=2),
                    nn.GroupNorm(1, half),
                    nn.GELU(),
                    nn.ConvTranspose2d(half, quarter, 2, stride=2),
                ),
                nn.ConvTranspose2d(width, half, 2, stride=2),
                nn.Identity(),
                nn.MaxPool2d(2),
            ]
        )

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return [op(f) for op, f in zip(self.ops, feats)]


class _Timm(nn.Module):
    """A timm model as four feature maps at strides 4, 8, 16 and 32."""

    def __init__(self, cfg: ImageEncoderConfig):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("model.image.backbone=timm needs timm: pip install timm") from e
        if not cfg.name:
            raise ValueError("model.image.backbone=timm needs model.image.name (a timm model)")
        published = cfg.pretrained in _PUBLISHED
        kwargs = {}
        if cfg.pretrained and not published:
            kwargs["checkpoint_path"] = cfg.pretrained
        if cfg.drop_path:
            kwargs["drop_path_rate"] = cfg.drop_path
        self.body = timm.create_model(cfg.name, pretrained=published, num_classes=0, **kwargs)
        info = list(self.body.feature_info)
        reductions = [int(i["reduction"]) for i in info]
        self.plain = len(set(reductions)) == 1
        if self.plain:
            if reductions[0] != 16:
                raise ValueError(
                    f"{cfg.name} has patch size {reductions[0]}; only patch-16 ViTs give the FPN "
                    "strides 4 to 32 (the DINOv3 ViTs are patch 16)"
                )
            self.indices = [len(info) * (k + 1) // 4 - 1 for k in range(4)]
            self.pyramid = _SimplePyramid(int(info[-1]["num_chs"]))
            self.channels = self.pyramid.channels
        else:
            missing = [s for s in _STRIDES if s not in reductions]
            if missing:
                raise ValueError(f"{cfg.name} has no feature map at strides {missing}")
            self.indices = [reductions.index(s) for s in _STRIDES]
            self.pyramid = None
            self.channels = [int(info[i]["num_chs"]) for i in self.indices]
        # Drop what the feature maps do not use (classifier head, and the final
        # norm of a hierarchical network), so that every parameter gets a gradient.
        self.body.prune_intermediate_layers(
            self.indices, prune_norm=not self.plain, prune_head=True
        )
        # timm applies this to ViT blocks; its ConvNeXt feature path ignores it.
        self.body.set_grad_checkpointing(cfg.checkpointing and not cfg.frozen)

    def pretrained_modules(self) -> list[nn.Module]:
        return [self.body]

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        extra = {"norm": True} if self.plain else {}
        feats = self.body.forward_intermediates(
            images, indices=self.indices, intermediates_only=True, **extra
        )
        return self.pyramid(feats) if self.pyramid is not None else list(feats)


class ImageEncoder(nn.Module):
    """Returns 5 FPN levels (strides 4, 8, 16, 32, 64), each with ``fpn_channels``."""

    def __init__(self, cfg: ImageEncoderConfig):
        super().__init__()
        if cfg.backbone == "resnet":
            self.backbone = _ResNet(cfg)
        elif cfg.backbone == "timm":
            self.backbone = _Timm(cfg)
        else:
            raise ValueError(f"unknown model.image.backbone {cfg.backbone!r} (resnet or timm)")
        self.fpn = FeaturePyramidNetwork(
            list(self.backbone.channels), cfg.fpn_channels, extra_blocks=LastLevelMaxPool()
        )
        self.out_channels = cfg.fpn_channels
        self.frozen_bn = cfg.frozen_bn
        self.frozen = cfg.frozen
        if self.frozen:
            for p in self.backbone_parameters():
                p.requires_grad_(False)

    def backbone_parameters(self) -> list[nn.Parameter]:
        """The parameters that come with pretrained weights.

        ``model.image.frozen`` keeps them fixed, and ``train.backbone_lr_mult``
        scales their learning rate. The pyramid of a ViT and the FPN start
        from random weights and are not among them.
        """
        return [p for m in self.backbone.pretrained_modules() for p in m.parameters()]

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.backbone.pretrained_modules():
            if self.frozen:
                module.eval()
            elif self.frozen_bn:
                # Keep ImageNet statistics (batch size 2 x 6 views is too small to re-estimate them).
                for m in module.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
        return self

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        feats = self.backbone(images)
        return list(self.fpn({str(i): f for i, f in enumerate(feats)}).values())
