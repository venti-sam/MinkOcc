"""The MinkOcc model: image encoder -> voxel encoder -> sparse U-Net -> head.

Camera-LiDAR fusion (``model.fusion.type``):

* ``"deformable"``: voxels query the cameras with deformable cross-attention
  (:mod:`minkocc.models.fusion`) at the input voxels, at the decoder levels in
  ``fusion.decoder_strides`` (so completed voxels, which have no LiDAR point,
  still see the images before their occupancy is decided) and at the final
  voxels (image context for the semantic head). With ``model.depth`` a depth
  head on the FPN, supervised by projected LiDAR, makes the attention
  occlusion-aware.
* ``"point"``: the paper's fusion, image features sampled at each LiDAR point
  inside the voxel encoder.

Attention among voxels (:mod:`minkocc.models.voxel_transformer`):
``model.bottleneck`` makes one coarse decoder level dense and runs global
self-attention over it (it then carries that level's camera attention too),
and ``model.window_attention`` adds windowed self-attention to finer levels.

``model.depth_cue`` adds what the depth head says about each voxel (surface
inside it, in front, behind) before the keep-or-drop decision of the chosen
decoder levels, and ``model.decoder.keep_recall`` sets those decisions'
thresholds from the target voxels instead of p = 0.5.

With ``model.confidence`` a second head predicts, per voxel, the probability
that its class is right. :mod:`minkocc.neural_map` fuses frames with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from ..config import Config
from ..data.dataset import grid_spec_from_config
from ..sparse import SparseLinear, SparseSoftplus, SparseTensor, set_backend
from ..targets import PooledOccupancy
from .fusion import (
    CameraContext,
    CameraFusionLayer,
    DeformableCameraAttention,
    DepthCue,
    DepthHead,
    depth_bin_centres,
)
from .image_encoder import ImageEncoder
from .sparse_unet import DecoderLevel, GenerativeDecoder, SparseResNetEncoder
from .voxel_encoder import VoxelEncoder
from .voxel_transformer import DenseBottleneck, WindowAttention


@dataclass
class OccOutput:
    coords: torch.Tensor  # (N, 4) [batch, i, j, k] grid indices of predicted voxels
    logits: torch.Tensor  # (N, num_classes) semantic logits (the last class is free)
    occ_logits: torch.Tensor  # (N,) final-level occupancy logits
    levels: list[DecoderLevel]  # occupancy logits at every decoder level (for BCE)
    batch_size: int
    depth_logits: torch.Tensor | None = None  # (B * V, D, H_d, W_d) depth-bin logits
    conf_logits: torch.Tensor | None = None  # (N,) logit of "this voxel's class is right"


class MinkOcc(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        set_backend(cfg.model.sparse_backend)
        self.grid = grid_spec_from_config(cfg)
        self.num_classes = cfg.classes.num_classes
        mcfg = cfg.model
        point_dims = 4 + (1 if cfg.data.num_sweeps > 1 else 0)
        use_image = mcfg.voxel.use_image
        deformable = use_image and mcfg.fusion.type == "deformable"
        self.image_encoder = ImageEncoder(mcfg.image) if use_image else None
        img_ch = self.image_encoder.out_channels if use_image else 0

        self.depth_head = None
        self.depth_level = mcfg.depth.level
        if use_image and mcfg.depth.enabled:
            self.depth_head = DepthHead(img_ch, mcfg.depth)
            self.depth_step = float(mcfg.depth.bins[2])
            self.register_buffer("depth_centres", depth_bin_centres(mcfg.depth), persistent=False)
        depth_aware = deformable and mcfg.fusion.depth_aware

        self.voxel_encoder = VoxelEncoder(
            mcfg.voxel, self.grid, point_dims, img_ch, point_fusion=not deformable
        )
        vox_ch = self.voxel_encoder.out_channels
        self.input_fusion = (
            CameraFusionLayer(vox_ch, img_ch, self.grid, mcfg.fusion, depth_aware)
            if deformable
            else None
        )
        self.encoder = SparseResNetEncoder(vox_ch, mcfg.backbone)
        enc_ch = self.encoder.out_channels  # decoder level with stride s has enc_ch[log2(s) - 1]

        def channels(stride: int) -> int:
            return enc_ch[int(math.log2(stride)) - 1]

        bottleneck = None
        bcfg = mcfg.bottleneck
        if bcfg.type == "transformer":
            # The bottleneck's layers carry the camera attention of its level.
            with_cameras = deformable and bcfg.stride in mcfg.fusion.decoder_strides
            bottleneck = DenseBottleneck(
                channels(bcfg.stride),
                img_ch,
                self.grid,
                bcfg,
                mcfg.fusion if with_cameras else None,
                depth_aware,
            )
        fusers = {}
        if deformable:
            for s in mcfg.fusion.decoder_strides:
                if bottleneck is None or s != bcfg.stride:
                    fusers[s] = CameraFusionLayer(
                        channels(s), img_ch, self.grid, mcfg.fusion, depth_aware
                    )
        windows = {
            s: WindowAttention(channels(s), self.grid, mcfg.window_attention)
            for s in mcfg.window_attention.strides
        }
        cues = {
            s: DepthCue(
                channels(s) if s > 1 else mcfg.decoder.out_channels,
                self.grid,
                mcfg.depth_cue.hidden,
            )
            for s in mcfg.depth_cue.strides
        }
        self.decoder = GenerativeDecoder(enc_ch, mcfg.decoder, fusers, bottleneck, windows, cues)
        self.final_fusion = None
        head_in = mcfg.decoder.out_channels
        if deformable and mcfg.fusion.final:
            self.final_fusion = DeformableCameraAttention(
                head_in, img_ch, mcfg.fusion.final_channels, self.grid, mcfg.fusion, depth_aware
            )
            head_in += mcfg.fusion.final_channels
        self.head = nn.Sequential(
            SparseLinear(head_in, mcfg.decoder.head_hidden),
            SparseSoftplus(),
            SparseLinear(mcfg.decoder.head_hidden, self.num_classes),
        )
        self.conf_head = None
        if mcfg.confidence:
            self.conf_head = nn.Sequential(
                SparseLinear(head_in, mcfg.decoder.head_hidden),
                SparseSoftplus(),
                SparseLinear(mcfg.decoder.head_hidden, 1),
            )

    def forward(self, batch: dict, occupied_target: torch.Tensor | None = None) -> OccOutput:
        """Args:
        batch: collated batch on the model's device.
        occupied_target: (B, X, Y, Z) bool; during training these voxels are
            never pruned at intermediate decoder levels.
        """
        points = batch["points"]
        img_feats, img_hw, ctx, depth_logits = None, None, None, None
        if self.image_encoder is not None:
            images = batch["images"]
            img_hw = tuple(images.shape[-2:])
            img_feats = self.image_encoder(images.flatten(0, 1))
            depth_prob = None
            if self.depth_head is not None:
                depth_logits = self.depth_head(img_feats[self.depth_level])
                depth_prob = depth_logits.float().softmax(1)
            ctx = CameraContext(
                img_feats,
                batch["img_from_grid"],
                img_hw,
                depth_prob,
                getattr(self, "depth_centres", None),
                getattr(self, "depth_step", 0.0),
            )

        if self.input_fusion is not None:
            vox, means = self.voxel_encoder(points, return_means=True)
            vox = self.input_fusion(vox, ctx, ref_xyz=means)
        else:
            vox = self.voxel_encoder(points, img_feats, batch.get("img_from_grid"), img_hw)
        feats = self.encoder(vox)
        keep_fn = PooledOccupancy(occupied_target) if occupied_target is not None else None
        dec = self.decoder(feats, keep_fn, context=ctx)
        final = dec.final
        if self.final_fusion is not None:
            image_context = self.final_fusion(final.feats, final.coords, final.stride, ctx)
            final = final.replace_feats(
                torch.cat([final.feats, image_context.to(final.feats.dtype)], 1)
            )
        logits = self.head(final).feats
        conf = self.conf_head(final).feats[:, 0] if self.conf_head is not None else None
        return OccOutput(
            final.coords, logits, dec.final_occ_logits, dec.levels, len(points), depth_logits, conf
        )

    @torch.no_grad()
    def predict(self, batch: dict) -> torch.Tensor:
        """Dense (B, X, Y, Z) uint8 semantic grid; unpredicted voxels are free."""
        out = self(batch)
        return dense_prediction(out, self.grid.shape)


def dense_prediction(out: OccOutput, shape) -> torch.Tensor:
    grid = torch.full(
        (out.batch_size, *shape),
        out.logits.shape[1] - 1,  # the last class is free
        dtype=torch.uint8,
        device=out.logits.device,
    )
    labels = out.logits.argmax(dim=1).to(torch.uint8)
    c = out.coords
    size = torch.tensor(shape, device=c.device)
    ok = ((c[:, 1:] >= 0) & (c[:, 1:] < size)).all(dim=1)
    c, labels = c[ok], labels[ok]
    grid[c[:, 0], c[:, 1], c[:, 2], c[:, 3]] = labels
    return grid


def sparse_output_to_tensor(out: OccOutput) -> SparseTensor:
    return SparseTensor(out.coords, out.logits, 1, out.batch_size)
