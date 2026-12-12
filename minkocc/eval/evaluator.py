"""Evaluation on the Occ3D validation split.

Each frame is scored on its own, as in the Occ3D protocol. With
``eval.neural_map.enabled`` the frames of a scene are also fused over time
(:mod:`minkocc.neural_map`) and the fused predictions are scored next to the
single-frame ones, on the same frames.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..config import Config
from ..data import NuScenesOccDataset, collate, move_to_device
from ..engine.distributed import DistInfo, all_reduce_sum, unwrap
from ..models.minkocc import dense_prediction
from ..neural_map import SequenceFusion
from .metrics import OccupancyMetrics
from .rayiou import RayIoU, RayOrigins


def build_val_loader(
    cfg: Config, info: DistInfo | None = None, scene_stride: int = 1
) -> DataLoader:
    """The val split; with ``scene_stride`` n > 1 only every n-th scene (whole
    scenes, so the neural map still sees consecutive frames)."""
    info = info or DistInfo()
    ds = NuScenesOccDataset(cfg, "val")
    idx = np.arange(len(ds))
    if scene_stride > 1:
        names = sorted({i["scene_name"] for i in ds.infos})
        kept = set(names[::scene_stride])
        idx = np.asarray([i for i in idx.tolist() if ds.infos[i]["scene_name"] in kept], np.int64)
    if cfg.eval.max_samples > 0:
        idx = idx[: cfg.eval.max_samples]
    if cfg.eval.neural_map.enabled:
        # Whole scenes per process, in time order: the map needs consecutive frames.
        scenes: dict[str, list[int]] = {}
        for i in idx.tolist():
            scenes.setdefault(ds.infos[i]["scene_name"], []).append(i)
        mine = list(scenes.values())[info.rank :: info.world_size]
        idx = np.asarray([i for frames in mine for i in frames], dtype=np.int64)
    else:
        idx = idx[info.rank :: info.world_size]
    return DataLoader(
        Subset(ds, idx.tolist()),
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
    )


class _Scores:
    """Occ3D mIoU and RayIoU of one kind of prediction, summed over processes."""

    def __init__(self, cfg: Config, grid, rayiou: bool):
        self.cfg, self.grid = cfg, grid
        self.metrics = OccupancyMetrics(cfg.classes, cfg.eval.use_camera_mask)
        self.ray = RayIoU(grid, cfg.classes) if rayiou else None

    def update(self, pred: torch.Tensor, batch: dict, origins: list) -> None:
        self.metrics.update(pred, batch["occ3d_semantics"], batch["occ3d_mask_camera"])
        if self.ray is None:
            return
        for b, origin in enumerate(origins):
            gt = batch["occ3d_semantics"][b]
            if self.cfg.eval.rayiou_legacy_gt_camera_mask:
                gt = torch.where(
                    batch["occ3d_mask_camera"][b].bool(),
                    gt,
                    torch.full_like(gt, self.cfg.classes.free_label),
                )
            self.ray.update(pred[b], gt, origin)

    def compute(self, device: torch.device, info: DistInfo) -> dict:
        confusion = all_reduce_sum(self.metrics.confusion.to(device), info)
        frames = all_reduce_sum(torch.tensor([self.metrics.num_frames], device=device), info)
        total = OccupancyMetrics(self.cfg.classes, self.cfg.eval.use_camera_mask)
        total.merge(confusion, int(frames.item()))
        result = total.compute()
        if self.ray is not None:
            counts = all_reduce_sum(self.ray.counts.to(device), info)
            ray_frames = all_reduce_sum(torch.tensor([self.ray.num_frames], device=device), info)
            ray_total = RayIoU(self.grid, self.cfg.classes)
            ray_total.merge(counts, int(ray_frames.item()))
            result.update({k: v for k, v in ray_total.compute().items() if k != "num_frames"})
        return result


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    cfg: Config,
    device: torch.device,
    info: DistInfo | None = None,
    save_dir: str | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict:
    """Occ3D mIoU (and RayIoU) over ``loader``; with DDP the counts are summed over ranks.

    With ``eval.neural_map.enabled`` the result also has a ``"neural_map"``
    entry: the same metrics for the predictions fused over each scene, and
    ``unknown_fraction``, the share of scored voxels the fused map knows
    nothing about (they count as free). The loader must then yield each
    scene's frames in time order, as :func:`build_val_loader` does. The map
    takes its variances from the first entry of
    ``eval.neural_map.variance_from``; each further entry fuses the same
    predictions again and is reported as ``"neural_map_<entry>"``.

    ``save_dir`` writes each prediction to ``{save_dir}/{token}.npz`` (key
    ``semantics``, uint8 (X, Y, Z), ego frame) for external tools; with the
    neural map also ``semantics_fused`` and the bool mask ``unknown``.
    """
    info = info or DistInfo()
    net = unwrap(model)
    was_training = net.training
    net.eval()
    infos = _infos(loader.dataset)
    origins = RayOrigins(infos) if cfg.eval.rayiou else None
    single = _Scores(cfg, net.grid, cfg.eval.rayiou)
    fusions: dict[str, _Fused] = {}
    if cfg.eval.neural_map.enabled:
        for source in cfg.eval.neural_map.variance_from:
            fusions[source] = _Fused(
                SequenceFusion(net.grid, cfg.eval.neural_map, device, source, classes=cfg.classes),
                _Scores(cfg, net.grid, cfg.eval.rayiou),
                torch.zeros(2, dtype=torch.float64, device=device),  # unknown, scored voxels
            )
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for batch in loader:
        batch = move_to_device(batch, device)
        with torch.autocast(
            device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
        ):
            out = net(batch)
        pred = dense_prediction(out, net.grid.shape)
        ray_origins = (
            [origins(infos[i]) for i in batch["index"].tolist()] if origins is not None else []
        )
        single.update(pred, batch, ray_origins)
        arrays = {"semantics": pred.cpu().numpy()}
        if fusions:
            scored = batch["occ3d_mask_camera"].bool()
            if not cfg.eval.use_camera_mask:
                scored = torch.ones_like(scored)
        for n, f in enumerate(fusions.values()):
            fused, unknown = f.fusion.step(out, batch)
            f.scores.update(fused, batch, ray_origins)
            f.unknown += torch.stack([(unknown & scored).sum(), scored.sum()]).double()
            if n == 0:
                arrays["semantics_fused"] = fused.cpu().numpy()
                arrays["unknown"] = unknown.cpu().numpy()
        if save_dir:
            for b, token in enumerate(batch["token"]):
                np.savez_compressed(
                    os.path.join(save_dir, f"{token}.npz"), **{k: v[b] for k, v in arrays.items()}
                )
    result = single.compute(device, info)
    for n, (source, f) in enumerate(fusions.items()):
        fused = f.scores.compute(device, info)
        unknown = all_reduce_sum(f.unknown, info)
        fused["unknown_fraction"] = float(unknown[0] / unknown[1].clamp(min=1))
        fused["variance_from"] = source
        result["neural_map" if n == 0 else f"neural_map_{source}"] = fused
    net.train(was_training)
    return result


@dataclass
class _Fused:
    """One fusion of the predictions over each scene, and its scores."""

    fusion: SequenceFusion
    scores: _Scores
    unknown: torch.Tensor  # (2,) float64: unknown voxels, scored voxels


def _infos(dataset) -> list[dict]:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.infos
