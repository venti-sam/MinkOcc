"""Evaluation on the Occ3D validation split.

Each frame is scored on its own, as in the Occ3D protocol. With
``eval.neural_map.enabled`` the frames of a scene are also fused over time
(:mod:`minkocc.neural_map`) and the fused predictions are scored next to the
single-frame ones, on the same frames.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..config import Config
from ..constants import FREE_LABEL
from ..data import NuScenesOccDataset, collate, move_to_device
from ..engine.distributed import DistInfo, all_reduce_sum, unwrap
from ..models.minkocc import dense_prediction
from ..neural_map import SequenceFusion
from .metrics import OccupancyMetrics
from .rayiou import RayIoU, RayOrigins


def build_val_loader(cfg: Config, info: DistInfo | None = None) -> DataLoader:
    info = info or DistInfo()
    ds = NuScenesOccDataset(cfg, "val")
    idx = np.arange(len(ds))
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
        self.metrics = OccupancyMetrics(use_camera_mask=cfg.eval.use_camera_mask)
        self.ray = RayIoU(grid) if rayiou else None

    def update(self, pred: torch.Tensor, batch: dict, origins: list) -> None:
        self.metrics.update(pred, batch["occ3d_semantics"], batch["occ3d_mask_camera"])
        if self.ray is None:
            return
        for b, origin in enumerate(origins):
            gt = batch["occ3d_semantics"][b]
            if self.cfg.eval.rayiou_legacy_gt_camera_mask:
                gt = torch.where(
                    batch["occ3d_mask_camera"][b].bool(), gt, torch.full_like(gt, FREE_LABEL)
                )
            self.ray.update(pred[b], gt, origin)

    def compute(self, device: torch.device, info: DistInfo) -> dict:
        confusion = all_reduce_sum(self.metrics.confusion.to(device), info)
        frames = all_reduce_sum(torch.tensor([self.metrics.num_frames], device=device), info)
        total = OccupancyMetrics(use_camera_mask=self.cfg.eval.use_camera_mask)
        total.merge(confusion, int(frames.item()))
        result = total.compute()
        if self.ray is not None:
            counts = all_reduce_sum(self.ray.counts.to(device), info)
            ray_frames = all_reduce_sum(torch.tensor([self.ray.num_frames], device=device), info)
            ray_total = RayIoU(self.grid)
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
    scene's frames in time order, as :func:`build_val_loader` does.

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
    fusion, fused_scores = None, None
    unknown_count = torch.zeros(2, dtype=torch.float64, device=device)  # unknown, scored voxels
    if cfg.eval.neural_map.enabled:
        fusion = SequenceFusion(net.grid, cfg.eval.neural_map, device)
        fused_scores = _Scores(cfg, net.grid, cfg.eval.rayiou)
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
        if fusion is not None:
            fused, unknown = fusion.step(out, batch)
            fused_scores.update(fused, batch, ray_origins)
            scored = batch["occ3d_mask_camera"].bool()
            if not cfg.eval.use_camera_mask:
                scored = torch.ones_like(scored)
            unknown_count += torch.stack([(unknown & scored).sum(), scored.sum()]).double()
            arrays["semantics_fused"] = fused.cpu().numpy()
            arrays["unknown"] = unknown.cpu().numpy()
        if save_dir:
            for b, token in enumerate(batch["token"]):
                np.savez_compressed(
                    os.path.join(save_dir, f"{token}.npz"), **{k: v[b] for k, v in arrays.items()}
                )
    result = single.compute(device, info)
    if fused_scores is not None:
        result["neural_map"] = fused_scores.compute(device, info)
        unknown_count = all_reduce_sum(unknown_count, info)
        result["neural_map"]["unknown_fraction"] = float(
            unknown_count[0] / unknown_count[1].clamp(min=1)
        )
    net.train(was_training)
    return result


def _infos(dataset) -> list[dict]:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.infos
