"""Evaluation on the Occ3D validation split."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..config import Config
from ..constants import FREE_LABEL
from ..data import NuScenesOccDataset, collate, move_to_device
from ..engine.distributed import DistInfo, all_reduce_sum, unwrap
from .metrics import OccupancyMetrics
from .rayiou import RayIoU, RayOrigins


def build_val_loader(cfg: Config, info: DistInfo | None = None) -> DataLoader:
    info = info or DistInfo()
    ds = NuScenesOccDataset(cfg, "val")
    idx = np.arange(len(ds))
    if cfg.eval.max_samples > 0:
        idx = idx[: cfg.eval.max_samples]
    idx = idx[info.rank :: info.world_size]
    return DataLoader(
        Subset(ds, idx.tolist()),
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
    )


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

    ``save_dir`` writes each prediction to ``{save_dir}/{token}.npz`` (key
    ``semantics``, uint8 (X, Y, Z), ego frame) for external tools.
    """
    info = info or DistInfo()
    net = unwrap(model)
    was_training = net.training
    net.eval()
    metrics = OccupancyMetrics(use_camera_mask=cfg.eval.use_camera_mask)
    ray = RayIoU(net.grid) if cfg.eval.rayiou else None
    infos = _infos(loader.dataset)
    origins = RayOrigins(infos) if ray is not None else None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for batch in loader:
        batch = move_to_device(batch, device)
        with torch.autocast(
            device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
        ):
            pred = net.predict(batch)
        metrics.update(pred, batch["occ3d_semantics"], batch["occ3d_mask_camera"])
        if ray is not None:
            for b, index in enumerate(batch["index"].tolist()):
                gt = batch["occ3d_semantics"][b]
                if cfg.eval.rayiou_legacy_gt_camera_mask:
                    gt = torch.where(
                        batch["occ3d_mask_camera"][b].bool(), gt, torch.full_like(gt, FREE_LABEL)
                    )
                ray.update(pred[b], gt, origins(infos[index]))
        if save_dir:
            for token, p in zip(batch["token"], pred.cpu().numpy()):
                np.savez_compressed(os.path.join(save_dir, f"{token}.npz"), semantics=p)
    confusion = all_reduce_sum(metrics.confusion.to(device), info)
    frames = all_reduce_sum(torch.tensor([metrics.num_frames], device=device), info)
    total = OccupancyMetrics(use_camera_mask=cfg.eval.use_camera_mask)
    total.merge(confusion, int(frames.item()))
    result = total.compute()
    if ray is not None:
        counts = all_reduce_sum(ray.counts.to(device), info)
        ray_frames = all_reduce_sum(torch.tensor([ray.num_frames], device=device), info)
        ray_total = RayIoU(net.grid)
        ray_total.merge(counts, int(ray_frames.item()))
        result.update({k: v for k, v in ray_total.compute().items() if k != "num_frames"})
    net.train(was_training)
    return result


def _infos(dataset) -> list[dict]:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.infos
