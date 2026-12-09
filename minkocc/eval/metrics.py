"""Occ3D-nuScenes occupancy metrics.

Standard protocol (Occ3D ``Metric_mIoU``): voxels outside the camera mask are
dropped from *both* prediction and ground truth, then a confusion matrix is
accumulated over the 18 labels. mIoU averages the IoU of the 17 occupied
classes (``free`` excluded). The old code instead set ground truth to free
outside the mask while keeping the predictions there, which counted every
predicted voxel in unobserved space as a false positive.

Geometry IoU treats every non-free label as "occupied".
"""

from __future__ import annotations

import numpy as np
import torch

from ..constants import FREE_LABEL, NUM_CLASSES, OCC3D_CLASSES


class OccupancyMetrics:
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        free_label: int = FREE_LABEL,
        use_camera_mask: bool = True,
    ):
        self.num_classes = num_classes
        self.free_label = free_label
        self.use_camera_mask = use_camera_mask
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64)
        self.num_frames = 0

    def reset(self) -> None:
        self.confusion.zero_()
        self.num_frames = 0

    @torch.no_grad()
    def update(self, pred, gt, mask_camera=None) -> None:
        """Add a batch of (B, X, Y, Z) or (X, Y, Z) predictions and labels."""
        pred, gt = torch.as_tensor(pred), torch.as_tensor(gt)
        if pred.shape != gt.shape:
            raise ValueError(f"prediction {tuple(pred.shape)} vs ground truth {tuple(gt.shape)}")
        self.num_frames += pred.shape[0] if pred.dim() == 4 else 1
        pred, gt = pred.reshape(-1).long(), gt.reshape(-1).long()
        if self.use_camera_mask:
            if mask_camera is None:
                raise ValueError("mask_camera is required when use_camera_mask is set")
            keep = torch.as_tensor(mask_camera, device=pred.device).reshape(-1).bool()
            pred, gt = pred[keep], gt[keep]
        k = self.num_classes
        valid = (gt >= 0) & (gt < k) & (pred >= 0) & (pred < k)
        idx = gt[valid] * k + pred[valid]
        self.confusion += torch.bincount(idx, minlength=k * k).reshape(k, k).double().cpu()

    def merge(self, confusion: torch.Tensor, num_frames: int = 0) -> None:
        self.confusion += confusion.double().cpu()
        self.num_frames += num_frames

    def per_class_iou(self) -> np.ndarray:
        c = self.confusion.numpy()
        tp = np.diag(c)
        denom = c.sum(0) + c.sum(1) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, tp / denom, np.nan)

    def geometry_iou(self) -> float:
        c = self.confusion.numpy()
        f = self.free_label
        occ = [i for i in range(self.num_classes) if i != f]
        tp = c[np.ix_(occ, occ)].sum()
        fp = c[f, occ].sum()  # gt free, predicted occupied
        fn = c[occ, f].sum()
        denom = tp + fp + fn
        return float(tp / denom) if denom > 0 else float("nan")

    def compute(self) -> dict:
        iou = self.per_class_iou()
        occupied = [i for i in range(self.num_classes) if i != self.free_label]
        names = (
            OCC3D_CLASSES
            if self.num_classes == len(OCC3D_CLASSES)
            else [str(i) for i in range(self.num_classes)]
        )
        return {
            "mIoU": float(np.nanmean(iou[occupied])) * 100.0,
            "geometry_IoU": self.geometry_iou() * 100.0,
            "per_class_IoU": {names[i]: float(iou[i]) * 100.0 for i in occupied},
            "num_frames": self.num_frames,
        }


def format_metrics(result: dict) -> str:
    ray = result.get("per_class_RayIoU")
    lines = [f"{'class':<22}{'IoU':>8}" + (f"{'RayIoU':>9}" if ray else "")]
    for name, v in result["per_class_IoU"].items():
        lines.append(f"{name:<22}{v:8.2f}" + (f"{ray[name]:9.2f}" if ray else ""))
    lines.append(f"{'mIoU':<22}{result['mIoU']:8.2f}")
    lines.append(f"{'geometry IoU':<22}{result['geometry_IoU']:8.2f}")
    if ray:
        lines.append(f"{'RayIoU':<22}{result['RayIoU']:8.2f}")
        for key in sorted(k for k in result if k.startswith("RayIoU@")):
            lines.append(f"{key:<22}{result[key]:8.2f}")
    lines.append(f"frames: {result['num_frames']}")
    fused = result.get("neural_map")
    if fused:
        source = _VARIANCE_NAMES.get(fused.get("variance_from"), "the confidence head")
        lines += [
            "",
            "With the neural map (each scene's predictions fused over time,"
            f" variance from {source}):",
        ]
        lines.append(format_metrics(fused))
        lines += _fused_summary(result, fused)
    for key in sorted(k for k in result if k.startswith("neural_map_")):
        other = result[key]
        lines += [
            "",
            f"With the neural map, variance from {_VARIANCE_NAMES[other['variance_from']]}:",
        ]
        lines += _fused_summary(result, other)
    return "\n".join(lines)


_VARIANCE_NAMES = {"confidence": "the confidence head", "class_prob": "the class probability"}


def _fused_summary(single: dict, fused: dict) -> list[str]:
    """Unknown share and the change from single-frame scores."""
    lines = [f"unknown voxels (scored as free): {fused['unknown_fraction'] * 100:.1f}%"]
    for key in ("mIoU", "geometry_IoU", "RayIoU"):
        if key in fused:
            lines.append(
                f"{key}: {single[key]:.2f} -> {fused[key]:.2f} ({fused[key] - single[key]:+.2f})"
            )
    return lines
