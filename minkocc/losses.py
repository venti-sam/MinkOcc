"""Training losses.

* :func:`occupancy_bce`  BCE on every decoder level, unknown voxels ignored.
* :func:`semantic_ce`    3D CE with class weights, averaged over the samples
                         that have targets (not over the whole batch).
* :func:`render_loss`    2D CE of rendered class distributions against
                         confidence-weighted pseudo-labels, plus a coverage
                         (opacity) term.
* :class:`Objective`     combines them for a training phase.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config, PhaseConfig
from .constants import (
    IGNORE_LABEL,
    SKY_LABEL,
    STATE_FREE,
    STATE_OCCUPIED,
    STATE_UNKNOWN,
)
from .geometry import GridSpec, pixel_rays, scale_intrinsics
from .models.minkocc import OccOutput
from .rendering import render_rays
from .targets import Targets, lookup_grid, pool_grid

# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------


def effective_number_weights(counts, beta: float, min_count: float = 0.0) -> np.ndarray:
    """Class-balanced weights (Cui et al. 2019): (1 - beta) / (1 - beta ** n_c).

    Normalised to mean 1 over classes with a non-zero count; absent classes get 0.
    With raw voxel counts in the millions every class saturates and the weights
    are uniform unless beta is very close to 1, hence the per-frame counts and
    beta = 0.999 default (the paper's beta = 0.9 does not say how n_c is scaled).

    The weight grows without bound as ``n_c`` goes to 0 (n = 0.005 voxels per
    frame weighs 2000 times a class of 10), so a class below ``min_count`` is
    treated as absent. Zero-label targets hit this: the 2D segmenter almost
    never finds a trailer, and without the floor those few voxels would carry
    nearly all of the weight.
    """
    counts = np.asarray(counts, dtype=np.float64)
    w = np.zeros_like(counts)
    present = (counts > 0) & (counts >= min_count)
    w[present] = (1.0 - beta) / (1.0 - np.power(beta, counts[present]))
    if present.any():
        w[present] /= w[present].mean()
    return w


def compute_class_counts(
    occ3d_paths: list[str], num_classes: int, use_camera_mask: bool = True
) -> dict:
    """Mean number of voxels per frame and class over the given Occ3D label files."""
    total = np.zeros(num_classes, dtype=np.float64)
    for path in occ3d_paths:
        with np.load(path) as d:
            sem = d["semantics"]
            if use_camera_mask:
                sem = sem[d["mask_camera"].astype(bool)]
        total += np.bincount(sem.reshape(-1), minlength=num_classes)[:num_classes]
    n = max(len(occ3d_paths), 1)
    return {
        "counts": (total / n).tolist(),
        "num_frames": len(occ3d_paths),
        "unit": "mean voxels per frame" + (" inside the camera mask" if use_camera_mask else ""),
    }


def compute_lidar_class_counts(target_paths: list[str], num_classes: int) -> dict:
    """Mean voxels per frame and class over LiDAR targets with voted semantics.

    For zero-label training, where there are no Occ3D labels to count.
    Occupied voxels count under their voted class (unconfident ones are
    skipped) and ray-cast free voxels under ``free``.
    """
    total = np.zeros(num_classes, dtype=np.float64)
    free = num_classes - 1  # the free class is always the last
    used = 0
    for path in target_paths:
        with np.load(path) as d:
            if "semantics" not in d:
                continue
            state, sem = d["state"], d["semantics"]
        occ = sem[(state == STATE_OCCUPIED) & (sem < free)]
        total[:free] += np.bincount(occ.reshape(-1), minlength=free)[:free]
        total[free] += float((state == STATE_FREE).sum())
        used += 1
    if used == 0:
        raise FileNotFoundError(
            "no LiDAR targets with voted semantics found; run "
            "scripts/build_lidar_targets.py --semantics (or set loss.class_weights.type=none)"
        )
    return {
        "counts": (total / used).tolist(),
        "num_frames": used,
        "unit": "mean voxels per frame in LiDAR targets with voted semantics",
    }


def class_counts_for_dataset(ds, num_classes: int, max_frames: int = 2000) -> dict:
    """Occ3D counts over the labelled split, or voted LiDAR-target counts
    when nothing is labelled (zero-label training)."""
    if len(ds.labelled_indices):
        paths = [ds.occ3d_path(ds.infos[i]) for i in ds.labelled_indices]
        return compute_class_counts(paths, num_classes)
    idx = np.arange(len(ds))[:: max(len(ds) // max_frames, 1)]
    paths = [ds.lidar_target_path(ds.infos[i]) for i in idx]
    return compute_lidar_class_counts([p for p in paths if os.path.exists(p)], num_classes)


def load_class_weights(cfg: Config) -> torch.Tensor | None:
    cw = cfg.loss.class_weights
    if cw.type == "none":
        return None
    if cw.type != "effective_number":
        raise ValueError(f"unknown class weight type {cw.type!r}")
    if not os.path.exists(cw.counts_file):
        raise FileNotFoundError(
            f"{cw.counts_file} not found; run scripts/compute_class_counts.py "
            "or set loss.class_weights.type=none"
        )
    with open(cw.counts_file) as f:
        counts = json.load(f)["counts"]
    weights = effective_number_weights(counts, cw.beta, cw.min_count)
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 3D losses
# ---------------------------------------------------------------------------


def occupancy_bce(out: OccOutput, state: torch.Tensor) -> torch.Tensor:
    """Mean over decoder levels of BCE on voxels with a known state.

    A coarse voxel is positive if any fine voxel inside it is occupied, and
    ignored if it is not positive but contains an unknown voxel.
    Coordinates outside the grid are always negatives.
    """
    occupied = state == STATE_OCCUPIED
    unknown = state == STATE_UNKNOWN
    losses = []
    for level in out.levels:
        pos, _ = lookup_grid(
            pool_grid(occupied, level.stride), level.coords, level.stride, fill=False
        )
        unk, _ = lookup_grid(
            pool_grid(unknown, level.stride), level.coords, level.stride, fill=False
        )
        valid = pos | ~unk
        if valid.any():
            losses.append(
                F.binary_cross_entropy_with_logits(level.logits[valid].float(), pos[valid].float())
            )
        else:
            losses.append(level.logits.sum() * 0.0)
    return torch.stack(losses).mean()


def semantic_ce(
    out: OccOutput,
    semantics: torch.Tensor,
    has_target: torch.Tensor,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """CE on predicted voxels that have a target, averaged over samples with targets."""
    labels, _ = lookup_grid(semantics, out.coords, 1, fill=IGNORE_LABEL)
    batch = out.coords[:, 0]
    per_sample = []
    for b in torch.nonzero(has_target).flatten().tolist():
        m = (batch == b) & (labels != IGNORE_LABEL)
        if not m.any():
            continue
        nll = F.cross_entropy(out.logits[m].float(), labels[m], reduction="none")
        if class_weight is None:
            per_sample.append(nll.mean())
            continue
        # Weighted mean as in F.cross_entropy, but a sample whose voxels all
        # have weight 0 (classes absent from the labelled split) is skipped
        # instead of producing 0/0.
        w = class_weight[labels[m]]
        if w.sum() > 0:
            per_sample.append((nll * w).sum() / w.sum())
    if not per_sample:
        return out.logits.sum() * 0.0
    return torch.stack(per_sample).mean()


def confidence_loss(
    out: OccOutput, semantics: torch.Tensor, has_target: torch.Tensor
) -> torch.Tensor:
    """BCE of the confidence head against "the predicted class is the target's".

    Only voxels with a class target count (free voxels included: a voxel
    predicted where the target is free is wrong). The class head gets no
    gradient from this loss.
    """
    labels, _ = lookup_grid(semantics, out.coords, 1, fill=IGNORE_LABEL)
    valid = (labels != IGNORE_LABEL) & has_target[out.coords[:, 0]]
    if out.conf_logits is None or not valid.any():
        return out.logits.sum() * 0.0
    right = out.logits.detach().argmax(dim=1)[valid] == labels[valid]
    return F.binary_cross_entropy_with_logits(out.conf_logits[valid].float(), right.float())


# ---------------------------------------------------------------------------
# 2D rendering loss
# ---------------------------------------------------------------------------


def voxel_render_inputs(out: OccOutput):
    """Opacity and class distribution (over the 17 occupied classes) per voxel.

    A voxel the head calls "free" is transparent, matching inference where
    such voxels are dropped.
    """
    free = out.logits.shape[1] - 1  # the free class is always the last
    probs = out.logits.float().softmax(dim=1)
    opacity = torch.sigmoid(out.occ_logits.float()) * (1.0 - probs[:, free])
    occupied_probs = out.logits[:, :free].float().softmax(dim=1)
    return opacity, occupied_probs


def render_loss(
    out: OccOutput,
    batch: dict,
    grid: GridSpec,
    cfg: Config,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    rcfg = cfg.render
    opacity, probs = voxel_render_inputs(out)
    labels_all, conf_all = batch["sup2d_label"], batch["sup2d_conf"]
    has = batch["has_sup2d"]
    ds = cfg.data.sup2d_downsample
    zero = opacity.sum() * 0.0 + probs.sum() * 0.0
    sem_num, sem_den, cov_num, cov_den = zero, zero.detach(), zero, zero.detach()
    rendered_any = False
    for b in range(out.batch_size):
        rows = out.coords[:, 0] == b
        if not rows.any() or not has[b].any():
            continue
        origins, dirs, labels, confs = [], [], [], []
        for v in torch.nonzero(has[b]).flatten().tolist():
            lab, conf = labels_all[b, v], conf_all[b, v]
            usable = (lab != IGNORE_LABEL) & (conf > rcfg.min_conf)
            if not rcfg.sky_as_free:
                usable &= lab != SKY_LABEL
            idx = torch.nonzero(usable.flatten()).flatten()
            if idx.numel() == 0:
                continue
            if idx.numel() > rcfg.rays_per_view:
                pick = torch.randperm(idx.numel(), device=idx.device, generator=generator)
                idx = idx[pick[: rcfg.rays_per_view]]
            w = lab.shape[1]
            uv = torch.stack([idx % w, idx // w], dim=1).float()
            k = scale_intrinsics(batch["intrinsics"][b, v].float(), ds)
            o, d = pixel_rays(batch["cam_from_grid"][b, v].float(), k, uv)
            origins.append(o)
            dirs.append(d)
            labels.append(lab.flatten()[idx].long())
            confs.append(conf.flatten()[idx].float())
        if not origins:
            continue
        res = render_rays(
            torch.cat(origins),
            torch.cat(dirs),
            out.coords[rows, 1:],
            opacity[rows],
            probs[rows],
            grid,
            step=rcfg.step,
        )
        lab, conf = torch.cat(labels), torch.cat(confs)
        solid = lab < cfg.classes.free_label
        sky = lab == SKY_LABEL
        cov = res.coverage.clamp(1e-6, 1 - 1e-6)
        # Semantic term on pixels whose ray hits something.
        sem_ok = solid & (res.coverage.detach() >= rcfg.min_coverage)
        if sem_ok.any():
            p = res.class_mass[sem_ok] / res.coverage[sem_ok, None].clamp(min=1e-6)
            nll = -torch.log(p.gather(1, lab[sem_ok, None]).squeeze(1).clamp(min=1e-6))
            sem_num = sem_num + (nll * conf[sem_ok]).sum()
            sem_den = sem_den + conf[sem_ok].sum()
        # Coverage term: labelled surfaces should be opaque, sky should be clear.
        cov_loss = torch.where(solid, -torch.log(cov), torch.zeros_like(cov))
        cov_loss = torch.where(sky, -torch.log1p(-cov), cov_loss)
        cmask = solid | sky
        cov_num = cov_num + (cov_loss * conf * cmask).sum()
        cov_den = cov_den + (conf * cmask).sum()
        rendered_any = True
    if not rendered_any:
        return {"render_sem": zero, "render_cov": zero}
    return {
        "render_sem": sem_num / sem_den.clamp(min=1e-6),
        "render_cov": cov_num / cov_den.clamp(min=1e-6),
    }


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def depth_loss(
    depth_logits: torch.Tensor, depth_target: torch.Tensor, bins: tuple[float, float, float]
) -> torch.Tensor:
    """Cross-entropy over depth bins against projected LiDAR (no labels needed).

    Args:
        depth_logits: (B * V, D, H, W) from the depth head.
        depth_target: (B, V, H, W) metres, 0 where no return landed.
        bins: (min, max, step) of the depth bins; returns outside are ignored.
    """
    target = depth_target.flatten(0, 1)
    if target.shape[-2:] != depth_logits.shape[-2:]:
        raise ValueError(
            f"depth target {tuple(target.shape[-2:])} does not match the depth head "
            f"{tuple(depth_logits.shape[-2:])}; check model.depth.level"
        )
    lo, _, step = bins
    idx = torch.floor((target - lo) / step).long()
    valid = (target > 0) & (idx >= 0) & (idx < depth_logits.shape[1])
    if not bool(valid.any()):
        return depth_logits.sum() * 0.0
    logits = depth_logits.permute(0, 2, 3, 1)[valid].float()
    return F.cross_entropy(logits, idx[valid])


def teacher_targets(pseudo_semantics: torch.Tensor, targets: Targets) -> torch.Tensor:
    """The teacher's labels that reach the loss: it only adds classes.

    Where a frame has a geometry target, only voxels that target calls occupied
    and that have no class yet (no confident vote) get the teacher's label.
    Space no sensor saw gets none: the teacher's guesses there are not checked
    by anything, and once they filled it with motorcycles. A frame without any
    geometry target keeps all of the teacher's confident occupied voxels.

    The loss on these labels is not class-weighted: a class weight multiplies
    the teacher's own mistakes on a rare class, which the student learns and
    the teacher then copies.
    """
    has_state = targets.has_state[:, None, None, None]
    voted_known = targets.voted[:, None, None, None] & (targets.semantics != IGNORE_LABEL)
    open_ = ~voted_known & (targets.occupied | ~has_state)
    return torch.where(open_, pseudo_semantics, torch.full_like(pseudo_semantics, IGNORE_LABEL))


class Objective:
    """Weighted sum of the losses that are active in a phase."""

    def __init__(self, cfg: Config, grid: GridSpec, class_weight: torch.Tensor | None):
        self.cfg = cfg
        self.grid = grid
        self.class_weight = class_weight

    def __call__(
        self,
        out: OccOutput,
        batch: dict,
        targets: Targets,
        phase: PhaseConfig,
        pseudo_semantics: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        lc = self.cfg.loss
        cw = self.class_weight.to(out.logits.device) if self.class_weight is not None else None
        losses: dict[str, torch.Tensor] = {}
        losses["bce"] = lc.bce_weight * occupancy_bce(out, targets.state)
        losses["ce3d"] = lc.ce_weight * semantic_ce(
            out, targets.semantics, targets.has_occ3d_semantics, cw
        )
        if phase.lidar_semantics:
            losses["ce3d_voted"] = lc.voted_ce_weight * semantic_ce(
                out, targets.semantics, targets.voted, cw
            )
        if pseudo_semantics is not None:
            losses["ce3d_teacher"] = lc.teacher_weight * semantic_ce(
                out, teacher_targets(pseudo_semantics, targets), ~targets.has_occ3d_semantics
            )
        if out.conf_logits is not None and lc.confidence_weight > 0:
            losses["confidence"] = lc.confidence_weight * confidence_loss(
                out, targets.semantics, targets.has_semantics
            )
        if out.depth_logits is not None and "depth_target" in batch and lc.depth_weight > 0:
            losses["depth"] = lc.depth_weight * depth_loss(
                out.depth_logits, batch["depth_target"], self.cfg.model.depth.bins
            )
        if phase.render:
            r = render_loss(out, batch, self.grid, self.cfg)
            losses["render_sem"] = lc.render_weight * r["render_sem"]
            losses["render_cov"] = (
                lc.render_weight * self.cfg.render.opacity_weight * r["render_cov"]
            )
        return losses
