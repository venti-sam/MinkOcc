"""Training loop: phases, semi-supervised sampling, EMA teacher, DDP, AMP, checkpoints."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ..config import Config, PhaseConfig, phase_for_epoch
from ..data import (
    NuScenesOccDataset,
    SemiSupervisedBatchSampler,
    collate,
    load_infos,
    move_to_device,
    occ3d_available,
)
from ..eval import build_val_loader, evaluate, format_metrics
from ..losses import Objective, class_counts_for_dataset, load_class_weights
from ..models import EMATeacher, MinkOcc
from ..targets import build_targets
from .distributed import (
    DistInfo,
    barrier,
    default_device,
    init_distributed,
    seed_everything,
    unwrap,
)

log = logging.getLogger("minkocc")


def setup_logging(work_dir: str | None, is_main: bool) -> None:
    root = logging.getLogger("minkocc")
    root.setLevel(logging.INFO if is_main else logging.WARNING)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    root.addHandler(h)
    if work_dir and is_main:
        fh = logging.FileHandler(os.path.join(work_dir, "train.log"))
        fh.setFormatter(fmt)
        root.addHandler(fh)
    root.propagate = False


def param_groups(
    model: torch.nn.Module,
    backbone_lr_mult: float,
    weight_decay: float = 0.0,
    layer_decay: float = 1.0,
) -> list[dict]:
    """The trainable parameters, grouped by learning rate and weight decay.

    A group's rate is ``lr_scale`` (default 1) times the schedule's. The
    pretrained image backbone trains at ``backbone_lr_mult``; with
    ``layer_decay`` < 1 each ViT block below the top gets that factor once
    more (BEiT, ViTDet), so the early, generic blocks barely move. With
    ``weight_decay`` > 0, biases, norms and a ViT's tokens get no decay
    (``"weight_decay": 0.0`` in their group).
    """
    net = getattr(model, "module", model)
    encoder = getattr(net, "image_encoder", None)
    modules = encoder.backbone.pretrained_modules() if encoder is not None else []
    in_backbone = {id(p) for m in modules for p in m.parameters()}
    rest = [
        (n, p) for n, p in net.named_parameters() if p.requires_grad and id(p) not in in_backbone
    ]
    groups = _decay_groups(rest, weight_decay, 1.0)
    timm_body = len(modules) == 1 and hasattr(modules[0], "group_matcher")
    if timm_body and (layer_decay != 1.0 or weight_decay > 0):
        from timm.optim import param_groups_layer_decay

        body = modules[0]
        skip = body.no_weight_decay() if hasattr(body, "no_weight_decay") else ()
        for g in param_groups_layer_decay(body, weight_decay, skip, layer_decay=layer_decay):
            wd = g["weight_decay"] if weight_decay > 0 else None
            groups.append(_group(g["params"], backbone_lr_mult * g["lr_scale"], wd))
    else:
        if layer_decay != 1.0:
            raise ValueError("train.layer_decay needs a timm backbone with blocks")
        named = [(n, p) for m in modules for n, p in m.named_parameters() if p.requires_grad]
        groups += _decay_groups(named, weight_decay, backbone_lr_mult)
    # One group per (rate, decay), in order of appearance.
    merged: dict[tuple, dict] = {}
    for g in groups:
        key = (g.get("lr_scale", 1.0), g.get("weight_decay"))
        if key in merged:
            merged[key]["params"] += g["params"]
        elif g["params"]:
            merged[key] = g
    return list(merged.values())


def _group(params: list, lr_scale: float, weight_decay: float | None = None) -> dict:
    group = {"params": list(params)}
    if lr_scale != 1.0:
        group["lr_scale"] = lr_scale
    if weight_decay is not None:
        group["weight_decay"] = weight_decay
    return group


def _decay_groups(named: list, weight_decay: float, lr_scale: float) -> list[dict]:
    """Biases and norms (1-D parameters) get no weight decay."""
    if weight_decay <= 0:
        return [_group([p for _, p in named], lr_scale)]
    flat = [p for n, p in named if p.ndim <= 1 or n.endswith(".bias")]
    flat_ids = {id(p) for p in flat}
    return [
        _group([p for _, p in named if id(p) not in flat_ids], lr_scale, weight_decay),
        _group(flat, lr_scale, 0.0),
    ]


class WarmupCosine:
    """Linear warm-up from ``warmup_ratio * lr``, then cosine decay to ``min_lr_ratio * lr``."""

    def __init__(
        self,
        base_lr: float,
        total_iters: int,
        warmup_iters: int,
        warmup_ratio: float,
        min_lr_ratio: float,
    ):
        self.base_lr = base_lr
        self.total = max(total_iters, 1)
        self.warmup = min(warmup_iters, self.total)
        self.warmup_ratio = warmup_ratio
        self.min_lr = base_lr * min_lr_ratio

    def __call__(self, it: int) -> float:
        if it < self.warmup:
            alpha = it / max(self.warmup, 1)
            return self.base_lr * (self.warmup_ratio + (1.0 - self.warmup_ratio) * alpha)
        progress = min((it - self.warmup) / max(self.total - self.warmup, 1), 1.0)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + math.cos(math.pi * progress)
        )


def _amp_dtype(cfg: Config, device: torch.device) -> torch.dtype | None:
    if not cfg.train.amp or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class Trainer:
    def __init__(self, cfg: Config, resume: str = "", device: torch.device | str | None = None):
        self.cfg = cfg
        self.dist: DistInfo = init_distributed()
        self.device = torch.device(device) if device is not None else default_device(self.dist)
        tcfg = cfg.train
        self.work_dir = tcfg.work_dir
        if self.dist.is_main:
            os.makedirs(self.work_dir, exist_ok=True)
            with open(os.path.join(self.work_dir, "config.yaml"), "w") as f:
                yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
        barrier(self.dist)
        setup_logging(self.work_dir, self.dist.is_main)
        seed_everything(tcfg.seed + self.dist.rank)

        phases = tcfg.phases
        self.train_set = NuScenesOccDataset(
            cfg,
            "train",
            load_sup2d=any(p.render for p in phases),
            load_lidar_targets=any(p.lidar for p in phases),
        )
        log.info(
            "train frames: %d labelled, %d unlabelled (split %s)",
            len(self.train_set.labelled_indices),
            len(self.train_set.unlabelled_indices),
            cfg.data.split_file if cfg.data.labelled_ratio < 1.0 else "all labelled",
        )
        self._check_weak_supervision()
        self.can_evaluate = self._check_occ3d()
        self.class_weight = self._class_weights()

        first = phase_for_epoch(cfg, 0)
        self.sampler = SemiSupervisedBatchSampler(
            self.train_set.labelled_indices,
            self.train_set.unlabelled_indices,
            cfg.data.batch_size,
            rank=self.dist.rank,
            world_size=self.dist.world_size,
            seed=tcfg.seed,
            mode=first.sampler,
            labelled_per_batch=first.labelled_per_batch,
            max_batches=tcfg.max_iters_per_epoch,
        )
        self.loader = DataLoader(
            self.train_set,
            batch_sampler=self.sampler,
            num_workers=cfg.data.num_workers,
            collate_fn=collate,
            pin_memory=self.device.type == "cuda",
        )
        self.iters_per_epoch = len(self.sampler)

        model = MinkOcc(cfg).to(self.device)
        if tcfg.load_from:
            state = torch.load(tcfg.load_from, map_location="cpu", weights_only=False)
            missing, unexpected = model.load_state_dict(state.get("model", state), strict=False)
            log.info(
                "loaded %s (missing %d, unexpected %d keys)",
                tcfg.load_from,
                len(missing),
                len(unexpected),
            )
        if self.dist.enabled:
            model = DistributedDataParallel(
                model,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=tcfg.find_unused_parameters,
            )
        self.model = model
        opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[tcfg.optimizer]
        groups = param_groups(model, tcfg.backbone_lr_mult, tcfg.weight_decay, tcfg.layer_decay)
        self.optimizer = opt_cls(groups, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
        # The schedule counts optimizer steps; with train.accumulate each takes several batches.
        self.accumulate = tcfg.accumulate
        self.micro = 0  # batches whose gradients wait for the next optimizer step
        self.schedule = WarmupCosine(
            tcfg.lr,
            tcfg.epochs * -(-self.iters_per_epoch // self.accumulate),
            tcfg.warmup_iters,
            tcfg.warmup_ratio,
            tcfg.min_lr_ratio,
        )
        self.amp_dtype = _amp_dtype(cfg, self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.objective = Objective(cfg, unwrap(model).grid, self.class_weight)
        self.teacher: EMATeacher | None = None
        self.epoch = 0
        self.step = 0
        self.wandb = None
        if resume:
            self._resume(resume)

    # ------------------------------------------------------------ setup
    def _check_occ3d(self) -> bool:
        """Occ3D is needed for labelled frames (fail now, not mid-epoch) and for
        evaluation (skipped with a warning if absent: zero-label training runs
        without it). Returns whether evaluation can run."""
        cfg, ds = self.cfg, self.train_set
        labelled = [ds.infos[i] for i in ds.labelled_indices]
        if labelled and occ3d_available(cfg.data, labelled) == 0.0:
            raise FileNotFoundError(
                f"no Occ3D ground truth under {cfg.data.occ3d_dir} for the labelled training frames "
                f"(data.labelled_ratio={cfg.data.labelled_ratio}). Download Occ3D-nuScenes (docs/data.md), "
                "or train without labels: configs/minkocc_zero.yaml"
            )
        if cfg.train.eval_interval <= 0:
            return False
        found = occ3d_available(cfg.data, load_infos(cfg.data.val_info))
        if found == 0.0:
            log.warning(
                "no Occ3D ground truth under %s for the val split: evaluation is skipped. "
                "Training does not need it with data.labelled_ratio=0; download Occ3D-nuScenes "
                "to evaluate (docs/data.md)",
                cfg.data.occ3d_dir,
            )
            return False
        if found < 1.0:
            log.warning(
                "Occ3D is missing for some val frames under %s: evaluation will fail",
                cfg.data.occ3d_dir,
            )
        return True

    def _check_weak_supervision(self) -> None:
        cfg, ds = self.cfg, self.train_set
        phases = cfg.train.phases
        if any(p.lidar for p in phases):
            sample = [ds.infos[i] for i in ds.unlabelled_indices[:200]]
            found = sum(os.path.exists(ds.lidar_target_path(i)) for i in sample)
            if sample and found == 0:
                log.warning(
                    "no LiDAR targets under %s: frames without Occ3D labels get no BCE. "
                    "Run scripts/build_lidar_targets.py",
                    cfg.data.lidar_target_dir,
                )
        if any(p.lidar_semantics for p in phases):
            sample = [ds.infos[i] for i in range(0, len(ds), max(len(ds) // 200, 1))]
            voted = 0
            for info in sample:
                path = ds.lidar_target_path(info)
                if os.path.exists(path):
                    with np.load(path) as d:
                        voted += "semantics" in d
            if voted == 0:
                log.warning(
                    "no voted classes in the LiDAR targets under %s: the voted 3D CE is zero. "
                    "Run scripts/build_lidar_targets.py --semantics",
                    cfg.data.lidar_target_dir,
                )
        if any(p.render for p in phases):
            sample = [ds.infos[i] for i in range(0, len(ds), max(len(ds) // 200, 1))]
            found = sum(
                os.path.exists(ds.sup2d_path(i, c)) for i in sample for c in cfg.data.cameras
            )
            if found == 0:
                log.warning(
                    "no 2D pseudo-labels found for template %s: the rendering loss is zero",
                    cfg.data.sup2d_template,
                )

    def _class_weights(self) -> torch.Tensor | None:
        cw = self.cfg.loss.class_weights
        if cw.type == "effective_number" and not os.path.exists(cw.counts_file):
            if self.dist.is_main:
                ds = self.train_set
                source = "labelled Occ3D" if len(ds.labelled_indices) else "voted LiDAR-target"
                log.info("computing class counts from %s frames -> %s", source, cw.counts_file)
                counts = class_counts_for_dataset(ds, self.cfg.classes.num_classes)
                counts["split_file"] = self.cfg.data.split_file
                os.makedirs(os.path.dirname(cw.counts_file) or ".", exist_ok=True)
                with open(cw.counts_file, "w") as f:
                    json.dump(counts, f, indent=2)
            barrier(self.dist)
        weights = load_class_weights(self.cfg)
        if weights is not None:
            log.info("class weights: %s", [round(float(w), 3) for w in weights])
        return weights

    # ------------------------------------------------------- checkpoints
    def save_checkpoint(self, name: str) -> str | None:
        if not self.dist.is_main:
            return None
        path = os.path.join(self.work_dir, name)
        state = {
            "model": unwrap(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "teacher": self.teacher.state_dict() if self.teacher is not None else None,
            "epoch": self.epoch,
            "step": self.step,
            "config": self.cfg.to_dict(),
        }
        tmp = path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, path)
        return path

    def _resume(self, resume: str) -> None:
        path = os.path.join(self.work_dir, "latest.pth") if resume == "auto" else resume
        if not os.path.exists(path):
            if resume == "auto":
                log.info("no checkpoint to resume from in %s; starting fresh", self.work_dir)
                return
            raise FileNotFoundError(path)
        state = torch.load(path, map_location="cpu", weights_only=False)
        unwrap(self.model).load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch, self.step = state["epoch"], state["step"]
        if state.get("teacher") is not None:
            self.teacher = EMATeacher(unwrap(self.model))
            self.teacher.load_state_dict(state["teacher"])
        log.info("resumed from %s at epoch %d", path, self.epoch)

    # ---------------------------------------------------------- logging
    def _log(self, record: dict) -> None:
        if not self.dist.is_main:
            return
        with open(os.path.join(self.work_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
        if self.wandb is not None:
            self.wandb.log(
                {k: v for k, v in record.items() if isinstance(v, int | float)}, step=self.step
            )

    def _init_wandb(self) -> None:
        if self.dist.is_main and self.cfg.train.wandb_project:
            import wandb

            wandb.init(
                project=self.cfg.train.wandb_project,
                name=os.path.basename(os.path.normpath(self.work_dir)),
                dir=self.work_dir,
                config=self.cfg.to_dict(),
                resume="allow",
            )
            self.wandb = wandb

    # ------------------------------------------------------------- train
    def train_step(self, batch: dict, phase: PhaseConfig) -> dict[str, float]:
        cfg = self.cfg
        batch = move_to_device(batch, self.device)
        lr = self.schedule(self.step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        targets = build_targets(
            batch, phase, cfg.data.ignore_unobserved, free_label=cfg.classes.free_label
        )
        pseudo = None
        if phase.teacher and self.teacher is not None and (~targets.has_occ3d_semantics).any():
            with torch.autocast(
                self.device.type,
                dtype=self.amp_dtype or torch.float32,
                enabled=self.amp_dtype is not None,
            ):
                pseudo = self.teacher.pseudo_labels(
                    batch, cfg.train.teacher.threshold, unwrap(self.model).grid.shape
                )
        with torch.autocast(
            self.device.type,
            dtype=self.amp_dtype or torch.float32,
            enabled=self.amp_dtype is not None,
        ):
            out = self.model(batch, occupied_target=targets.occupied)
            losses = self.objective(out, batch, targets, phase, pseudo)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            detail = {k: float(v.detach()) for k, v in losses.items()}
            raise FloatingPointError(f"non-finite loss at step {self.step}: {detail}")
        self.micro += 1
        last = self.micro == self.accumulate
        # With several processes, only the last batch of a step averages the gradients.
        sync = self.model.no_sync() if self.dist.enabled and not last else nullcontext()
        with sync:
            self.scaler.scale(loss / self.accumulate).backward()
        stats = {k: float(v.detach()) for k, v in losses.items()}
        stats["loss"] = float(loss.detach())
        if last:
            stats.update(self._optimizer_step(phase))
        stats["num_voxels"] = float(len(out.coords)) / out.batch_size
        decoder = unwrap(self.model).decoder
        if decoder.keep_recall:
            thresholds = decoder.keep_threshold.tolist()
            for i, thr in enumerate(thresholds):  # deepest level first
                stats[f"keep_threshold/s{2 ** (len(thresholds) - i)}"] = thr
        return stats

    def _optimizer_step(self, phase: PhaseConfig) -> dict[str, float]:
        """Apply the gradients summed since the last step."""
        stats = {}
        if phase.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                unwrap(self.model).parameters(), phase.grad_clip
            )
            stats["grad_norm"] = float(grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if phase.teacher and self.teacher is not None:
            self.teacher.update(unwrap(self.model), self.cfg.train.teacher.momentum)
        self.step += 1
        self.micro = 0
        return stats

    def train_epoch(self) -> None:
        cfg = self.cfg
        phase = phase_for_epoch(cfg, self.epoch)
        self.sampler.configure(phase.sampler, phase.labelled_per_batch)
        self.sampler.set_epoch(self.epoch)
        if phase.teacher and self.teacher is None:
            log.info("creating the EMA teacher from the current student")
            self.teacher = EMATeacher(unwrap(self.model))
        log.info(
            "epoch %d/%d phase=%s sampler=%s occ3d=%s lidar=%s render=%s teacher=%s",
            self.epoch + 1,
            cfg.train.epochs,
            phase.name,
            phase.sampler,
            phase.occ3d,
            phase.lidar,
            phase.render,
            phase.teacher,
        )
        self.model.train()
        running: dict[str, list[float]] = defaultdict(list)
        t0 = time.time()
        for i, batch in enumerate(self.loader):
            stats = self.train_step(batch, phase)
            for k, v in stats.items():
                running[k].append(v)
            if (i + 1) % cfg.train.log_interval == 0 or i + 1 == self.iters_per_epoch:
                avg = {k: sum(v) / len(v) for k, v in running.items()}
                dt = (time.time() - t0) / len(running["loss"])
                log.info(
                    "[%d][%d/%d] lr %.2e %s (%.2fs/it)",
                    self.epoch + 1,
                    i + 1,
                    self.iters_per_epoch,
                    self.optimizer.param_groups[0]["lr"],
                    " ".join(f"{k} {v:.4f}" for k, v in avg.items()),
                    dt,
                )
                self._log(
                    {
                        "epoch": self.epoch + 1,
                        "step": self.step,
                        "lr": self.optimizer.param_groups[0]["lr"],
                        **avg,
                    }
                )
                running.clear()
                t0 = time.time()
        if self.micro:  # the epoch ended part-way through an accumulation
            self._optimizer_step(phase)

    def run_eval(self) -> dict:
        loader = build_val_loader(self.cfg, self.dist)
        result = evaluate(
            self.model, loader, self.cfg, self.device, self.dist, amp_dtype=self.amp_dtype
        )
        log.info("evaluation after epoch %d:\n%s", self.epoch, format_metrics(result))
        flat = {"epoch": self.epoch, "step": self.step}
        flat.update({f"val/{k}": v for k, v in result.items() if isinstance(v, float)})
        flat.update({f"val/IoU/{k}": v for k, v in result["per_class_IoU"].items()})
        for key, fused in result.items():  # neural_map -> val/map, neural_map_x -> val/map_x
            if key.startswith("neural_map"):
                prefix = "val/map" + key[len("neural_map") :]
                flat.update({f"{prefix}/{k}": v for k, v in fused.items() if isinstance(v, float)})
        self._log(flat)
        return result

    def fit(self) -> None:
        self._init_wandb()
        tcfg = self.cfg.train
        log.info("%d iterations per epoch, %d epochs", self.iters_per_epoch, tcfg.epochs)
        while self.epoch < tcfg.epochs:
            self.train_epoch()
            self.epoch += 1
            self.save_checkpoint("latest.pth")
            last = self.epoch == tcfg.epochs
            if tcfg.eval_interval > 0 and (self.epoch % tcfg.eval_interval == 0 or last):
                self.save_checkpoint(f"epoch_{self.epoch}.pth")
                if self.can_evaluate:
                    self.run_eval()
            barrier(self.dist)
        if self.wandb is not None:
            self.wandb.finish()
