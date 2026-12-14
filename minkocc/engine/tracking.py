"""Experiment tracking: where a run's numbers and pictures go.

Every run writes ``<work_dir>/log.jsonl`` (one JSON record per log line).
With ``train.tracking.tensorboard`` the same numbers, the preview pictures and
the configuration also go to ``<work_dir>/tensorboard`` (``tensorboard --logdir
work_dirs``), and with ``train.tracking.wandb_project`` to Weights & Biases.
Without a W&B login (``wandb login``) the run is kept offline in
``<work_dir>/wandb`` and can be uploaded later with ``wandb sync``. A resumed
run continues the same W&B run. Only the main process logs.

Pictures are bird's-eye views of the occupancy grid (:func:`bev_image`): the
class of the highest occupied voxel of each column, darker when lower, with
the ego vehicle in the middle and its front up.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import netrc
import os
import subprocess
from collections.abc import Sequence
from urllib.parse import urlparse

import numpy as np
import torch
import yaml

from ..config import Config

log = logging.getLogger("minkocc")

NO_CLASS = 254  # an occupied voxel without a class (drawn grey)
NO_CLASS_RGB = (150, 150, 150)
IGNORE = 255  # not drawn
FADE = 0.35  # how strongly an occupied voxel outside ``scored`` is drawn


def bev_image(
    semantics: np.ndarray,
    palette: np.ndarray,
    free_label: int,
    scale: int = 2,
    known: np.ndarray | None = None,
    scored: np.ndarray | None = None,
) -> np.ndarray:
    """(X * scale, Y * scale, 3) uint8 RGB top view of an (X, Y, Z) grid of class ids.

    ``free_label`` and 255 are empty (dark grey), :data:`NO_CLASS` is an
    occupied voxel without a class (mid grey). Columns where ``known`` (X, Y)
    is False are darker. With ``scored`` (X, Y, Z bool, e.g. Occ3D's camera
    mask), occupied voxels outside it are drawn faded, and only in columns
    without an occupied voxel inside it. Rows run from the front (top) to the
    back, columns from left to right. The background is dark because Occ3D's
    colour for manmade is nearly white.
    """
    sem = np.asarray(semantics)
    occupied = (sem != free_label) & (sem != IGNORE)
    nz = sem.shape[2]
    lut = np.zeros((256, 3), np.float32)
    lut[: len(palette)] = palette
    lut[NO_CLASS] = NO_CLASS_RGB
    img = np.full((*occupied.shape[:2], 3), 48.0, np.float32)
    if known is not None:
        img[~np.asarray(known, bool)] = 24.0
    if scored is None:
        layers = [(occupied, 1.0)]
    else:
        scored = np.asarray(scored, bool)
        layers = [(occupied & ~scored, FADE), (occupied & scored, 1.0)]  # the second on top
    for occ, strength in layers:
        top = nz - 1 - np.argmax(occ[:, :, ::-1], axis=2)
        has = occ.any(axis=2)
        cls = np.take_along_axis(sem, top[..., None], axis=2)[..., 0]
        shade = 0.55 + 0.45 * top / max(nz - 1, 1)  # lower voxels darker
        img[has] = strength * lut[cls[has]] * shade[has, None] + (1 - strength) * img[has]
    img = img[::-1, ::-1]  # ego x (forward) up, y (left) to the left
    img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    cx, cy = img.shape[0] // 2, img.shape[1] // 2  # the ego vehicle
    img[cx - 2 * scale : cx + 2 * scale, cy - scale : cy + scale] = 255.0
    return img.astype(np.uint8)


def camera_image(images: torch.Tensor | np.ndarray, height: int) -> np.ndarray:
    """(H', W', 3) uint8 RGB from one ImageNet-normalised (3, H, W) camera image."""
    import cv2

    from ..data.augment import IMAGENET_MEAN, IMAGENET_STD

    img = np.asarray(images.detach().float().cpu() if torch.is_tensor(images) else images)
    rgb = np.clip(img.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN, 0, 255).astype(np.uint8)
    width = round(rgb.shape[1] * height / rgb.shape[0])
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def panel(parts: Sequence[tuple[str, np.ndarray]], gap: int = 6) -> np.ndarray:
    """Pictures side by side (same height), each with its title above."""
    import cv2

    height = max(p.shape[0] for _, p in parts)
    out = []
    for title, p in parts:
        tile = np.full((height + 26, p.shape[1], 3), 255, np.uint8)
        tile[26 : 26 + p.shape[0]] = p
        cv2.putText(tile, title, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        out += [tile, np.full((height + 26, gap, 3), 255, np.uint8)]
    return np.concatenate(out[:-1], axis=1)


def legend_image(names: Sequence[str], palette: np.ndarray, columns: int = 3) -> np.ndarray:
    """Colour swatches with class names, plus grey for occupied without a class."""
    import cv2

    entries = list(zip(names, palette)) + [("occupied, no class", np.array(NO_CLASS_RGB))]
    rows = math.ceil(len(entries) / columns)
    cell_w, cell_h = 230, 26
    img = np.full((rows * cell_h + 8, columns * cell_w, 3), 48, np.uint8)  # as the views
    for k, (name, colour) in enumerate(entries):
        r, c = divmod(k, columns)
        x, y = c * cell_w + 6, r * cell_h + 6
        img[y : y + 18, x : x + 18] = colour
        cv2.putText(
            img, name, (x + 26, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,) * 3, 1, cv2.LINE_AA
        )
    return img


def _git(*args: str) -> str:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _file_hash(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def run_metadata(cfg: Config, config_path: str = "") -> dict:
    """What a run needs to be reproduced and compared: code version, data, hardware."""
    meta = {
        "config": config_path,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "lidar_target_dir": cfg.data.lidar_target_dir,
        "class_counts": cfg.loss.class_weights.counts_file,
        "class_counts_sha": _file_hash(cfg.loss.class_weights.counts_file),
        "torch": torch.__version__,
    }
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
    return meta


def _wandb_base_url() -> str:
    """The W&B server: $WANDB_BASE_URL, else wandb's own default (api.wandb.ai
    before 2026, api.forge.coreweave.com since)."""
    if os.environ.get("WANDB_BASE_URL"):
        return os.environ["WANDB_BASE_URL"]
    try:
        from wandb.sdk.wandb_settings import Settings

        return Settings().base_url
    except Exception:  # an older or newer wandb without this
        return "https://api.wandb.ai"


def wandb_logged_in() -> bool:
    """A W&B API key is set or stored (``WANDB_API_KEY``, or ``wandb login`` in $NETRC / ~/.netrc)."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    host = urlparse(_wandb_base_url()).hostname
    path = os.environ.get("NETRC") or os.path.expanduser("~/.netrc")
    try:
        return os.path.isfile(path) and netrc.netrc(path).authenticators(host) is not None
    except (OSError, netrc.NetrcParseError):
        return False


def _number(v) -> bool:
    return isinstance(v, int | float | np.floating | np.integer) and not isinstance(v, bool)


class Tracker:
    """Fans a run's records out to log.jsonl, TensorBoard and W&B (see the module docstring).

    ``enabled=False`` (processes other than the main one) makes every call a no-op.
    """

    def __init__(
        self,
        cfg: Config,
        work_dir: str,
        *,
        enabled: bool = True,
        resumed: bool = False,
        meta: dict | None = None,
    ):
        self.enabled = enabled
        self.work_dir = work_dir
        self.tb = None
        self.wandb = None
        if not enabled:
            return
        tc = cfg.train.tracking
        meta = meta or {}
        if tc.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                log.warning(
                    "tensorboard is not installed: no TensorBoard logs (pip install tensorboard)"
                )
            else:
                self.tb = SummaryWriter(os.path.join(work_dir, "tensorboard"))
                text = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
                self.tb.add_text("config", "```\n" + text + "\n```", 0)
                rows = "\n".join(f"| {k} | {v} |" for k, v in meta.items())
                self.tb.add_text("run", "| | |\n|:--|:--|\n" + rows, 0)
        if tc.wandb_project:
            self.wandb = self._init_wandb(cfg, resumed, meta)

    def _init_wandb(self, cfg: Config, resumed: bool, meta: dict):
        import wandb

        tc = cfg.train.tracking
        mode = tc.wandb_mode
        if mode == "auto":
            mode = "online" if wandb_logged_in() else "offline"
            if mode == "offline":
                log.warning(
                    "no W&B login found: logging offline to %s. Run `wandb login`, then "
                    "`wandb sync %s` to upload",
                    os.path.join(self.work_dir, "wandb"),
                    os.path.join(self.work_dir, "wandb", "offline-run-*"),
                )
        id_file = os.path.join(self.work_dir, "wandb_run_id")
        run_id = None  # a new run: W&B picks the id
        if resumed and os.path.exists(id_file):
            with open(id_file) as f:
                run_id = f.read().strip() or None
        run = wandb.init(
            project=tc.wandb_project,
            entity=tc.wandb_entity or None,
            name=tc.run_name or os.path.basename(os.path.normpath(self.work_dir)),
            id=run_id,
            resume="allow" if run_id else None,
            dir=self.work_dir,
            mode=mode,
            config={**cfg.to_dict(), "run": meta},
            tags=list(tc.tags),
            group=os.path.splitext(meta.get("config", ""))[0] or None,
            job_type="train",
        )
        with open(id_file, "w") as f:
            f.write(run.id)
        for key in ("val/mIoU", "val/RayIoU", "val/geometry_IoU", "val/map/mIoU"):
            run.define_metric(key, summary="max")
        return run

    def log(self, record: dict, step: int, section: str = "") -> None:
        """Write ``record`` to log.jsonl as it is; numbers also go to TensorBoard
        and W&B, as ``<section>/<key>`` unless the key has a section already."""
        if not self.enabled:
            return
        with open(os.path.join(self.work_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps(record, default=float) + "\n")
        named = {}
        for k, v in record.items():
            if k == "step" or not _number(v):
                continue
            name = f"{section}/{k}" if section and "/" not in k and k != "epoch" else k
            named[name] = float(v)
        if self.tb is not None:
            for k, v in named.items():
                self.tb.add_scalar(k, v, step)
        if self.wandb is not None:
            self.wandb.log(named, step=step)

    def images(self, images: dict[str, np.ndarray], step: int, captions: dict | None = None):
        """(H, W, 3) uint8 RGB pictures."""
        if not self.enabled:
            return
        captions = captions or {}
        if self.tb is not None:
            for k, img in images.items():
                self.tb.add_image(k, img, step, dataformats="HWC")
        if self.wandb is not None:
            import wandb

            self.wandb.log(
                {k: wandb.Image(img, caption=captions.get(k)) for k, img in images.items()},
                step=step,
            )

    def table(self, name: str, columns: list[str], rows: list[list], step: int) -> None:
        if not self.enabled:
            return
        if self.tb is not None:

            def cell(v):
                return f"{v:.2f}" if _number(v) else str(v)

            lines = ["| " + " | ".join(columns) + " |", "|" + ":--|" * len(columns)]
            lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
            self.tb.add_text(name, "\n".join(lines), step)
        if self.wandb is not None:
            import wandb

            self.wandb.log({name: wandb.Table(columns=columns, data=rows)}, step=step)

    def summary(self, values: dict) -> None:
        if self.enabled and self.wandb is not None:
            self.wandb.summary.update(values)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()
            self.tb = None
        if self.wandb is not None:
            self.wandb.finish()
            self.wandb = None
