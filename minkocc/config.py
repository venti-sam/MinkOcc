"""Typed configuration loaded from YAML.

A YAML file may name a ``_base_`` file (relative path) whose values it
overrides. Command-line overrides use dotted keys, e.g.
``train.lr=2e-4 data.batch_size=4``. Unknown keys are errors, so typos fail
loudly instead of silently falling back to defaults.
"""

from __future__ import annotations

import dataclasses
import os
import typing
from dataclasses import dataclass, field
from typing import Any

import yaml

from .constants import CAMERA_NAMES
from .taxonomy import Taxonomy

VARIANCE_SOURCES = ("confidence", "class_prob")  # eval.neural_map.variance_from

# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


@dataclass
class GridConfig:
    range_min: tuple[float, float, float] = (-40.0, -40.0, -1.0)
    voxel_size: float = 0.4
    shape: tuple[int, int, int] = (200, 200, 16)


@dataclass
class PhotometricConfig:
    prob: float = 0.5
    brightness_delta: float = 16.0
    contrast_range: tuple[float, float] = (0.8, 1.2)
    saturation_range: tuple[float, float] = (0.8, 1.2)
    hue_delta: float = 9.0


@dataclass
class AugmentConfig:
    resize_range: tuple[float, float] = (-0.03, 0.03)  # added to the base scale
    rotate_range: tuple[float, float] = (0.0, 0.0)  # degrees
    crop_h_range: tuple[float, float] = (0.0, 0.0)  # fraction cut from the bottom
    image_flip: bool = True
    photometric: PhotometricConfig = field(default_factory=PhotometricConfig)
    bev_flip_x_prob: float = 0.0
    bev_flip_y_prob: float = 0.5
    point_jitter_std: float = 0.01
    point_jitter_clip: float = 0.05


@dataclass
class DataConfig:
    root: str = "data/nuscenes"
    train_info: str = "data/nuscenes/minkocc_infos_train.pkl"
    val_info: str = "data/nuscenes/minkocc_infos_val.pkl"
    cameras: tuple[str, ...] = CAMERA_NAMES
    image_size: tuple[int, int] = (384, 704)  # network input (H, W)
    original_image_size: tuple[int, int] = (900, 1600)
    num_sweeps: int = 1  # LiDAR sweeps including the keyframe
    intensity_scale: float = 1.0 / 255.0
    # Dense Occ3D labels: {occ3d_dir}/{scene_name}/{token}/labels.npz
    occ3d_dir: str = "data/nuscenes/gts"
    # LiDAR-accumulation targets from scripts/build_lidar_targets.py
    lidar_target_dir: str = "data/nuscenes/minkocc/lidar_targets"
    # 2D pseudo-labels; fields: root, cam, stem (image file name without extension)
    sup2d_template: str = "{root}/minkocc/pseudo2d_ds4/{cam}/{stem}.npz"
    sup2d_label_space: str = "occ3d"  # "occ3d" or "legacy_gsam18"
    sup2d_downsample: int = 4  # resolution of the label maps fed to the renderer
    # Labelled / unlabelled split (scene level, saved to disk).
    split_file: str = "data/nuscenes/minkocc/splits/semi_0.10_seed0.json"
    labelled_ratio: float = 0.1
    split_seed: int = 0
    # Treat voxels outside Occ3D's camera mask as unknown (not free).
    ignore_unobserved: bool = True
    batch_size: int = 2  # per GPU
    num_workers: int = 4
    augment: AugmentConfig = field(default_factory=AugmentConfig)


@dataclass
class ImageEncoderConfig:
    backbone: str = "timm"  # "timm" (any timm model: name) or "resnet" (torchvision: depth)
    name: str = "vit_base_patch16_dinov3.lvd1689m"  # timm model; a ViT must have patch size 16
    depth: int = 50  # ResNet depth
    # "default": the published weights (timm / torchvision); a checkpoint path; "" for random init
    pretrained: str = "default"
    frozen: bool = False  # keep the pretrained weights fixed; the pyramid and FPN still train
    fpn_channels: int = 128
    frozen_bn: bool = True
    checkpointing: bool = True
    drop_path: float = 0.0  # stochastic depth of a timm ViT's blocks (ViTDet: 0.1 for ViT-B)


@dataclass
class VoxelEncoderConfig:
    feat_channels: tuple[int, ...] = (32, 32)
    # Point sampling fusion (model.fusion.type = "point", the paper's MVX-Net style).
    fusion_mid_channels: int = 64
    fusion_out_channels: int = 32
    fusion_levels: tuple[int, ...] = (0, 1, 2, 3, 4)
    use_image: bool = True  # false: LiDAR only (no image encoder, fusion or depth head)


@dataclass
class FusionConfig:
    """Camera-LiDAR fusion (see minkocc/models/fusion.py)."""

    # "deformable": voxels attend to the cameras with deformable cross-attention,
    # at the input voxels, chosen decoder levels and the final voxels.
    # "point": the paper's fusion, image features sampled at each LiDAR point.
    type: str = "deformable"
    embed_dim: int = 128
    heads: int = 4
    points: int = 4  # sampling points per head and FPN level
    levels: tuple[int, ...] = (0, 1, 2, 3)  # FPN levels (strides 4, 8, 16, 32)
    ffn_ratio: int = 2
    decoder_strides: tuple[int, ...] = (
        8,
    )  # decoder levels fused before their occupancy classifier
    final: bool = True  # image context for the final voxels, fed to the semantic head
    final_channels: int = 32
    # Weigh each camera's features by the depth head's probability that the
    # voxel is the surface seen at that pixel (needs model.depth.enabled).
    depth_aware: bool = True


@dataclass
class DepthConfig:
    """Per-pixel depth distribution supervised by projected LiDAR (no labels needed)."""

    enabled: bool = True
    level: int = 1  # FPN level of the depth head (stride 8)
    bins: tuple[float, float, float] = (1.0, 61.0, 0.5)  # min, max, step (metres)
    mid_channels: int = 128
    # Also supervise the depth head with the nearest occupied voxel of the
    # accumulated LiDAR target along each pixel, where the keyframe's own
    # returns leave the cell empty (they thin out beyond 20 m). Training
    # frames with a LiDAR target only; the keyframe's returns win.
    from_targets: bool = False


@dataclass
class DepthCueConfig:
    """What the depth head says about each voxel, before the keep-or-drop decision
    (minkocc/models/fusion.py, DepthCue)."""

    strides: tuple[int, ...] = ()  # decoder levels (1 = the final one); () = none
    hidden: int = 32


@dataclass
class SparseBackboneConfig:
    in_planes: int = 32
    planes: tuple[int, ...] = (64, 128, 256, 512)
    blocks: tuple[int, ...] = (2, 2, 2, 2)
    se_reduction: int = 0  # 0 disables Squeeze-and-Excite


@dataclass
class DecoderConfig:
    out_channels: int = 18
    upsample_kernels: tuple[int, ...] = (4, 4, 2)  # deepest first
    head_hidden: int = 36
    # Training keeps at most this many voxels per frame at full resolution, and
    # 1/stride^2 of it at a coarser level: the highest occupancy logits, target
    # voxels first. It bounds memory when an untrained decoder keeps nearly
    # everything; a trained one keeps about half as many. 0: no limit.
    max_train_voxels: int = 120000
    # Per intermediate level (deepest first, strides 8, 4, 2): the share of the
    # target-occupied voxels the level must keep. Training tracks the logit
    # below which only 1 - recall of them fall, and a level keeps the voxels
    # above it (never above logit 0) in training and at inference. A cell
    # dropped at a coarse level is lost for good, so those levels trade a few
    # extra candidates for recall. 0: that level keeps logits above 0; (): all.
    keep_recall: tuple[float, ...] = ()
    keep_momentum: float = 0.98  # running average of the tracked logit, per step


@dataclass
class BottleneckConfig:
    """Dense transformer bottleneck on one coarse decoder level
    (minkocc/models/voxel_transformer.py)."""

    # "transformer": every cell of the level at ``stride`` becomes a token
    # (global self-attention + camera cross-attention), so occupancy is
    # proposed for the whole scene. "none": the sparse-conv decoder alone.
    type: str = "transformer"
    stride: int = 8
    layers: int = 2
    heads: int = 4
    ffn_ratio: int = 2
    # Initial occupancy logit offset of the cells no voxel had reached.
    empty_logit: float = -2.0


@dataclass
class WindowAttentionConfig:
    """Self-attention among the voxels of each window of a decoder level."""

    strides: tuple[int, ...] = (4,)  # decoder levels; () disables
    window: tuple[int, int, int] = (8, 8, 4)  # cells of that level
    heads: int = 4
    blocks: int = 2  # every second block is shifted by half a window
    ffn_ratio: int = 2


@dataclass
class ModelConfig:
    image: ImageEncoderConfig = field(default_factory=ImageEncoderConfig)
    voxel: VoxelEncoderConfig = field(default_factory=VoxelEncoderConfig)
    backbone: SparseBackboneConfig = field(default_factory=SparseBackboneConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    depth_cue: DepthCueConfig = field(default_factory=DepthCueConfig)
    bottleneck: BottleneckConfig = field(default_factory=BottleneckConfig)
    window_attention: WindowAttentionConfig = field(default_factory=WindowAttentionConfig)
    # Per-voxel confidence head: the probability that the voxel's class is
    # right. It is the precision the neural map fuses frames with.
    confidence: bool = True
    sparse_backend: str = "torch"


@dataclass
class RenderConfig:
    rays_per_view: int = 4096  # pixels sampled per camera and step
    step: float = 0.2  # ray-marching step in metres
    min_conf: float = 0.0  # ignore pixels below this confidence
    # Pixels whose rendered coverage is below this give no semantic loss
    # (there is nothing on the ray to label).
    min_coverage: float = 0.05
    opacity_weight: float = 0.1  # coverage term: labelled pixel -> opaque, sky -> clear
    sky_as_free: bool = True


@dataclass
class ClassWeightConfig:
    type: str = "effective_number"  # "none" or "effective_number"
    beta: float = 0.999
    # Classes with fewer voxels per frame than this get weight 0. The formula
    # grows without bound as a count goes to 0, so a class the labels almost
    # never contain (zero-label: trailer, others) would take nearly all the
    # weight, and its few voxels are noise.
    min_count: float = 1.0
    counts_file: str = "data/nuscenes/minkocc/class_counts.json"


@dataclass
class LossConfig:
    bce_weight: float = 1.0  # lambda_2 in the paper
    ce_weight: float = 0.5  # lambda_1, 3D semantic CE
    render_weight: float = 0.5  # lambda_1, 2D rendered CE
    teacher_weight: float = 0.5  # CE on teacher pseudo-labels
    voted_ce_weight: float = 0.5  # 3D CE on classes voted into the LiDAR targets
    depth_weight: float = 1.0  # depth-bin CE of the depth head against projected LiDAR
    confidence_weight: float = 0.2  # BCE of the confidence head against "class is right"
    class_weights: ClassWeightConfig = field(default_factory=ClassWeightConfig)


@dataclass
class PhaseConfig:
    """One stage of the training schedule, active until ``until_epoch`` (exclusive)."""

    name: str = "main"
    until_epoch: int = 30
    sampler: str = "all"  # "labelled", "all" or "mixed"
    labelled_per_batch: int = 1  # for "mixed"
    occ3d: bool = True  # labelled frames use Occ3D labels (BCE + 3D CE)
    lidar: bool = False  # frames without Occ3D supervision use LiDAR targets for BCE
    # ... and the classes voted from 2D pseudo-labels into those targets (3D CE);
    # needs targets built with scripts/build_lidar_targets.py --semantics.
    lidar_semantics: bool = False
    render: bool = False  # 2D rendering loss against pseudo-labels
    teacher: bool = False  # 3D pseudo-labels from the EMA teacher on unlabelled frames
    grad_clip: float = 5.0


@dataclass
class TeacherConfig:
    momentum: float = 0.999
    threshold: float = 0.7


@dataclass
class TrackingConfig:
    """Where a run's numbers and pictures go (:mod:`minkocc.engine.tracking`).
    ``<work_dir>/log.jsonl`` is always written."""

    tensorboard: bool = True  # <work_dir>/tensorboard
    wandb_project: str = ""  # Weights & Biases project; "" = no W&B
    wandb_entity: str = ""  # W&B user or team; "" = the login's default
    # "auto": online if a W&B login is found, else offline (``wandb sync`` later);
    # or "online" / "offline".
    wandb_mode: str = "auto"
    run_name: str = ""  # default: the work_dir's folder name
    tags: list[str] = field(default_factory=list)
    preview_frames: int = 4  # val frames drawn at each evaluation (Occ3D | prediction)
    # training frames drawn at each evaluation (Occ3D | pseudo-label target | prediction)
    preview_train_frames: int = 4
    preview_interval: int = 2000  # optimizer steps between drawings of a training frame; 0 = never


@dataclass
class TrainConfig:
    work_dir: str = "work_dirs/minkocc"
    load_from: str = ""  # initial model weights (a checkpoint from this codebase)
    epochs: int = 30
    optimizer: str = "adam"  # "adam" or "adamw"
    lr: float = 1e-4
    backbone_lr_mult: float = 1.0  # learning rate of the pretrained image backbone, relative to lr
    # Each ViT block below the top trains at layer_decay x the rate of the one
    # above it (BEiT, ViTDet); 1.0: one rate for the whole backbone.
    layer_decay: float = 1.0
    weight_decay: float = 0.0  # biases, norms and a ViT's tokens get none
    accumulate: int = 1  # batches whose gradients are summed per optimizer step
    warmup_iters: int = 200
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 1e-3
    amp: bool = False
    seed: int = 0
    log_interval: int = 50
    eval_interval: int = 5  # epochs; 0 disables periodic evaluation
    # Evaluations before the last score every n-th val scene only (faster); the
    # last one scores the whole split.
    eval_scene_stride: int = 1
    max_iters_per_epoch: int = 0  # 0 = full epoch (for smoke tests)
    # Keep <work_dir>/best.pth for the best value of this evaluation result
    # (higher is better); "" = no best checkpoint.
    best_metric: str = "mIoU"
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    find_unused_parameters: bool = True
    phases: list[PhaseConfig] = field(default_factory=lambda: [PhaseConfig()])
    teacher: TeacherConfig = field(default_factory=TeacherConfig)


@dataclass
class NeuralMapConfig:
    """Fusing the predictions of a scene over time (:mod:`minkocc.neural_map`)."""

    enabled: bool = False  # evaluation also reports the fused predictions
    # Probabilistic winner-take-all fusion (AME-2, arXiv 2601.08485, eqs. 6-8).
    init_var: float = 1.0  # variance of a voxel nothing is known about
    tau_min: float = 0.5  # an observation counts as no surer than tau_min x the stored variance
    valid_ratio: float = 1.5  # observations less sure than valid_ratio x the stored one are ignored
    valid_abs_var: float = 0.04  # ... unless their variance is below this
    stochastic: bool = True  # false: the lower variance always wins
    seed: int = 0
    # Observations of one frame.
    # Where a kept voxel's variance comes from: "confidence" = 1 - the
    # confidence head (the class probability if the model has none),
    # "class_prob" = 1 - the highest class probability. Evaluation fuses once
    # per entry; the first is the main result, the others are compared to it.
    variance_from: list[str] = field(default_factory=lambda: ["confidence"])
    min_var: float = 0.01  # floor of the variance from the confidence head
    free_var: float = 0.2  # variance of "free" for voxels a LiDAR ray crossed
    free_stop_margin: float = 0.4  # metres before each return that stay unobserved
    ray_step_ratio: float = 0.5  # ray-marching step as a fraction of the voxel size
    # Ageing: variance added per second. Movable and free voxels that reach
    # init_var are forgotten; static voxels are kept.
    movable_growth: float = 0.2
    free_growth: float = 0.1
    static_growth: float = 0.0
    # Map size in cells beyond the ego grid at any heading.
    margin_xy: int = 2
    margin_z: int = 4


@dataclass
class EvalConfig:
    use_camera_mask: bool = True
    max_samples: int = 0  # 0 = whole split
    batch_size: int = 1
    rayiou: bool = True  # also report RayIoU (SparseOcc protocol)
    # Reproduce the original release: ground truth outside the camera mask set
    # to free before ray casting (not the standard protocol).
    rayiou_legacy_gt_camera_mask: bool = False
    neural_map: NeuralMapConfig = field(default_factory=NeuralMapConfig)


@dataclass
class Config:
    classes: Taxonomy = field(default_factory=Taxonomy)  # the class list; Occ3D-nuScenes by default
    grid: GridConfig = field(default_factory=GridConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        return _to_builtin(dataclasses.asdict(self))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_builtin(v) for v in obj]
    return obj


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: str) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("_base_", None)
    if base:
        base_path = os.path.join(os.path.dirname(path), base)
        data = _deep_merge(_read_yaml(base_path), data)
    return data


def _convert(tp, value, where: str):
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping, got {value!r}")
        return _build(tp, value, where)
    if origin in (list, tuple):
        if not isinstance(value, list | tuple):
            raise TypeError(f"{where}: expected a list, got {value!r}")
        if origin is tuple and args and args[-1] is not Ellipsis:
            if len(args) != len(value):
                raise TypeError(f"{where}: expected {len(args)} items, got {len(value)}")
            return tuple(_convert(a, v, where) for a, v in zip(args, value))
        inner = args[0] if args else Any
        items = [_convert(inner, v, where) for v in value]
        return tuple(items) if origin is tuple else items
    if tp is float:
        if isinstance(value, bool):
            raise TypeError(f"{where}: expected float, got bool")
        if isinstance(value, int | float):
            return float(value)
        if isinstance(value, str):
            # YAML 1.1 reads "1e-4" (no dot) as a string.
            try:
                return float(value)
            except ValueError:
                pass
        raise TypeError(f"{where}: expected float, got {value!r}")
    if tp is int and isinstance(value, bool):
        raise TypeError(f"{where}: expected int, got bool")
    if tp is bool and not isinstance(value, bool):
        raise TypeError(f"{where}: expected bool, got {value!r}")
    if tp in (int, str) and not isinstance(value, tp):
        raise TypeError(f"{where}: expected {tp.__name__}, got {value!r}")
    return value


def _build(cls, values: dict, where: str = ""):
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise KeyError(f"unknown config keys at '{where or 'root'}': {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        kwargs[name] = _convert(hints[name], value, f"{where}.{name}" if where else name)
    return cls(**kwargs)


def _apply_override(data: dict, dotted: str):
    if "=" not in dotted:
        raise ValueError(f"override must look like key=value, got {dotted!r}")
    key, raw = dotted.split("=", 1)
    value = yaml.safe_load(raw)
    node = data
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    data = _read_yaml(path) if path else {}
    for item in overrides or []:
        _apply_override(data, item)
    cfg = _build(Config, data)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    phases = cfg.train.phases
    if not phases:
        raise ValueError("train.phases must not be empty")
    last = 0
    for p in phases:
        if p.until_epoch <= last:
            raise ValueError("train.phases must have increasing until_epoch")
        if p.sampler not in ("labelled", "all", "mixed"):
            raise ValueError(f"unknown sampler {p.sampler!r}")
        if p.sampler == "mixed" and not 0 < p.labelled_per_batch <= cfg.data.batch_size:
            raise ValueError("labelled_per_batch must be in [1, batch_size]")
        if p.lidar_semantics and not p.lidar:
            raise ValueError(f"phase {p.name!r}: lidar_semantics needs lidar: true")
        last = p.until_epoch
    if last < cfg.train.epochs:
        raise ValueError("the last phase must cover train.epochs")
    if cfg.train.tracking.wandb_mode not in ("auto", "online", "offline"):
        raise ValueError(f"unknown train.tracking.wandb_mode {cfg.train.tracking.wandb_mode!r}")
    if cfg.data.sup2d_label_space not in ("occ3d", "legacy_gsam18"):
        raise ValueError(f"unknown sup2d_label_space {cfg.data.sup2d_label_space!r}")
    m = cfg.model
    if m.fusion.type not in ("deformable", "point"):
        raise ValueError(f"unknown model.fusion.type {m.fusion.type!r}")
    if m.fusion.type == "deformable" and m.voxel.use_image:
        if m.fusion.depth_aware and not m.depth.enabled:
            raise ValueError("model.fusion.depth_aware needs model.depth.enabled (or set it false)")
        if m.fusion.embed_dim % m.fusion.heads:
            raise ValueError("model.fusion.embed_dim must be divisible by model.fusion.heads")
        n = len(m.backbone.planes)
        allowed = {2**i for i in range(1, n)}  # decoder levels before the final one
        bad = set(m.fusion.decoder_strides) - allowed
        if bad:
            raise ValueError(f"model.fusion.decoder_strides {sorted(bad)} not in {sorted(allowed)}")
    n = len(m.backbone.planes)
    levels = {2**i: m.backbone.planes[i - 1] for i in range(1, n)}  # decoder stride -> channels
    if m.bottleneck.type not in ("transformer", "none"):
        raise ValueError(f"unknown model.bottleneck.type {m.bottleneck.type!r}")
    if m.bottleneck.type == "transformer":
        if m.bottleneck.stride not in levels:
            raise ValueError(f"model.bottleneck.stride must be one of {sorted(levels)}")
        if levels[m.bottleneck.stride] % m.bottleneck.heads:
            raise ValueError("model.bottleneck.heads must divide that level's channels")
    for s in m.window_attention.strides:
        if s not in levels:
            raise ValueError(f"model.window_attention.strides {s} not in {sorted(levels)}")
        if levels[s] % m.window_attention.heads:
            raise ValueError("model.window_attention.heads must divide that level's channels")
    lo, hi, step = m.depth.bins
    if m.depth.enabled and not (0 < lo < hi and step > 0):
        raise ValueError("model.depth.bins must be (min > 0, max > min, step > 0)")
    if m.depth.from_targets and not m.depth.enabled:
        raise ValueError("model.depth.from_targets needs model.depth.enabled")
    if m.depth_cue.strides:
        if not (m.depth.enabled and m.voxel.use_image and m.fusion.type == "deformable"):
            raise ValueError("model.depth_cue needs the depth head and deformable fusion")
        bad = set(m.depth_cue.strides) - ({1} | set(levels))
        if bad or len(set(m.depth_cue.strides)) < len(m.depth_cue.strides):
            raise ValueError(
                f"model.depth_cue.strides must be distinct entries of {sorted({1} | set(levels))}"
            )
    d = m.decoder
    if d.keep_recall:
        if len(d.keep_recall) != len(d.upsample_kernels):
            raise ValueError(
                f"model.decoder.keep_recall needs one entry per intermediate level"
                f" ({len(d.upsample_kernels)}), got {len(d.keep_recall)}"
            )
        if not all(0 <= r < 1 for r in d.keep_recall):
            raise ValueError("model.decoder.keep_recall entries must be in [0, 1)")
    if not 0 <= d.keep_momentum < 1:
        raise ValueError("model.decoder.keep_momentum must be in [0, 1)")
    if cfg.loss.class_weights.min_count < 0:
        raise ValueError("loss.class_weights.min_count must be non-negative")
    t = cfg.train
    if t.accumulate < 1:
        raise ValueError("train.accumulate must be at least 1")
    if not 0 < t.layer_decay <= 1:
        raise ValueError("train.layer_decay must be in (0, 1]")
    if t.layer_decay < 1 and m.image.backbone != "timm":
        raise ValueError("train.layer_decay needs a timm backbone (model.image.backbone=timm)")
    if m.image.drop_path and m.image.backbone != "timm":
        raise ValueError("model.image.drop_path needs a timm backbone (model.image.backbone=timm)")
    sources = cfg.eval.neural_map.variance_from
    if not sources or len(set(sources)) < len(sources) or not set(sources) <= set(VARIANCE_SOURCES):
        raise ValueError(
            f"eval.neural_map.variance_from must list distinct entries of {VARIANCE_SOURCES},"
            f" got {sources}"
        )


def phase_for_epoch(cfg: Config, epoch: int) -> PhaseConfig:
    for p in cfg.train.phases:
        if epoch < p.until_epoch:
            return p
    return cfg.train.phases[-1]
