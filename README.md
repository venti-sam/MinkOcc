# MinkOcc-Zero

Semantic occupancy prediction on Occ3D-nuScenes from LiDAR and cameras,
trained **without any human labels**. It grew out of MinkOcc
([arXiv 2504.02270](https://arxiv.org/abs/2504.02270)), which needed Occ3D
labels for 10% of the scenes; here the labels come from the sensors and a
frozen 2D segmenter, and Occ3D is used only to score the result.

**Labels from mapping, not annotation.** The training targets are built
offline, per scene (`scripts/build_lidar_targets.py`):

* Geometry: LiDAR accumulated over the scene gives occupied, free and
  *unknown* voxels. Moving objects are found from 2D pseudo-labels instead of
  3D boxes and kept in their own frame; parked ones are recognised and
  accumulated like the static scene; the space behind a moving object stays
  unknown instead of being called free.
* Classes: 2D pseudo-labels (Grounding-DINO + SAM) are voted into the voxels
  over every view of the scene in which a point is visible.

**A single-frame network.** One LiDAR keyframe is sparse, so the network has
to complete it:

* a sparse-convolutional encoder and generative decoder (the Mink-GenUNet of
  the paper) keep the cost proportional to the occupied space;
* a **dense transformer bottleneck** turns the decoder's stride-8 level into
  a token for every cell of the grid, with global self-attention and camera
  cross-attention, so occupancy can be proposed where no LiDAR return
  reached. Window attention refines the stride-4 level;
* **deformable camera attention** at the input, in the bottleneck and before
  the class head, weighted by a depth head that LiDAR supervises for free;
* a **confidence head** says how sure each voxel's class is;
* the images go through a **DINOv3 ViT-B/16** (self-supervised, so no human
  labels behind the image features either) with a small feature pyramid.

**Memory outside the network: a 3D neural map.** After AME-2
([arXiv 2601.08485](https://arxiv.org/abs/2601.08485)), predictions are
fused over time in a world-aligned map by probabilistic winner-take-all,
using the confidence as the variance. Movable classes and free space are
forgotten with time, static structure is kept, and a voxel is occupied, free
or unknown. Evaluation reports single-frame and fused scores side by side.

Every new part is a config switch, so the paper's model and the label-using
protocols remain as ablations ([configs](#configs)). An untrained
MinkOcc-Zero computes the same function as the sparse-convolutional network
(the attention is zero-initialised), so that ablation is clean.

**Status.** Everything is tested on synthetic data with known geometry
(`pytest`, CPU), and the costs are measured on a GPU. Every stage has run on
two real nuScenes scenes (pseudo-labels, targets, the alignment check and
both training phases). **No model has been trained yet**: no accuracy number
exists for this code, and the thresholds of the target builder and the
neural map are untuned. See
[docs/training.md](docs/training.md#what-has-not-been-verified).

```
minkocc/
  config.py            typed dataclass config, YAML with _base_ inheritance, dotted overrides
  geometry.py          poses, Occ3D grid, BEV flips, image augmentation matrices, rays
  lidar_accumulation.py  occupied / free / unknown targets from accumulated LiDAR
  label_lifting.py     2D pseudo-labels voted into voxel classes; movers and parked objects
  data/                dataset, batch sampler, scene splits, 2D labels
  sparse/              sparse tensors and convolutions, pluggable backends (pure PyTorch default)
  models/              image encoder, voxel encoder, deformable camera fusion + depth head,
                       sparse U-Net, voxel transformer, MinkOcc, EMA teacher
  targets.py           per-sample 3D targets: free / occupied / unknown
  losses.py            BCE, 3D CE, rendering, depth, confidence, class weights
  rendering.py         differentiable ray marching through sparse semantic voxels
  neural_map.py        fusing predictions over time (AME-2 winner-take-all), three states
  eval/                Occ3D mIoU and RayIoU, single-frame and fused (pure PyTorch)
  engine/              trainer (DDP, AMP, phases, checkpoints)
  cli/                 minkocc-train, minkocc-eval
configs/               minkocc_zero.yaml (main), ablations/, labelled/
docker/                dev/training image; start.sh, join.sh, stop.sh
scripts/               data preparation, sanity checks, benchmark
tests/                 unit and end-to-end tests (synthetic nuScenes-like scene)
docs/                  conventions, data preparation, training notes
```

## Install

Python 3.10+, PyTorch 2.1+. No compiled extensions are needed.

```bash
pip install -e ".[data,dev]"          # + ".[pseudo]" for 2D pseudo-labels, ".[logging]" for W&B and TensorBoard
pytest                                 # several minutes on CPU; pytest tests/test_neural_map.py runs one file
```

### Docker

A dev/training container (PyTorch 2.7, CUDA 12.8, all extras installed). The
image holds the dependencies only and the repo is bind-mounted, so the
container always runs the code on disk and code changes need no rebuild:

```bash
NUSCENES_DIR=/path/to/nuscenes docker/start.sh   # build the image, (re)create the container "minkocc"
docker/join.sh                                   # shell inside it, as you (-r for root)
docker/stop.sh                                   # stop it (join.sh starts it again)
```

`NUSCENES_DIR` (with Occ3D's `gts/` inside it, if you have it) is mounted at
`data/nuscenes`, where the configs expect it. Leave it unset if `data/` is
already a symlink into `~/data`, which is mounted at the same path. The
container runs as your UID with all GPUs and host IPC. Hugging Face and
torchvision downloads live in the `minkocc-cache` volume, so a rebuild keeps
them. `WANDB_API_KEY` is passed through if it is set. Run from a linked git
worktree, `start.sh` creates a separate container named
`minkocc-<worktree folder>` and leaves the main one alone.

## Data

Expected layout (nuScenes v1.0-trainval; Occ3D-nuScenes `gts` only to evaluate):

```
data/nuscenes/
  v1.0-trainval/ maps/                            # nuScenes metadata archive
  samples/                                        # keyframes; sweeps/ only with data.num_sweeps > 1
  gts/<scene_name>/<sample_token>/labels.npz      # Occ3D: semantics, mask_lidar, mask_camera
```

Training does not read Occ3D at all: without `gts/` it trains and skips
evaluation. See [docs/data.md](docs/data.md#what-to-download).

Preparation, in order (details in [docs/data.md](docs/data.md)):

```bash
python scripts/create_infos.py --root data/nuscenes --version v1.0-trainval
python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml --device cuda   # Grounding-DINO + SAM
python scripts/build_lidar_targets.py configs/minkocc_zero.yaml --dynamic semantic --semantics --device cuda
python scripts/sanity_check.py configs/minkocc_zero.yaml --augment                 # check alignment
```

The target builder prints, per run, how many occupied voxels got a class, the
class histogram and the share of movable-class points it took for parked.
Look at them before a long run: a class missing from the histogram means its
2D prompt is not working.

## Train and evaluate

```bash
minkocc-train configs/minkocc_zero.yaml
torchrun --nproc_per_node 8 -m minkocc.cli.train configs/minkocc_zero.yaml
minkocc-train configs/minkocc_zero.yaml train.lr=2e-4 data.batch_size=1   # dotted overrides
minkocc-train configs/minkocc_zero.yaml --resume auto
docker/train.sh configs/minkocc_zero.yaml          # from the host: detached in the container, resumable
docker/tensorboard.sh                              # charts at http://localhost:6006

minkocc-eval configs/minkocc_zero.yaml work_dirs/minkocc_zero/latest.pth
```

Each run writes `config.yaml` (the resolved config), `train.log`, `log.jsonl`,
TensorBoard logs and checkpoints (`best.pth` for the best val mIoU) to
`train.work_dir`, and to Weights & Biases once you have run `wandb login`
([docs/training.md](docs/training.md#tracking), "Tracking"). Evaluation reports the standard Occ3D
mIoU (camera-mask voxels, for prediction and ground truth alike), geometry
IoU and RayIoU (SparseOcc protocol), frame by frame. With
`eval.neural_map.enabled` (on in `minkocc_zero.yaml`) it then reports the
same metrics for each scene's predictions fused over time, and the share of
scored voxels the fused map still calls unknown.

Start on nuScenes-mini to check the whole pipeline end to end:
`configs/minkocc_zero_mini.yaml`.

## Configs

| Config | Use |
|:--|:--|
| `minkocc_zero.yaml` | **The main line.** No human labels: LiDAR geometry, voted classes, rendering, depth, confidence, then an EMA teacher. Transformer bottleneck, deformable fusion, neural map at evaluation. |
| `minkocc_zero_mini.yaml` | The same on nuScenes-mini, small and short, for debugging. |
| `ablations/resnet50.yaml` | The paper's image backbone: an ImageNet ResNet-50 instead of the DINOv3 ViT-B/16. |
| `ablations/paper_optimizer.yaml` | The paper's optimizer (Adam, no weight decay, one rate for the whole image backbone) instead of the usual ViT fine-tuning recipe. |
| `ablations/sparse_conv.yaml` | No attention among voxels: the generative sparse U-Net alone. |
| `ablations/depth_cue.yaml` | The depth head's reading of each voxel before the keep-or-drop decision of the 1.6, 0.8 and 0.4 m decoder levels. |
| `ablations/keep_recall.yaml` | Keep thresholds of the coarse decoder levels set from the target voxels (recall 99.5 / 99 / 98%) instead of p = 0.5. |
| `ablations/target_depth.yaml` | The depth head also learns from the accumulated LiDAR target. |
| `ablations/camera_s4.yaml` | Camera attention at the 1.6 m decoder level too. |
| `ablations/fine_decisions.yaml` | All four of the above together. |
| `ablations/point_fusion.yaml` | The paper's per-point camera fusion, no depth head. |
| `ablations/sweeps5.yaml` | Five LiDAR sweeps as input instead of one keyframe. |
| `ablations/no_self_training.yaml` | No EMA teacher. |
| `ablations/point_visibility.yaml` | Targets voted with the point z-buffer alone, without surfels (the targets built before them). |
| `labelled/semi10.yaml` | 10% of the scenes with Occ3D labels (the paper's setting, with the protocol fixes). |
| `labelled/semi10_teacher.yaml` | The above plus mean-teacher 3D pseudo-labels. |
| `labelled/semi10_paper.yaml` | The paper's two-stage protocol and architecture. |
| `labelled/full.yaml` | Fully supervised upper bound. |
| `labelled/mini.yaml` | nuScenes-mini debugging run with labels. |

Ablations that are one switch need no file:

```bash
minkocc-eval configs/minkocc_zero.yaml CKPT eval.neural_map.enabled=false   # single-frame only
minkocc-eval configs/minkocc_zero.yaml CKPT eval.neural_map.stochastic=false
minkocc-train configs/minkocc_zero.yaml model.confidence=false train.work_dir=work_dirs/ablations/no_confidence
minkocc-train configs/minkocc_zero.yaml model.image.frozen=true train.work_dir=work_dirs/ablations/frozen_backbone
minkocc-train configs/minkocc_zero.yaml model.image.name=vit_small_patch16_dinov3.lvd1689m train.work_dir=work_dirs/ablations/vit_small
```

How each setting relates to the paper is in [docs/training.md](docs/training.md).

The class list is a config section too (`classes:`, Occ3D-nuScenes by default): names, which
classes move, and the prompts of the 2D pseudo-labeller. See [docs/data.md](docs/data.md#classes).

## Conventions

Every transform is a 4x4 column-vector matrix named `dst_from_src`. Points,
labels, LiDAR targets and cameras are all expressed in the grid frame (the
ego frame after any BEV flip), and image augmentation is folded into
`img_from_grid`, so the model never needs to know which augmentation was
applied. See [docs/conventions.md](docs/conventions.md).

## Speed and the sparse backend

`minkocc.sparse` implements sparse convolutions (Minkowski-style coordinate
conventions, generative transposed convolutions) in plain PyTorch, which
keeps installation trivial. `scripts/benchmark.py` measures a config on a
synthetic scene of full Occ3D size (6 cameras at 384x704, about 31k LiDAR
points, 50k occupied voxels), with the decoder pruning as a trained one
would. On an RTX 5080:

| Config | Inference, 1 frame | Training step, batch 2 | with `train.amp=false` | Occupied voxels the decoder can reach |
|:--|:--|:--|:--|:--|
| `minkocc_zero` (DINOv3 ViT-B/16) | 119 ms | 486 ms, 6.9 GiB | 1063 ms, 7.4 GiB | 100% |
| ... `model.image.frozen=true` | 117 ms | 327 ms, 5.2 GiB | 543 ms, 5.9 GiB | 100% |
| ... `model.image.name=vit_small_patch16_dinov3.lvd1689m` | 104 ms | 350 ms, 5.3 GiB | 565 ms, 5.9 GiB | 100% |
| `ablations/resnet50` | 102 ms | 352 ms, 5.4 GiB | 432 ms, 6.2 GiB | 100% |
| `ablations/sparse_conv` | 109 ms | 439 ms, 5.9 GiB | not measured | 73% |
| `ablations/point_fusion` | 108 ms | 382 ms, 4.9 GiB | not measured | 100% |

Mixed precision is the default (`train.amp`): the ViT needs it. Real frames
are heavier than this scene. On two nuScenes scenes a `minkocc_zero` step
took 0.6 s (0.75 s with the teacher) and the 16 GB card peaked at 13 GB; see
[docs/training.md](docs/training.md#image-backbone).

The image encoder takes 27 ms of an inference frame (10 ms with the
ResNet-50) and one neural map update 9.5 ms. The last column is the point of
the transformer bottleneck:
with sparse convolutions alone the decoder only grows voxels next to ones it
has, and on this scene 27% of the occupied voxels are never even candidates
(road and walls beyond the LiDAR returns). It is a property of the
architecture on a synthetic scene, not an accuracy.

The sparse network dominates the cost, so a faster library would help the
real-time claim. Other libraries can be plugged in behind the same
interface:

```python
from minkocc.sparse import register_backend, set_backend

register_backend("mine", MyBackend())  # implements conv(feats, weight, kernel_map)
```

and selected with `model.sparse_backend=<name>`.

## Citation

```bibtex
@misc{sze2025minkocc,
  title={MinkOcc: Towards real-time label-efficient semantic occupancy prediction},
  author={Samuel Sze and Daniele De Martini and Lars Kunze},
  year={2025},
  eprint={2504.02270},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2504.02270},
}
```

The paper describes the first, semi-supervised MinkOcc. The neural map
follows AME-2 (arXiv 2601.08485), the RayIoU metric follows SparseOcc, and
the first release was built on mmdetection3d and BEVDet/DAL; that code is in
the git history.
