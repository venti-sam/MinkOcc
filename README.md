# MinkOcc

Label-efficient semantic occupancy prediction on Occ3D-nuScenes from LiDAR and
cameras ([arXiv 2504.02270](https://arxiv.org/abs/2504.02270)).

This is version 2 of the code base. It replaces the mmdet3d/mmcv fork with a
small PyTorch package that only does MinkOcc, and fixes the alignment and
semi-supervision problems found in the gap analysis (see
[docs/upgrade_status.md](docs/upgrade_status.md)). On top of that:

* **Camera-LiDAR fusion by deformable cross-attention.** Sparse voxels query
  all cameras at several FPN scales, at the input, inside the decoder (so
  completed voxels without LiDAR points see the images too) and before the
  semantic head. The paper's per-point fusion is still available
  (`model.fusion.type: point`).
* **A depth head supervised by projected LiDAR.** It needs no labels, and its
  depth distribution makes the attention occlusion-aware.
* **Zero-label training.** Per-voxel classes are voted from 2D pseudo-labels
  over every view of a scene, and moving objects are found without 3D boxes,
  so no human labels are needed at all (`configs/minkocc_zero.yaml`).

The 10% semi-supervised baseline has **not** been re-run on nuScenes yet.
Everything is tested on synthetic data with known geometry (CPU), but nothing
here has been trained on real data.

```
minkocc/
  config.py            typed dataclass config, YAML with _base_ inheritance, dotted overrides
  geometry.py          poses, Occ3D grid, BEV flips, image augmentation matrices, rays
  data/                dataset, semi-supervised batch sampler, scene splits, 2D labels
  sparse/              sparse tensors and convolutions, pluggable backends (pure PyTorch default)
  models/              image encoder, voxel encoder, deformable camera fusion + depth head,
                       sparse U-Net, MinkOcc, EMA teacher
  targets.py           per-sample 3D targets: free / occupied / unknown
  losses.py            BCE, 3D CE, rendering loss, class weights
  rendering.py         differentiable ray marching through sparse semantic voxels
  lidar_accumulation.py  LiDAR occupancy targets for unlabelled frames
  label_lifting.py     2D pseudo-labels voted into 3D voxel classes (zero-label targets)
  eval/                Occ3D mIoU and RayIoU (pure PyTorch)
  engine/              trainer (DDP, AMP, phases, checkpoints)
  cli/                 minkocc-train, minkocc-eval
configs/               YAML experiments
docker/                dev/training image; start.sh, join.sh, stop.sh
scripts/               data preparation and sanity checks
tests/                 unit and end-to-end tests (synthetic nuScenes-like scene)
docs/                  conventions, data preparation, training notes
```

## Install

Python 3.10+, PyTorch 2.1+. No compiled extensions are needed.

```bash
pip install -e ".[data,dev]"          # + ".[pseudo]" for 2D pseudo-labels, ".[logging]" for wandb
pytest                                 # ~1 minute on CPU
```

### Docker

A dev/training container (PyTorch 2.7, CUDA 12.8, all extras installed; the
repo is bind-mounted, so code changes need no rebuild):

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
them. `WANDB_API_KEY` is passed through if it is set.

## Data

Expected layout (nuScenes v1.0-trainval plus the Occ3D-nuScenes `gts`):

```
data/nuscenes/
  samples/ sweeps/ v1.0-trainval/
  gts/<scene_name>/<sample_token>/labels.npz      # Occ3D: semantics, mask_lidar, mask_camera
```

Zero-label training (`minkocc_zero.yaml`) does not read Occ3D at all: without
`gts/` it trains and skips evaluation. Occ3D is needed to evaluate, and for
the semi- and fully supervised configs. See
[docs/data.md](docs/data.md#what-to-download).

Preparation, in order (details in [docs/data.md](docs/data.md)):

```bash
python scripts/create_infos.py --root data/nuscenes --version v1.0-trainval
python scripts/make_split.py configs/minkocc_semi10.yaml               # fixed 10% scene split
python scripts/build_lidar_targets.py configs/minkocc_semi10.yaml --device cuda
python scripts/generate_pseudo_labels.py configs/minkocc_semi10.yaml   # Grounding-DINO + SAM
python scripts/sanity_check.py configs/minkocc_semi10.yaml --augment   # check alignment
```

Existing full-resolution pseudo-labels from the first release can be
converted instead of regenerated with `scripts/downsample_pseudo_labels.py`.

For zero-label training, build the LiDAR targets after the pseudo-labels,
with voted classes and box-free dynamics:

```bash
python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml
python scripts/build_lidar_targets.py configs/minkocc_zero.yaml --dynamic semantic --semantics --device cuda
```

## Train and evaluate

```bash
minkocc-train configs/minkocc_semi10.yaml
torchrun --nproc_per_node 8 -m minkocc.cli.train configs/minkocc_semi10.yaml
minkocc-train configs/minkocc_semi10.yaml train.lr=2e-4 data.batch_size=1   # dotted overrides
minkocc-train configs/minkocc_semi10.yaml --resume auto

minkocc-eval configs/minkocc_semi10.yaml work_dirs/minkocc_semi10/latest.pth
```

Each run writes `config.yaml` (the resolved config), `train.log`, `log.jsonl`
and checkpoints to `train.work_dir`. Evaluation reports the standard Occ3D
mIoU (camera-mask voxels, for prediction and ground truth alike), geometry
IoU and RayIoU (SparseOcc protocol).

| Config | Use |
|:--|:--|
| `minkocc_semi10.yaml` | **Recommended 10% baseline.** Warm-up on labelled frames, then mixed batches (1 labelled + 1 unlabelled) with Occ3D, LiDAR-accumulation and rendering losses. |
| `minkocc_semi10_teacher.yaml` | The above plus mean-teacher 3D pseudo-labels. |
| `minkocc_semi10_paper.yaml` | The paper's two-stage protocol (supervised, then 2D CE + LiDAR BCE on all frames) and architecture (per-point fusion, no depth head). |
| `minkocc_zero.yaml` | **No human labels.** LiDAR geometry, classes voted from 2D pseudo-labels, rendering, depth, then an EMA teacher. Occ3D is used only for evaluation. |
| `minkocc_full.yaml` | Fully supervised upper bound. |
| `minkocc_mini.yaml` | nuScenes-mini debugging run. |

How each setting relates to the paper is in [docs/training.md](docs/training.md).

## Conventions

Every transform is a 4x4 column-vector matrix named `dst_from_src`. Points,
labels, LiDAR targets and cameras are all expressed in the grid frame (the
ego frame after any BEV flip), and image augmentation is folded into
`img_from_grid`, so the model never needs to know which augmentation was
applied. See [docs/conventions.md](docs/conventions.md).

## Sparse convolution backends

`minkocc.sparse` implements sparse convolutions (Minkowski-style coordinate
conventions, generative transposed convolutions) in plain PyTorch. This keeps
installation trivial. On an RTX 5080, with a synthetic scene at full Occ3D size
(6 cameras at 384x704, ~30k LiDAR points), a batch-2 training step takes about
330-345 ms in fp32 and 280-300 ms with `train.amp=true`, using under 5 GiB.
One inference frame takes about 95 ms, of which the image encoder is under
20 ms. With the paper's per-point fusion and no depth head the step is about
280 ms (fp32) and inference 88 ms. The sparse network dominates, so a faster
library would help the real-time claim. Other libraries can be plugged in
behind the same interface:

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

The first release was built on mmdetection3d and BEVDet/DAL; the RayIoU
metric follows SparseOcc. That code is in the git history.
