# Data preparation

All scripts take a config, so paths come from one place (`data.*`). Each one
is idempotent and skips outputs that already exist unless `--overwrite` is
given. The long ones (`--shard i --num-shards n`) can be split across
processes.

## What to download

| | `minkocc_zero` and `ablations/` | `labelled/` |
|:--|:--|:--|
| nuScenes v1.0-trainval metadata: `v1.0-trainval/` and `maps/` | needed | needed |
| nuScenes `samples/` (keyframe LiDAR, camera images) | needed | needed |
| nuScenes `sweeps/` | only with `data.num_sweeps > 1` | only with `data.num_sweeps > 1` |
| nuScenes lidarseg, panoptic, CAN bus, map expansion | not used | not used |
| [Occ3D-nuScenes](https://github.com/Tsinghua-MARS-Lab/Occ3D) `gts/` | optional: only val is read, for evaluation | needed (labelled training scenes and val) |
| Occ3D-nuScenes `imgs/`, `annotations.json` | not used | not used |

### Where the files go

```
data/nuscenes/                      # data.root
  v1.0-trainval/                    # nuScenes metadata tables (*.json)
  maps/                             # four PNGs from the same metadata archive
  samples/CAM_FRONT/*.jpg ...       # six cameras, keyframes
  samples/LIDAR_TOP/*.pcd.bin
  sweeps/LIDAR_TOP/*.pcd.bin        # only with data.num_sweeps > 1
  gts/scene-0001/<sample_token>/labels.npz   # Occ3D; data.occ3d_dir
  minkocc_infos_{train,val}.pkl     # written by section 1
  minkocc/                          # written by sections 3-5: targets, 2D labels, class counts
```

**nuScenes** (from the [download page](https://www.nuscenes.org/nuscenes#download),
"Full dataset (v1.0)", "Trainval"; an account is needed). Extract every
archive into the same folder: they share the top-level directories.

* The metadata archive gives `v1.0-trainval/` and `maps/`. Keep `maps/`:
  nothing here reads a map, but the nuScenes devkit refuses to load the
  dataset when the four PNGs are missing, so `create_infos.py` fails.
* The ten file-blob parts give `samples/` and `sweeps/`. With
  `data.num_sweeps: 1` (the default) only `samples/` is read, so the
  keyframe-only archives are enough.
* The CAN bus and map expansions, lidarseg and panoptic are not read. Ego
  motion comes from the `ego_pose` table of the metadata.

**Occ3D-nuScenes** (link in the [Occ3D repository](https://github.com/Tsinghua-MARS-Lab/Occ3D)).
Its `trainval/` folder holds `gts`, `imgs` and `annotations.json`. Only
`gts` is needed: extract it so that the files are
`data/nuscenes/gts/<scene_name>/<sample_token>/labels.npz`, each with
`semantics`, `mask_lidar` and `mask_camera`. `imgs` is a copy of the nuScenes
camera keyframes, and the scene and token names come from the nuScenes
metadata, not from `annotations.json`.

A folder prepared for BEVFormer-style code such as CVT-Occ
(`data/occ3d-nus/` with `samples/`, `v1.0-trainval/`, `maps/`, `gts/`) has
the same layout inside: symlink it as `data/nuscenes`, or set `data.root`,
`data.occ3d_dir` and the info paths. Their `occ_infos_temporal_*.pkl` files
are not read; section 1 writes this project's own.

Zero-label training reads no Occ3D file. Without `gts/` it trains normally
and skips evaluation with a warning; add `gts/` later and run `minkocc-eval`
on the checkpoints. The 2D pseudo-labels are generated locally (section 4),
so nothing else is downloaded except the Hugging Face models, which are
fetched on first use. A semi-supervised run whose labelled frames have no
Occ3D file stops at start-up instead of failing mid-epoch.

The nuScenes metadata also holds the 3D boxes. `minkocc_zero` never reads
them (`--dynamic semantic`), and the info files only record them.

## 1. Info files

```bash
pip install -e ".[data]"
python scripts/create_infos.py --root data/nuscenes --version v1.0-trainval
```

This writes `minkocc_infos_{train,val}.pkl` with one record per keyframe. The
schema is in the script's docstring. Records include global 3D boxes with
instance tokens, which the LiDAR accumulation needs. Info files from the
first release are not compatible: their camera matrices were the source of
gap #1.

The script stops if keyframe files are missing. With a partial download, pass
`--skip-missing`: it leaves out every scene that has a missing LiDAR or camera
keyframe and says how many. The steps below skip what already exists, so
rerun the script and then the same commands when the rest has arrived.

## 2. Labelled / unlabelled split

Only for the `labelled/` configs; `minkocc_zero` has no labelled frames and
no split file.

```bash
python scripts/make_split.py configs/labelled/semi10.yaml
```

Scenes are taken in a seeded random order until 10% of the training frames
are labelled. The split is saved to `data.split_file` and reused. If the file
exists with a different ratio or seed, the run fails instead of silently
using another split. The first release took the first scenes in time order on
every run (gap #7). Only labelled frames load Occ3D labels at all.

## 3. LiDAR-accumulation targets

For `minkocc_zero`, see "Zero-label targets" below. For the `labelled/`
configs:

```bash
python scripts/build_lidar_targets.py configs/labelled/semi10.yaml --device cuda
```

Output: one `{lidar_target_dir}/{scene}/{token}.npz` per training keyframe,
holding `state` (0 free, 1 occupied, 255 unknown). The method is in
`minkocc/lidar_accumulation.py`:

* Occupied: keyframe LiDAR from the whole scene. Static points are moved with
  the ego poses. Points inside a 3D box follow the box pose, so moving
  objects are compensated, not smeared.
* Free: voxels crossed by LiDAR rays from the 3 keyframes on each side, up to
  0.4 m before each return. Voxels inside a current box are never free.
* Ego-vehicle returns are removed.

Only boxes and poses are used, no semantic labels. Defaults are untuned
(window sizes, margins). Check a few targets against Occ3D on labelled frames
before a long run.

### Zero-label targets

```bash
python scripts/build_lidar_targets.py configs/minkocc_zero.yaml --dynamic semantic --semantics --device cuda
```

This needs the 2D pseudo-labels (section 4) first, and uses no human labels:
no 3D boxes, no lidarseg and no Occ3D. It follows Occ3D's own recipe
(accumulate LiDAR, label points, vote per voxel) with lidarseg replaced by the
2D pseudo-labels. The method is in `minkocc/label_lifting.py`:

* **Moving objects without boxes.** Each keyframe's points are labelled from
  that keyframe's cameras. Points labelled as a movable class (car, bus,
  pedestrian, ...) and their unlabelled neighbours are used only in their own
  frame, so moving objects leave no trails.
* **Parked objects.** A movable-class point that at least
  `--parked-min-support` (default 3) other keyframes re-observe at the same
  place, and that no other keyframe's range image sees through, did not
  move. It is accumulated over the scene like static structure, so parked
  cars are dense and complete instead of one-sided shells. `0` turns the
  test off.
* **Mover shadows.** A moving object's own keyframe only sees the side
  facing the sensor. The voxels up to `--mover-shadow` metres (default 6)
  behind its returns, along each ray, are unknown instead of free, unless a
  ray of that same keyframe passed through them. Without this, rays from
  other keyframes (taken when the object was elsewhere) marked the object's
  far side as free, and the network was taught not to complete it.
* **Ghosts.** A voxel that only other frames' points occupy, but that at least
  `--ghost-passes` (default 3) rays from nearby frames pass through, becomes
  unknown. This catches movers the 2D labels missed.
* **Voting.** Static points of the whole scene are projected into every camera
  of every keyframe. A view votes only where the point is visible at that
  moment: the keyframe's LiDAR range image has no return clearly in front of
  it, and it is the nearest point in its camera z-buffer cell. Votes from
  pixels on a label boundary are down-weighted (2D masks bleed there). Each
  occupied voxel takes the confidence-weighted majority class if
  `--min-votes` and `--min-purity` are met, else 255 (no class).

Output: `state` as above, plus `semantics` (voted class per occupied voxel,
255 where unsure). The script prints the share of occupied voxels that got a
class, the class histogram, and how many movable-class points it took for
parked. On a nuScenes scene expect most static surfaces to be labelled; a
class missing from the histogram means its 2D prompt is not working, and a
parked share near 0% or 100% means the parked test is not. On scenes with
Occ3D, compare `semantics` with it before a long run. Thresholds and windows
are untuned.

`--dynamic boxes --semantics` is also allowed: box-compensated geometry with
voted classes.

## 4. 2D pseudo-labels

```bash
pip install -e ".[pseudo]"
python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml --device cuda --shard 0 --num-shards 8
```

Grounding-DINO (`IDEA-Research/grounding-dino-base`) and SAM
(`facebook/sam-vit-huge`) via Hugging Face. Prompts cover all Occ3D classes
except "others", plus the sky (`minkocc/data/pseudo_labels.py`). Where masks
overlap, the highest detection score wins, and that score is stored as the
pixel confidence. Labels are written in Occ3D ids at 1/4 resolution (225x400,
about 8 KB per image). A `meta.json` records prompts, models, thresholds and
the precision.

Measured on an RTX 5080: 0.6 s per image, so about 28 hours for the 168,780
training images. Both models run in half precision, and Grounding-DINO's image
features are shared by the five prompt groups of an image. `--fp32` runs at
full precision and takes 3 times as long. Half precision moves the detection
scores by 0.003 on average with no bias, so about 1% of the detections land on
the other side of the box threshold; the targets built from two scenes with
either setting had the same statistics.

To reuse the first release's labels (18-class Grounded-SAM space, full
resolution):

```bash
python scripts/downsample_pseudo_labels.py configs/labelled/semi10.yaml \
    --src-template "{root}/samples/{cam}_SAM/2d/{stem}.npz" --src-label-space legacy_gsam18
```

The legacy class list was reconstructed after the fact, and two of its ids
were never verified, so regenerating is recommended. Missing label files are
skipped per camera during training. They do not crash the run.

## 5. Class counts

These are computed automatically on the first training run, or explicitly:

```bash
python scripts/compute_class_counts.py configs/minkocc_zero.yaml
```

With no labelled frames (`minkocc_zero.yaml`) they come from the voted
`semantics` of the LiDAR targets; with labelled frames, from Occ3D on the
labelled split.

## 6. Sanity check

```bash
python scripts/sanity_check.py configs/minkocc_zero.yaml --augment --num-frames 8   # no Occ3D needed
python scripts/sanity_check.py configs/labelled/semi10.yaml --augment               # against Occ3D
```

This runs the guideline's two checks through the training data path, against
Occ3D on labelled frames, or the voted LiDAR targets when the split has no
labelled frames (`--reference` picks one explicitly):

* LiDAR points versus occupied reference voxels, at zero shift and shifted
  by one voxel. Zero shift must win. Against the LiDAR targets, which are
  built from the same points, this checks the dataset's transforms and flips
  rather than the grid.
* The reference rendered into each camera versus the pseudo-labels.

It also writes overlay images (image with LiDAR projected by the fusion
matrix, pseudo-labels, rendered reference). Run it once before training on a
new machine or after any data change.
