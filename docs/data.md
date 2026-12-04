# Data preparation

All scripts take a config, so paths come from one place (`data.*`). Each one
is idempotent and skips outputs that already exist unless `--overwrite` is
given. The long ones (`--shard i --num-shards n`) can be split across
processes.

## What to download

| | `minkocc_semi10*`, `minkocc_full` | `minkocc_zero` |
|:--|:--|:--|
| nuScenes v1.0-trainval: metadata and `samples/` (keyframe LiDAR, camera images) | needed | needed |
| nuScenes `sweeps/` | only with `data.num_sweeps > 1` | only with `data.num_sweeps > 1` |
| nuScenes lidarseg, panoptic, CAN bus, maps | not used | not used |
| [Occ3D-nuScenes](https://github.com/Tsinghua-MARS-Lab/Occ3D) `gts/` | needed (labelled training scenes and val) | optional: only val is read, for evaluation |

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

## 2. Labelled / unlabelled split

```bash
python scripts/make_split.py configs/minkocc_semi10.yaml
```

Scenes are taken in a seeded random order until 10% of the training frames
are labelled. The split is saved to `data.split_file` and reused. If the file
exists with a different ratio or seed, the run fails instead of silently
using another split. The first release took the first scenes in time order on
every run (gap #7). Only labelled frames load Occ3D labels at all.

## 3. LiDAR-accumulation targets

```bash
python scripts/build_lidar_targets.py configs/minkocc_semi10.yaml --device cuda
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
  frame, so moving objects leave no trails. Parked cars are lost from the
  other frames, which costs density but not correctness.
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
class and the class histogram. On a nuScenes scene expect most static
surfaces to be labelled; a class missing from the histogram means its 2D
prompt is not working. On labelled scenes, compare `semantics` with Occ3D
before a long run. Thresholds and windows are untuned.

`--dynamic boxes --semantics` is also allowed: box-compensated geometry with
voted classes.

## 4. 2D pseudo-labels

```bash
pip install -e ".[pseudo]"
python scripts/generate_pseudo_labels.py configs/minkocc_semi10.yaml --device cuda --shard 0 --num-shards 8
```

Grounding-DINO (`IDEA-Research/grounding-dino-base`) and SAM
(`facebook/sam-vit-huge`) via Hugging Face. Prompts cover all Occ3D classes
except "others", plus the sky (`minkocc/data/pseudo_labels.py`). Where masks
overlap, the highest detection score wins, and that score is stored as the
pixel confidence. Labels are written in Occ3D ids at 1/4 resolution (225x400,
about 30 KB per image). A `meta.json` records prompts, models and thresholds.

To reuse the first release's labels (18-class Grounded-SAM space, full
resolution):

```bash
python scripts/downsample_pseudo_labels.py configs/minkocc_semi10.yaml \
    --src-template "{root}/samples/{cam}_SAM/2d/{stem}.npz" --src-label-space legacy_gsam18
```

The legacy class list was reconstructed after the fact, and two of its ids
were never verified, so regenerating is recommended. Missing label files are
skipped per camera during training. They do not crash the run.

## 5. Class counts

These are computed automatically from the labelled split on the first
training run, or explicitly:

```bash
python scripts/compute_class_counts.py configs/minkocc_semi10.yaml
```

With no labelled frames (`minkocc_zero.yaml`) they come from the voted
`semantics` of the LiDAR targets instead.

## 6. Sanity check

```bash
python scripts/sanity_check.py configs/minkocc_semi10.yaml --augment --num-frames 8
python scripts/sanity_check.py configs/minkocc_zero.yaml --augment     # no Occ3D needed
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
