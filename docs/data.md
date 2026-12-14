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

## Classes

The class list is a config section, `classes:` (`minkocc/taxonomy.py`). It
defaults to Occ3D-nuScenes' 18 classes, so a config that does not mention it
behaves as before. It decides the model's output size, the free id, which
classes the label lifting treats as movable (kept out of the static scene)
and the neural map forgets, the prompts of the 2D pseudo-labeller, and the
names in the metrics.

```yaml
classes:
  names: [car, road, building, free]      # occupied classes, then "free" (always last)
  movable: [car]                          # classes that can move
  prompts:                                # text prompts of scripts/generate_pseudo_labels.py
    car: [car, van]
    road: [road]
    building: [building, wall]
    sky: [sky]
```

Rules, checked when the config loads: `free` is last and named so; no class
is called `sky` (a 2D label); at most 254 classes (254 and 255 are reserved);
`movable` and `prompts` name classes of the list. Set all three when you
change `names`: the Occ3D prompts do not fit another list, and the loader says
so. `classes.prompts` is only read by the pseudo-labeller.

What this does not cover yet: the cameras (`data.cameras`, defaults to
nuScenes' six), the dataset reader (`minkocc/data/dataset.py` expects the
nuScenes info files and Occ3D ground truth, hence the `occ3d_*` batch keys and
`data.sup2d_label_space: occ3d`, which means "the ids of `classes`"), and the
LiDAR range-image bins of the label lifting (`VoteConfig.range_*`, matched to
the nuScenes sensor). Metrics and the Occ3D comparison script still assume
Occ3D's ground truth. `scripts/benchmark.py` and
`scripts/compare_targets_with_occ3d.py` are about Occ3D itself and use its
class ids. `tests/test_taxonomy.py` runs a 4-class list through the model,
losses, teacher, neural map and metrics, and fails if pipeline code imports
the Occ3D constants again.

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
  it, it is the nearest point in its camera z-buffer cell, and no surfel lies
  clearly in front of it (next item). Votes from pixels on a label boundary
  are down-weighted (2D masks bleed there). Each occupied voxel takes the
  confidence-weighted majority class if `--min-votes` and `--min-purity` are
  met, else 255 (no class).
* **Surfels** (`--visibility surfels`, the default; `points` turns them off).
  Points alone leave holes, and a camera ray through a hole reaches the points
  behind, which then take the label of what the camera sees in front. The
  worst case is an object right beside the ego vehicle, below the LiDAR's
  roofline: the scan barely samples it, so the wall behind a parked car is
  voted "car". The accumulated points are therefore also rendered into each
  camera as small discs (`minkocc/surfels.py`), with no class-specific rule:
  each disc lies in the plane fitted to its neighbourhood (so a road or a wall
  does not hide itself), grows as its neighbourhood thins out (so sparse
  surfaces close), and faces the camera where no plane fits. A point on a
  disc is in front of it within the disc's thickness, scaled by how obliquely
  the ray meets the disc, so surfaces seen at grazing angles stay visible. A
  keyframe ignores the discs its own scan saw through (an object that has
  since left). The own-frame votes that find moving objects use the
  keyframe's own points as discs too.

Output: `state` as above, plus `semantics` (voted class per occupied voxel,
255 where unsure). The script prints the share of occupied voxels that got a
class, the class histogram, and how many movable-class points it took for
parked. On a nuScenes scene expect most static surfaces to be labelled; a
class missing from the histogram means its 2D prompt is not working, and a
parked share near 0% or 100% means the parked test is not. On scenes with
Occ3D, compare the targets with it before a long run:

```bash
python scripts/compare_targets_with_occ3d.py configs/minkocc_zero.yaml --stride 14
```

It reads Occ3D only to report, inside the camera mask, how much of Occ3D's
occupied space the target occupies, leaves unknown or calls free, and for each
class what share of its voxels the target labels correctly, and how many of the
voxels the target calls that class are that class in Occ3D. Thresholds and
windows are untuned. Choosing them from this output uses Occ3D as a validation
signal; report it as such.

First measurement (2010 training frames, every 14th, default thresholds):

* **Geometry is reliable.** Where the target says occupied it is right 98.9%
  of the time, and 98.6% of its free/occupied calls agree with Occ3D. It
  occupies 56% of Occ3D's occupied voxels, leaves 40% unknown (no supervision
  there; Occ3D densifies surfaces the LiDAR never hit) and calls 4.5% free.
  Of Occ3D's free voxels, 87% are free and 13% unknown in the target.
* **Static classes are good:** precision 92% vegetation, 87% driveable
  surface, 83% manmade, 76% sidewalk, 73% terrain.
* **Movable classes are not.** Of the voxels the target calls car, truck, bus,
  pedestrian or barrier, only 21%, 32%, 21%, 22% and 30% are that class in
  Occ3D; the rest are manmade, road, sidewalk or vegetation voxels. They are
  not a thin halo around real objects: only 1 to 5% lie within one voxel of a
  voxel that Occ3D labels with that class, and the median distance to one is
  16 voxels (6 m) for cars and 30 voxels for trucks and buses. The 2D labels
  themselves look clean (tight car masks on the frames drawn), so the fault is
  in the lifting. They are on walls, kerbs and ground, and 47% have a real car
  between them and the ego, against 16% of other occupied voxels: points behind
  a car seem to take its label, probably where the keyframe's LiDAR passes
  glass or misses wet paint, so the visibility test lets them through. Not
  verified beyond that.
  About 30% of Occ3D's vehicle voxels are free in the target (the vehicle
  moved, so other keyframes' rays pass through where it was); most of the rest
  have no class.
* **`trailer` and `others` are never produced** (under 0.01 voxels per frame,
  against 87 and 32 in Occ3D). Class weights ignore classes below
  `loss.class_weights.min_count` voxels per frame instead of giving them
  nearly all the weight.

The leak behind movable objects was mostly a visibility fault: objects close to
the ego vehicle, below the LiDAR's roofline, are barely sampled by the scan, so
camera rays passed between their points. Surfels (above) fix it for every class
at once. On 25 training scenes (1009 frames, every 29th scene, Occ3D as a
development signal), `--visibility points` against `surfels`:

| Of the voxels the target calls ... | points | surfels |
|:--|--:|--:|
| car, share that is car in Occ3D | 18.7% | 58.0% |
| truck | 35.7% | 56.6% |
| bus | 22.7% | 66.7% |
| pedestrian | 28.4% | 71.9% |
| manmade | 78.4% | 84.1% |
| vegetation | 92.1% | 94.3% |
| driveable surface | 88.2% | 89.0% |

| Of Occ3D's voxels of ..., share the target labels right | points | surfels |
|:--|--:|--:|
| car | 24.7% | 22.6% |
| driveable surface | 45.1% | 41.4% |
| manmade | 41.3% | 39.4% |
| vegetation | 29.6% | 24.9% |
| terrain | 24.8% | 18.6% |

The price is fewer labelled static voxels: discs of thin structures the camera
sees past (cables, sparse branches) and of sparsely sampled ground hide some of
what lies behind. Those voxels mostly become occupied without a class rather
than wrongly labelled; their wrong labels fall (driveable surface 3.5 to 0.8%,
manmade 14 to 7%). Tried and dropped: each scan's own range image as a
triangle mesh (cars 21%: the gaps between rings are not the main leak); discs
sized by their neighbourhood's spread, and thin discs for line-shaped
neighbourhoods (a little more static coverage, but cars back to 36 to 49%,
because a parked car seen in a few laser rings also looks like lines).

`--dynamic boxes --semantics` is also allowed: box-compensated geometry with
voted classes.

### Scoring the labels like a model

`scripts/score_labels.py` scores label grids as if they were predictions, with
the metrics of `minkocc-eval` (mIoU and geometry IoU in the camera mask,
RayIoU). Occupied voxels keep their class, or count as `others` when the vote
left them without one; free and unknown voxels count as free. This is how
PseudoWorld (arXiv 2611.37459) reports its labels: 22.9 mIoU, 54.1 IoU and
22.0 RayIoU on nuScenes val. The script also prints night and rain scenes on
their own.

To score labels on val, build them from val pseudo-labels in their own folder
(`data/nuscenes/minkocc/val_only/`). Those labels are for measuring only and
are never trained on:

```bash
TPL='data.sup2d_template="{root}/minkocc/val_only/pseudo2d_ds4/{cam}/{stem}.npz"'
DIR=data.lidar_target_dir=data/nuscenes/minkocc/val_only/labels_v1
python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml --split val --device cuda "$TPL"
python scripts/build_lidar_targets.py configs/minkocc_zero.yaml --split val --dynamic semantic --semantics --device cuda "$TPL" $DIR
python scripts/score_labels.py configs/minkocc_zero.yaml --split val $DIR --out labels_v1_val.json
```

RayIoU runs at about 1 s per frame on a GPU, and far slower on a CPU
(`--no-rayiou` skips it). On every 14th training frame (2,010 frames, Occ3D as
a development signal, no RayIoU), the surfel targets above score 15.24 mIoU
and 55.81 IoU, and only 5.90 mIoU on night scenes. Of the scored voxels, 19.1%
are unknown and 4.4% are occupied without a class.

## 4. 2D pseudo-labels

```bash
pip install -e ".[pseudo]"
python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml --device cuda --shard 0 --num-shards 8
```

Grounding-DINO (`IDEA-Research/grounding-dino-base`) and SAM
(`facebook/sam-vit-huge`) via Hugging Face. Prompts are `classes.prompts`:
for Occ3D every class except "others", plus the sky (`minkocc/taxonomy.py`). Where masks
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
