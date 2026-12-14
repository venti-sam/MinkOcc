# Run report: minkocc_zero, 10–14 Dec 2026

The first full training run of the zero-label model (`configs/minkocc_zero.yaml`
at commit 9e3097e). It
was stopped by hand during epoch 29 of 30 after a bug in the second training
phase was found. This file records what was run, how, what came out and what
was learned. The checkpoints, logs and pictures were deleted afterwards, except
`work_dirs/minkocc_zero/epoch_10.pth` (the last checkpoint before the bug)
and its `config.yaml`. The charts and pictures are still in the W&B run
[gbr93x89](https://forge.coreweave.com/wandb/sze/minkocc/runs/gbr93x89).

## In short

* Best val score (38 of the 150 val scenes): **mIoU 16.30, RayIoU 20.24 at
  epoch 10**. Geometry IoU and RayIoU kept rising afterwards (53.70 and 21.21
  at best), but mIoU did not.
* From epoch 13 the EMA teacher filled space no sensor saw with "motorcycle".
  Motorcycle IoU fell from 13.6 to 0.2 and stayed there. Cause and evidence are
  under "What went wrong".
* The neural map (predictions fused over each scene by a fixed rule) made every
  headline score worse at every evaluation.
* Label-free camera-only methods published in 2025–2026 report 21–25 mIoU on
  Occ3D val, well above this run. The likely main gap is the pseudo-labels:
  mostly right where they exist, but they cover only a fifth to two-fifths of
  each class's voxels.
* Decisions: drop the teacher phase, leave the neural map off, work on the
  pseudo-labels and a world model trained on them next.

## Data

* nuScenes keyframes (2 Hz), 6 cameras and the top LiDAR.
* Training: all 700 train scenes, 28,130 frames. No Occ3D labels were read
  for training (`labelled_ratio: 0`).
* Scoring: Occ3D-nuScenes val, 150 scenes. Mid-run evaluations used every 4th
  val scene (38 scenes, 1,520 frames). Val was used only for scoring and for
  choosing the best checkpoint, as in the papers; no val frame was trained on.
* The nuScenes test split was not touched. It has no Occ3D labels, so it
  cannot be scored here.

## Pseudo-labels (no human labels anywhere)

| What | Source | Loss |
|:--|:--|:--|
| Geometry: occupied / free / unknown | LiDAR sweeps of the whole scene accumulated into the 0.4 m grid, with ray casting for free space; moving objects found from the 2D labels | BCE on known voxels |
| Classes of occupied voxels | 2D pseudo-labels voted into the voxels over all views of the scene | 3D cross-entropy, weight 0.5 |
| 2D pseudo-labels | Grounding-DINO (base) finds boxes from text prompts per class, SAM (ViT-H) turns them into masks | rendering loss, weight 0.5 |
| Depth | LiDAR projected into each camera | depth CE, weight 1.0 |
| Confidence | whether the predicted class equals the target | BCE, weight 0.2 |
| Phase 2 only | confident EMA-teacher predictions | 3D CE, weight 0.5 |

Class weights: effective-number weighting (beta 0.999) on the voted classes,
classes below 1 voxel per frame get 0. Trailer and others got weight 0 and
were never predicted.

Measured quality of these targets against Occ3D on training scenes (Occ3D
read only to report; details in `docs/data.md`):

* Geometry: where the targets say occupied they are right 98.9% of the time,
  but they cover only 56% of Occ3D's occupied voxels; 40% are left unknown.
* Classes, with surfel visibility (the default, commit ba350c8): of the
  voxels labelled car, truck, bus or pedestrian, 57–72% are that class in
  Occ3D; static classes 84–94%. But they label only a small share of each
  class: 23% of Occ3D's car voxels, 41% of driveable surface, 39% of manmade,
  25% of vegetation, 19% of terrain. The labels are mostly right where they
  exist, and missing almost everywhere else.

## Model

* Sparse-convolution encoder and generative decoder on the 200 × 200 × 16 grid
  (0.4 m voxels), dense transformer bottleneck at stride 8, window attention at
  stride 4.
* Images: DINOv3 ViT-B/16 (`vit_base_patch16_dinov3.lvd1689m`), fine-tuned at
  half the learning rate, fused into voxels by deformable camera attention.
* Heads: classes (17 + free), occupancy per decoder level, depth, confidence.

## Training

| Setting | Value |
|:--|:--|
| Epochs | 30 planned; stopped in epoch 29 |
| Phase 1, `pseudo3d` | epochs 1–12: all losses above except the teacher |
| Phase 2, `self_training` | epochs 13–30: plus an EMA teacher (momentum 0.999) whose predictions with probability ≥ 0.7 labelled the voxels the votes left open |
| Optimiser | AdamW, lr 1e-4, weight decay 0.05; 1,000 warm-up steps then cosine |
| Batch | 2 frames, no gradient accumulation; 14,065 steps per epoch |
| Precision | bfloat16 mixed precision, ViT blocks recomputed in the backward pass |
| Hardware | one RTX 5080 (16 GB); peak memory about 9 GB in phase 1, 11.5 GB in phase 2 |
| Speed | 0.61 s per step in phase 1 (2.4 h per epoch), 0.87 s in phase 2 (3.4 h per epoch); the teacher runs on every frame |
| Evaluation | every 5 epochs on 38 val scenes, about 43 minutes each; best checkpoint by mIoU |
| Tracking | TensorBoard (`docker/tensorboard.sh`) and W&B: losses, learning rate, speed, memory, scores, and pictures of 4 fixed val frames and 4 fixed training frames with their pseudo-labels |
| Launcher | `docker/train.sh`: detached tmux session, resumes from `latest.pth` |

## Results (38 val scenes)

| | ep 5 | ep 10 | ep 15 | ep 20 | ep 25 |
|:--|--:|--:|--:|--:|--:|
| **mIoU** | 15.92 | **16.30** | 15.10 | 15.87 | 16.15 |
| **Geometry IoU** | 50.33 | 48.75 | 52.67 | 53.48 | **53.70** |
| **RayIoU** | 19.37 | 20.24 | 20.15 | **21.21** | 21.00 |
| RayIoU @1 / @2 / @4 m | 16.3 / 19.5 / 22.4 | 17.1 / 20.3 / 23.3 | 17.2 / 20.3 / 23.0 | 18.1 / 21.3 / 24.2 | 18.0 / 21.1 / 23.9 |

IoU per class:

| Class | ep 5 | ep 10 | ep 15 | ep 20 | ep 25 |
|:--|--:|--:|--:|--:|--:|
| barrier | 13.63 | 14.14 | 13.89 | 12.79 | 13.05 |
| bicycle | 2.85 | 5.55 | 0.70 | 4.57 | 7.78 |
| bus | 11.05 | 14.88 | 14.37 | 16.78 | 14.90 |
| car | 20.21 | 17.66 | 19.86 | 19.65 | 19.93 |
| construction vehicle | 5.92 | 6.37 | 6.94 | 8.01 | 7.96 |
| motorcycle | 7.54 | 13.59 | 0.24 | 0.21 | 0.19 |
| pedestrian | 5.68 | 8.20 | 10.35 | 10.99 | 12.01 |
| traffic cone | 4.00 | 4.80 | 5.69 | 6.18 | 8.34 |
| truck | 17.68 | 16.05 | 15.12 | 17.90 | 15.03 |
| driveable surface | 61.02 | 59.19 | 54.10 | 56.05 | 57.26 |
| other flat | 1.69 | 1.37 | 0.88 | 1.53 | 1.56 |
| sidewalk | 27.70 | 25.54 | 25.38 | 25.15 | 25.62 |
| terrain | 29.82 | 29.46 | 27.14 | 26.22 | 27.00 |
| manmade | 34.14 | 34.36 | 35.65 | 37.11 | 37.09 |
| vegetation | 27.68 | 25.83 | 26.40 | 26.62 | 26.88 |
| others, trailer | 0 | 0 | 0 | 0 | 0 |

The run was stopped before its final evaluation on all 150 val scenes.

### Neural map

Change in score when each scene's predictions were fused over time
(`minkocc/neural_map.py`, after AME-2), with the variance taken from the
confidence head / from the class probability:

| | ep 5 | ep 10 | ep 15 | ep 20 | ep 25 |
|:--|--:|--:|--:|--:|--:|
| mIoU | −0.61 / −0.11 | −0.83 / −0.39 | −0.28 / −0.58 | −0.41 / −0.62 | −0.55 / −0.72 |
| RayIoU | −3.77 / −3.33 | −3.84 / −3.51 | −4.19 / −3.78 | −4.03 / −3.65 | −4.11 / −4.11 |

It never helped. The likely reasons, not tested: the targets are built from
the whole scene, so a single frame already learns what the map would add; and
the fixed rule picks between old and new predictions partly at random, so a
guess made from far away can replace a better, closer one.

## What went wrong: the teacher filled unseen space with motorcycles

Motorcycle IoU fell from 13.6 at epoch 10 to 0.2 from epoch 15 on, and
mIoU fell by about 0.8 because of it. Three checks on saved checkpoints, on
the CPU, found why:

1. **The model did not forget motorcycles; it invented them.** On the 16 val
   frames with the most real motorcycle voxels (from 2 scenes), epochs 10, 15 and 20 found the
   same share of them (43%, 42%, 46%). On 24 val frames spread over all scored
   scenes, the voxels predicted as motorcycle went from 1,136 (epoch 10) to
   50,404 (epoch 20) inside the scored area, and from 2,186 to 3.6 million
   outside it: about a quarter of the whole grid in every frame, mostly in
   space no sensor saw, from the ground up.
2. **The teacher taught it.** On 6 training frames, 98% of the epoch-20
   teacher's labels that reached the loss were in voxels the LiDAR never saw,
   and 65% of those said motorcycle. The design meant the teacher to label
   only voxels the LiDAR saw as occupied and the votes left without a class.
3. **Class weights amplified it.** The teacher's cross-entropy used the same
   class weights as the votes: 7.7 for motorcycle against 0.014 for driveable
   surface. Motorcycle made up 96% of the weighted teacher loss. The student
   learnt "unseen space is motorcycle" and the EMA teacher copied the student.

The same happened, more weakly, to bicycle in some evaluations. RayIoU hardly
noticed, because its rays stop at the first visible surface.

The fix (teacher labels only on LiDAR-occupied voxels without a vote, and
no class weights on them) is in commit ecac8bb with a test. It was never
trained: the teacher phase was dropped instead.

Whether phase 2 helped at all is unknown. Geometry IoU and RayIoU rose after
epoch 12, but those epochs were also simply more training with a falling
learning rate (the training loss was still falling at epoch 12). The
comparison would be `configs/ablations/no_self_training.yaml`.

## What the pictures showed

* Good: wide roads, trees, buildings and large vehicles in daylight; the
  training frames came close to Occ3D where their pseudo-labels were good.
* Night is the weak spot: roads break up and side streets go missing, and the
  night pseudo-labels are poor too.
* Label mistakes are copied: a false bus in one training frame's
  pseudo-labels was learnt and grew over training.
* Unscored space (outside Occ3D's camera mask) fills with false classes, from
  epoch 15 with motorcycles.

## Context: other label-free methods on Occ3D-nuScenes val

As reported in the table of PseudoWorld (arXiv 2611.37459, Nov 2026); their
scoring settings were not checked against ours, and they use cameras only:

| Method | mIoU | RayIoU |
|:--|--:|--:|
| QueryOcc | 21.3 | 20.8 |
| FreeOcc | 22.8 | 21.1 |
| ShelfOcc | 22.87 | 19.97 |
| PseudoWorld | 24.86 | 23.75 |
| PseudoWorld's pseudo-labels alone | 22.9 | 22.0 |
| This run, epoch 10 (38 scenes) | 16.30 | 20.24 |

## Lessons

* Explain every phase of a recipe before a multi-day run.
* Self-training needs guards: teacher labels only where something checks them,
  and no class weights on them, or a rare class can take over.
* Measure the pseudo-labels against Occ3D on val scenes (built for measuring
  only, never trained on) before training on them, and compare that number
  with the published label-free labels.
* Keep the neural map off; a learned memory is the next thing to try.
