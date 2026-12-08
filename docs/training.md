# Training settings

MinkOcc-Zero's main configuration is `configs/minkocc_zero.yaml`: no human
labels. The sections below describe each part; "Zero-label training" lists
what supervises it, "Ablations" what to switch off to measure a part, and
"Configs versus the paper" the label-using reference configs.

## Schedule

Training is split into phases (`train.phases`). Each phase is active until
`until_epoch` and sets:

| Key | Effect |
|:--|:--|
| `sampler` | `labelled` (labelled frames only), `all` (every frame), `mixed` (`labelled_per_batch` labelled frames in every batch) |
| `occ3d` | labelled frames get Occ3D BCE + 3D CE |
| `lidar` | frames without Occ3D supervision get BCE on LiDAR-accumulation targets |
| `lidar_semantics` | those frames also get 3D CE on the classes voted into their LiDAR targets (zero-label) |
| `render` | 2D rendering loss against pseudo-labels |
| `teacher` | unlabelled frames get 3D CE on confident EMA-teacher predictions |

An epoch is always `len(train set) // (batch_size * world_size)` steps,
whatever the sampler, so epochs mean the same thing in every phase. The LR
schedule (linear warm-up, then cosine) runs over all phases.

## Losses

* **BCE**: on every decoder level. A coarse voxel is positive if it contains
  an occupied voxel. It is ignored if it is not positive but contains an
  unknown voxel. Unknown voxels never count as free (gap #10).
* **3D CE**: class-weighted, averaged over the samples that have targets. The
  first release divided by the whole batch, so unlabelled samples halved it
  (gap #9).
* **Voted 3D CE** (`loss.voted_ce_weight`, phases with `lidar_semantics`): the
  same CE on the classes voted from 2D pseudo-labels into the LiDAR targets.
  It is logged apart (`ce3d_voted`) and weighted lower than Occ3D CE, since
  the votes are noisier. With a teacher, the teacher only labels the voxels
  the votes leave open.
* **Confidence** (`loss.confidence_weight`, when `model.confidence`): BCE
  between the confidence head and "the predicted class equals the target",
  on voxels that have a class target. The class logits are detached, so it
  only trains the confidence head. See "Neural map" below.
* **Depth** (`loss.depth_weight`, every phase when `model.depth.enabled`):
  CE over depth bins between the depth head and the keyframe LiDAR projected
  into each camera (the nearest return per 8x8-pixel cell). See "Depth"
  below.
* **Rendering**: rays are sampled per camera (`render.rays_per_view`) at the
  label resolution. Voxel opacity is `sigmoid(occ) * (1 - p_free)`, composited
  with step-size-corrected alpha. Two terms:
  * Semantic: negative log of the rendered class distribution, normalised by
    coverage and weighted by pixel confidence.
  * Coverage (`render.opacity_weight`): labelled surfaces should be opaque,
    sky should be clear.

  Losses are confidence-weighted means over pixels (gap #15). The rendering
  has no depth term: geometry comes from the BCE.
* **Class weights**: effective number of samples (Cui et al. 2019),
  `(1 - beta) / (1 - beta^n_c)`, from labelled frames only. With raw voxel
  counts (millions per class) every class saturates for the paper's
  beta = 0.9 and the weights come out uniform. So `n_c` is the mean number of
  voxels per frame and beta = 0.999. The paper does not say how `n_c` was
  scaled.

## Camera-LiDAR fusion

`model.fusion.type: deformable` (default) replaces the paper's per-point
sampling with deformable cross-attention (`minkocc/models/fusion.py`, after
Deformable DETR and BEVFormer). Each sparse voxel is a query. In every camera
that sees it, it samples `points` locations per head around its projection on
each FPN level, with offsets and weights predicted from the query. The query
holds the voxel's features, its position and its depth in that camera. The
results are averaged over the cameras that see the voxel. It is pure PyTorch
(`grid_sample`), and the transformer layers start as the identity (zero-init
residuals), so training starts from the LiDAR-only network.

It runs at three places:

| Where | Why |
|:--|:--|
| input voxels (reference: mean of the voxel's points) | the paper's fusion site, but each voxel looks around its projection instead of at one pixel per point |
| decoder levels in `fusion.decoder_strides` (default 8), before the occupancy classifier | voxels the decoder completed have no LiDAR point, so per-point fusion never shows them the images; here the images can confirm or reject them before pruning |
| final voxels (`fusion.final`) | image context concatenated into the semantic head, where class evidence matters most |

The per-point fusion averaged every camera that projects a point. A voxel
behind a parked car projects onto the car and picks up "car" features. The
depth head fixes this (`fusion.depth_aware`). For each voxel and camera it
reads the predicted depth distribution at the projection and computes
`p_surface`, the probability that the visible surface lies inside the voxel,
and `p_front`, the probability that it lies in front of the voxel. Each
camera's sample is added a second time, weighted by `p_surface`, and both
probabilities are features. The network can then ignore occluded views and
use "a camera sees a surface here" as a geometry cue.

Cost on an RTX 5080 (`scripts/benchmark.py`, batch 2, fp32): about 420-435 ms
per training step against 315 ms with the per-point fusion, +2 GiB, and
+13 ms per inference frame. `model.fusion.type: point` with
`model.depth.enabled: false` restores the paper's fusion
(`configs/ablations/point_fusion.yaml`).

## Attention among voxels

A single LiDAR keyframe is sparse, which is why the decoder is generative:
transposed sparse convolutions grow new voxels and a classifier per level
prunes them. That has two limits. A sparse convolution only mixes a voxel
with its 3 x 3 x 3 neighbours, so the hidden side of a car is decided from a
few voxels. And voxels only grow next to existing ones, so a region no LiDAR
return reached is never even proposed. `minkocc/models/voxel_transformer.py`
adds attention at two decoder levels; the sparse convolutions stay, because
they are what keeps the cost proportional to the occupied space at the fine
levels (a dense transformer on 200 x 200 x 16 voxels is not affordable).

| Where | What | Why |
|:--|:--|:--|
| `model.bottleneck` (stride 8) | Every cell of the grid at that stride becomes a token (25 x 25 x 2 = 1250), cells no voxel reached starting from a learned mask token. `layers` transformer layers of global self-attention and deformable camera cross-attention. The level's occupancy classifier then scores every cell. | Scene-wide context, and occupancy can be proposed anywhere, with the cameras confirming or rejecting each proposal before pruning. |
| `model.window_attention` (stride 4) | Self-attention among the voxels of each 8 x 8 x 4 window, every second block shifted by half a window (as in Swin). | Longer range than a convolution at a level with too many voxels for global attention. |

Every attention branch is a zero-initialised residual and empty cells start
with an occupancy offset of `empty_logit` = -2, so an untrained model computes
the same function as the sparse-convolutional network and attention is
learned on top (tested: `test_voxel_transformer`). The one exception: the
bottleneck drops the voxels the decoder grew outside the grid.

On the benchmark scene the sparse-convolutional decoder can reach 73% of the
occupied voxels even with perfect pruning; with the bottleneck it reaches
all of them. The cost is about +60 ms and +1.2 GiB per batch-2 training step
and a few ms per inference frame.

## Confidence and the neural map

The network is single-frame and has no memory. Following the neural map of
AME-2 (arXiv 2601.08485, Sec. V), memory is a map outside the network, and
the network only has to say how sure it is.

* **Confidence head** (`model.confidence`): a logit per voxel for "the
  predicted class is right". `1 - sigmoid` of it is the variance of that
  voxel's observation.
* **Neural map** (`minkocc/neural_map.py`, `eval.neural_map`): a
  world-aligned array of (label, variance), 288 x 288 x 24 cells, that
  follows the vehicle in whole cells. Each frame is fused into it by
  probabilistic winner-take-all (AME-2 eqs. 6-8): with stored variance `P`
  and observed variance `R`, `R_eff = max(R, tau_min * P)`; the observation
  is ignored unless `R_eff < valid_ratio * P` or `R_eff < valid_abs_var`;
  otherwise it replaces the stored cell with probability
  `(1 / R_eff) / (1 / R_eff + 1 / P)`. Nothing is averaged, so classes do
  not blur into their neighbours.

What a frame observes:

| Voxel | Observation | Variance |
|:--|:--|:--|
| kept by the network | its class (or free) | `1 - P(class is right)` |
| crossed by a LiDAR ray of the frame, not called occupied, no return inside | free | `free_var` (0.2) |
| anything else | nothing | |

Differences from AME-2, all deliberate: a cell holding nothing always takes
an observation (a 2 Hz keyframe sees a voxel far fewer times than a 50 Hz
depth camera sees a cell); free space is observed explicitly; variance
grows with time (`movable_growth`, `free_growth`), and movable classes and
free space are forgotten when it reaches `init_var`, while static classes
are kept; and the fused prediction of a frame is that frame's own prediction
wherever it won, with the stored map only filling the rest, so the frame is
not resampled through the map.

The output has three states: a class, free, or unknown. Occ3D has no third
state, so unknown is scored as free, and the share of unknown voxels is
reported.

Evaluation with the map processes each scene's frames in time order and
starts afresh per scene (with several GPUs, whole scenes per process). The
cost is 9 ms per frame. `eval.neural_map.stochastic=false` makes the lower
variance always win.

## Depth

LiDAR gives depth for free wherever it hits something the camera sees. It is
used in three ways:

1. **Supervision.** A depth head on FPN level 1 (stride 8) predicts a
   distribution over 120 bins (1-61 m, 0.5 m). Its target is the nearest
   keyframe LiDAR return in each cell, projected through the same
   `img_from_grid` as the fusion, so the image augmentation is already
   applied. Returns beyond the 40 m grid still supervise it. Other sweeps are
   left out (moving objects would smear) and so are ego returns. This trains
   the image encoder on geometry in every frame, labelled or not.
2. **Occlusion-aware fusion.** The predicted depth weights the cameras in
   the attention (above). At test time no LiDAR is needed for this, because
   the depth comes from the image.
3. **Visibility when lifting labels.** When 2D pseudo-labels are voted into
   3D (zero-label targets), a camera votes for a point only if the point is
   visible in it. Visibility is tested against the LiDAR range image and a
   camera z-buffer (`docs/data.md`).

Depth from LiDAR is sparse. On the synthetic 32-beam benchmark scene, 25-55%
of the stride-8 cells get a return; sky and the gaps between beams get none,
and the loss ignores those cells. The LiDAR also sits higher than the
cameras, so some of its returns are hidden from the camera. Taking the
nearest return per cell (as BEVDepth does) limits that.

## Zero-label training

`minkocc_zero.yaml` uses no human labels. The 2D pseudo-labels come from
open-vocabulary detectors, and the geometry from the sensors.

| Signal | Source | Loss |
|:--|:--|:--|
| occupied / free / unknown | LiDAR accumulation; moving objects from 2D labels, parked ones accumulated, space behind movers and ghost voxels unknown | BCE |
| voxel classes | 2D pseudo-labels voted over all views of the scene | voted 3D CE |
| image classes | 2D pseudo-labels | rendering |
| depth | projected LiDAR | depth CE |
| remaining voxels (phase 2) | EMA teacher | teacher 3D CE |
| class confidence | whether the predicted class matched the target | confidence BCE |

Class weights come from the voted targets. Occ3D is read only by evaluation.
The limit is the 2D segmenter: a class it cannot find in images (for example
`others`, or `other_flat`) gets no votes and no rendering signal. Check the
class histogram that `build_lidar_targets.py` prints.

Static and moving things are treated differently on purpose. Static
structure is densified over the whole scene, so the target shows surfaces a
single keyframe misses. A moving object only has the points of its own
keyframe, which see one side of it: its far side is not in the target, and
the voxels behind its returns are unknown (`--mover-shadow`), so the loss
never says they are free. Completing a moving object is therefore left to
the network's prior from parked objects, which the target builder recognises
(re-observed by other keyframes and never seen through) and accumulates like
static structure.

## Ablations

Each row changes one thing from `minkocc_zero.yaml`:

| Question | Run |
|:--|:--|
| Does attention among voxels help? | `configs/ablations/sparse_conv.yaml` |
| Does the deformable fusion and depth head beat per-point fusion? | `configs/ablations/point_fusion.yaml` |
| Do more input sweeps help, or smear movers? | `configs/ablations/sweeps5.yaml` |
| Does self-training help? | `configs/ablations/no_self_training.yaml` |
| Does fusing over time help? | no training: `minkocc-eval` prints single-frame and fused scores |
| Stochastic or deterministic fusion? | `minkocc-eval ... eval.neural_map.stochastic=false` |
| Do mover shadows and parked objects help? | rebuild the targets with `--mover-shadow 0 --parked-min-support 0` into another `data.lidar_target_dir` |
| How far is zero-label from labels? | `configs/labelled/semi10.yaml`, `configs/labelled/full.yaml` |

## Configs versus the paper

The paper specifies these settings:

* Adam, lr 1e-4, cosine schedule, 30 epochs, batch size 2.
* Stage 1: 10% of scenes, 0.5 * 3D CE + 1 * BCE.
* Stage 2: 3D CE off; 0.5 * 2D CE (confidence weighted, highest-confidence
  mask wins) + 1 * BCE on LiDAR-accumulated targets.
* Effective-number class weights with beta = 0.9.
* SE modules.
* Results: semi-supervised 10% mIoU 33.43 / RayIoU 24.60; fully supervised
  44.85 / 40.90.

`labelled/semi10_paper.yaml` follows the paper where it is specified. It
fills in what is missing:

| Not in the paper | Choice |
|:--|:--|
| epochs per stage | 10 supervised + 20 weak |
| which 10% | random scenes, seed 0, saved split |
| LiDAR accumulation | whole-scene keyframes, box-compensated dynamics, ray-cast free space |
| pseudo-label prompts | all Occ3D classes + sky |
| render resolution | 1/4 (225x400), 4096 rays per camera and step |
| class-weight counts | mean voxels per frame, beta 0.999 (see above) |

`labelled/semi10.yaml` is the semi-supervised reference (guideline: fix gaps 1-5,
then build 6, 7, 9 and 10, and re-run the 10% baseline before any
architecture change). It differs from the paper protocol:

* **6 warm-up epochs on labelled frames**, not 10 (gap #8).
* **Labelled frames stay in every batch** after warm-up (`mixed`, 1 + 1), with
  Occ3D BCE + 3D CE, instead of dropping 3D CE entirely (gap #9).
* Unlabelled frames get LiDAR-accumulation BCE and the rendering loss
  (gaps #6, #15).

`labelled/semi10_teacher.yaml` adds mean-teacher pseudo-labels (gap #13):
momentum 0.999, threshold 0.7, non-free classes only.

`labelled/semi10.yaml` and the configs built on it use the full model (the
base defaults). `labelled/semi10_paper.yaml` keeps the paper's architecture:
per-point fusion, no depth head, no attention among voxels, no confidence
head. To separate the effect of the training fixes from the effect of the
new architecture, run the reference protocol with the paper's architecture
too:

```bash
minkocc-train configs/labelled/semi10.yaml model.fusion.type=point model.depth.enabled=false \
    model.bottleneck.type=none model.window_attention.strides=[] model.confidence=false \
    train.work_dir=work_dirs/minkocc_semi10_paper_arch
```

The original release used AdamW with weight decay 1e-2, 50 epochs, warm-up
ratio 0.9 and no split file. The new configs follow the paper instead.

## Evaluation

* **mIoU**: Occ3D protocol. Voxels outside `mask_camera` are dropped from
  both prediction and ground truth, and the 17 non-free classes are
  averaged. The first release set ground truth to free outside the mask but
  kept predictions there.
* **RayIoU**: SparseOcc protocol, with the first release's CUDA traversal
  ported to PyTorch. `eval.rayiou_legacy_gt_camera_mask=true` reproduces the
  first release's variant, which masks ground truth only, for comparison with
  its numbers.
* **Fused scores** (`eval.neural_map.enabled`): the same two metrics on the
  same frames, for the predictions fused over each scene by the neural map,
  printed after the single-frame table with the difference. The first frames
  of a scene have little to fuse, so the gain is an average over the scene.

## What has not been verified

* No training run on real nuScenes data. There is no accuracy number for
  this code, zero-label or otherwise, and the paper's numbers have not been
  reproduced with it.
* Whether the transformer bottleneck and window attention train better than
  the sparse-convolutional decoder. The tests show that they start as the
  identity, that attention reaches where it should and that gradients flow;
  the benchmark shows the cost and that the decoder can now reach every
  voxel. Neither shows accuracy.
* Whether the neural map improves the scores on real scenes, and whether the
  confidence head is calibrated enough to serve as a variance. Its constants
  are AME-2's or guesses (`free_var`, the growth rates), all untuned. The
  tests cover the fusion rule, world alignment under rotation, scrolling,
  forgetting and the scene-ordered evaluation on synthetic frames.
* Mover shadows and the parked-object test on real scans (`--mover-shadow`,
  `--parked-min-support`): tested on synthetic scenes only. The share of
  parked points that the builder prints is the first thing to check.
* Real-data alignment: run `scripts/sanity_check.py`. The same checks pass on
  synthetic data in the tests.
* Whether the deformable fusion and depth head beat the per-point fusion on
  real data. The tests show that the attention samples the right pixels, that
  occluded and blind cameras are handled and that gradients reach every part,
  but not that it trains better.
* The quality of zero-label targets on real scenes: vote thresholds, windows
  and the ghost rule are untuned, and the voting is only tested on a
  synthetic scene with perfect 2D labels.
* Pseudo-label generation and the info script need the Hugging Face models and
  nuscenes-devkit, neither of which the tests exercise. Their pure logic
  (prompt mapping, mask merging) is tested.
* LiDAR accumulation hyper-parameters (windows, margins) are untuned.
