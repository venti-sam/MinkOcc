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
  the votes leave open: occupied in the LiDAR target but without a confident
  vote. Space no sensor saw gets no teacher label, and the teacher CE is not
  class-weighted. Both once went wrong together: the teacher's guesses in
  unseen space, weighted 7.7 for motorcycle against 0.014 for road, taught
  the student to fill unseen space with motorcycles, and the teacher copied
  the student (motorcycle IoU 13.6 at epoch 10, 0.2 from epoch 15).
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
  scaled. The weight grows without bound as `n_c` goes to 0, so classes under
  `loss.class_weights.min_count` (default 1 voxel per frame) get weight 0.
  Zero-label counts need this: the 2D segmenter almost never finds a trailer
  (0.005 voxels per frame), which without the floor took 16.96 of the 17
  total weight, about 1000 times every other class, while its few voxels are
  not trailers (`scripts/compare_targets_with_occ3d.py`).

## Image backbone

`model.image.backbone: timm` takes any [timm](https://github.com/huggingface/pytorch-image-models)
model, named by `model.image.name`. The default is the DINOv3 ViT-B/16
(`vit_base_patch16_dinov3.lvd1689m`, 86M parameters, self-supervised on 1.7
billion web images). `backbone: resnet` is the paper's ImageNet ResNet-50
(`configs/ablations/resnet50.yaml`).

Why DINOv3. The camera branch is where the classes come from, and DINOv3
has the best dense features of the current general-purpose backbones:

* With a linear probe on frozen features (DINOv3 paper, tables 14 and 15,
  ADE20k mIoU): ViT-S 47.0, ViT-B 51.8, ViT-L 54.9. Its distilled ConvNeXts
  are weaker for their size: Tiny 42.7, Small 44.8, Base 46.3.
* Inside an occupancy model (SparseOcc on nuScenes, RayIoU, from the
  backbone comparison in arXiv 2609.04348): DINOv3 ViT-S 36.7, ViT-B 38.8,
  ViT-L 41.0, against DINOv2 35.9 / 37.1 / 39.0 and ImageNet-22k Swin-B 37.6.
  That table has no ResNet-50 row.
* It is self-supervised, so the "no human labels" claim also covers the
  image features. The ResNet-50 was trained on ImageNet labels.

None of this was measured in this code: `ablations/resnet50.yaml` is the
comparison to run.

A hierarchical network (ConvNeXt, Swin) gives its four stages. A plain ViT
has one resolution, so four blocks spread over its depth (3, 6, 9 and 12 of
ViT-B) are resampled to strides 4 to 32, shallow blocks to the fine levels
as in DPT, with the widths of ViTDet's simple feature pyramid; the FPN
follows as before. The ViT must have patch size 16 (the DINOv3 ViTs do; the
DINOv2 ones are patch 14 and are refused).

| Key | Effect |
|:--|:--|
| `model.image.name` | `vit_small_patch16_dinov3.lvd1689m` (22M) costs what the ResNet-50 does. `vit_large_patch16_dinov3.lvd1689m` (300M) was measured frozen only: 433 ms per step |
| `model.image.frozen` | the pretrained weights stay fixed; the pyramid and FPN still train. A third faster and 1.7 GiB less |
| `train.backbone_lr_mult`, `train.layer_decay` | learning rate of the pretrained weights relative to `train.lr`: the top ViT block at 0.5, each block below at 0.7 x the one above (see "Training on one 16 GB GPU"); a ResNet at 1.0 throughout, as in the paper |
| `model.image.pretrained` | `default` downloads the published weights once (343 MB for ViT-B, from the timm repository on Hugging Face); a checkpoint path; `''` for random weights |

The weights are under the DINOv3 License, a licence of Meta's own: free to
use and modify, redistribution under the same terms, no military or weapons
use. Read it before any use beyond research. DINOv2 is Apache-2.0 but patch
14.

Cost on an RTX 5080 is in the README table. Without mixed precision the
ViT-B makes a training step 2.2 times slower, so `train.amp` is on by
default. On two real scenes its losses followed the full-precision run and
stayed finite; a full run has not confirmed it.

**Memory at the start of training.** Before the decoder's occupancy
classifiers have learned, the sign of their logits is a coin toss, and every
voxel that passes grows children at the next level. With one random
initialisation the decoder kept about twice the scene's voxels in the first
steps, and with another enough to run a 16 GB GPU out of memory at step 0.
`model.decoder.max_train_voxels` (120,000 per frame at full resolution, a
quarter of that per level up) bounds it: the target voxels stay, then the
highest logits. After 80 steps on the two scenes the model kept 80-96
thousand, so the limit only cuts such a start, and inference is not limited.
Starting the classifiers at "empty" instead (the focal-loss prior) does not
work here: Adam moves a bias by about the learning rate per step, so the
classifiers stay stuck. After 40 steps the occupancy loss was four times
that of the default start, and the teacher phase ran out of memory.

## Training on one 16 GB GPU

What keeps a training step of `minkocc_zero` inside 16 GB (RTX 5080):

* mixed precision, in bfloat16 on cards that have it, so no loss scaling;
* the ViT blocks are recomputed in the backward pass instead of stored
  (`model.image.checkpointing`, on by default);
* at most 120,000 decoder voxels per frame in training (above);
* `minkocc-train` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  unless it is already set, so memory freed after one frame can hold a
  larger one instead of fragmenting.

On two real scenes a step of two frames peaked at 13.1 GB allocated, and the
desktop holds about 0.6 GB of the card, so less than 2 GB is left for a
frame with more voxels than those two had. A short run on the densest frames
shows the real peak before a long run.

Two frames per step is the paper's batch per GPU, but transformer recipes
use 16 to 64. `train.accumulate=n` adds up the gradients of `n` batches
before each optimizer step, at no memory cost. The schedule counts optimizer
steps, so `n` divides their number; the learning rate is not rescaled. Batch
norm still sees one batch at a time; in the sparse network it normalises
over all voxels of the batch, tens of thousands, not over two samples.

The optimizer follows the usual recipe for fine-tuning a ViT on a dense
task, after ViTDet's ViT-B settings (arXiv 2203.16527); the paper's own
optimizer is kept as an ablation:

| | Default | `ablations/paper_optimizer.yaml` (the paper) |
|:--|:--|:--|
| Optimizer | AdamW, weight decay 0.05, none on biases, norms and the ViT's tokens | Adam, no weight decay |
| ViT learning rate | top block 0.5 x lr, each block below 0.7 x the one above it (the first about 0.01 x lr) | 0.1 x lr for every block |
| Drop path in the ViT | 0.1 | 0 |
| Warm-up | 1000 steps from 0.1 x lr | 200 steps |
| Precision, gradient clipping | bfloat16, norm clipped at 5 | the same |

ViTDet uses weight decay 0.1; here it is 0.05 because the sparse network
shares the optimizer. Early ViT blocks hold generic features and barely
move; the top ones adapt to the task. Not compared here yet. The keys are
`train.optimizer`, `train.weight_decay`, `train.backbone_lr_mult`,
`train.layer_decay`, `model.image.drop_path` and `train.warmup_iters`. A
ResNet backbone has no blocks to decay over: its configs set
`train.layer_decay: 1.0` and `model.image.drop_path: 0.0`.

One cosine runs over all phases. A checkpoint from the middle of the
schedule, such as the end of phase 1 at epoch 12, when the rate is still 65%
of its peak, understates what the finished schedule reaches.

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

Cost on an RTX 5080 (`scripts/benchmark.py`, batch 2): about 485 ms per
training step against 380 ms with the per-point fusion, +2 GiB, and +11 ms
per inference frame. `model.fusion.type: point` with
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
all of them. The cost is about +45 ms and +0.9 GiB per batch-2 training step
and 10 ms per inference frame.

## Keep-or-drop decisions of the decoder

Each decoder level classifies its voxels and keeps those above a threshold;
the children of a kept voxel are the next level's candidates, so a voxel
dropped at a coarse level takes everything inside it along. Measured on 60
validation frames with one sweep: an occupied parent has about half of its 8
children occupied at every level (51%, 45%, 42%), so most of the geometry is
carved below the 3.2 m level. The LiDAR points fall in 20% of the occupied
voxels; 43% have none within 0.4 m, 77% of those are ground, with a median
range of 28 m (32 beams leave metres between rings out there). Until now only
the 3.2 m level and the class head saw the cameras; the finer decisions used
LiDAR features and the parent's summary. Three switches, all off by default
and all label-free:

| Switch | What it does |
|:--|:--|
| `model.depth_cue.strides` | adds the depth head's reading of each voxel to its features before its classifier: the probability that the surface seen at its pixel lies inside it, in front of it (hidden, no evidence) or behind it (the ray passes through: free), mean and maximum over the cameras that see it, and how many do. Two lookups in the cumulative depth map per voxel and camera, 25 MB for the map; a zero-initialised MLP. `[4, 2, 1]` covers 1.6, 0.8 and 0.4 m |
| `model.decoder.keep_recall` | per intermediate level (3.2, 1.6, 0.8 m): the share of target-occupied voxels it must keep. Training follows, as a running average, the logit below which only the remaining share of those voxels fall; the level keeps voxels above it, never above logit 0. It is a buffer in the checkpoint, so inference cuts where training did, and training prunes the extra candidates by the same rule. The occupancy loss cannot learn this: it puts the cut at p = 0.5, as if a dropped and a kept voxel cost the same, and a differentiable cut gives no loss to a voxel that creates no children. The final 0.4 m level stays at p = 0.5. `model.decoder.max_train_voxels` still bounds memory. The recalls compound: 0.995 x 0.99 x 0.98 is 97% of the occupied voxels reached |
| `model.depth.from_targets` | the depth head also learns from the nearest occupied voxel of the accumulated LiDAR target along each pixel, where the keyframe's returns leave the cell empty; the keyframe's returns win. A voxel centre is up to 0.35 m from its surface, under the 0.5 m depth bin. Moving objects the target leaves out may give the background's depth behind them. Training frames with a LiDAR target only |

`model.fusion.decoder_strides=[8, 4]` adds full camera attention at 1.6 m
(training caps that level at 7,500 voxels per frame). The depth cue is the
cheap way to give the 0.8 and 0.4 m levels image evidence: attention there
would need tens of thousands of voxels per frame. At 28 m a 0.4 m voxel is
about 8 pixels wide, two cells of the finest image features, so 0.4 m is at
the images' resolution limit and 0.8 m is comfortable.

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

**What is trained and what is not.** AME-2's mapping has a trained half and
a fixed half, and so does this one.

| Part | AME-2 | Here |
|:--|:--|:--|
| Per-frame network, trained by backpropagation | a small CNN giving a height and a log-variance per cell (the released lidar model has about 35 thousand parameters) | MinkOcc itself, with the confidence head as the variance |
| Trained against | exact terrain heights ray-traced from the simulator's meshes, then frozen | the zero-label targets, which are built from the whole scene |
| Fusion over time | fixed rule, no weights, no gradients | the same rule |
| Trained on the fused map | the walking policy, with the map randomised (drift, corrupted cells, some clean maps) | nothing |

So the network is trained to say, from one frame, what the whole scene
shows and how sure it is, as AME-2's is; only the fusion has no gradient,
as in AME-2. Two things differ. The targets are pseudo-labels and not ground
truth, so the confidence can be sure of a wrong vote. And nothing learns
from the fused map, so the map can only choose between answers that single
frames gave. Feeding the map back to the network as an input, trained
against the same targets with AME-2's map randomisation, would be the
counterpart of its policy training and is not built.

The paper is the source for how AME-2's network is trained (a beta-NLL loss,
Sec. V-B). Its public code ([ame2_minimal](https://github.com/leggedrobotics/ame2_minimal),
GPL-3.0, nothing copied from it) ships the frozen model, the fusion and the
policy training; the mapping network's training code was not released as of
December 2026. `valid_ratio` follows the paper (1.5); that code uses 1.25.

What a frame observes:

| Voxel | Observation | Variance |
|:--|:--|:--|
| kept by the network | its class (or free) | `1 - P(class is right)` (see "Which variance" below) |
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

**Which variance.** `eval.neural_map.variance_from` lists where a kept
voxel's variance comes from: `confidence` (`1 - ` the confidence head; the
class probability if the model has none) or `class_prob` (`1 - ` the highest
class probability, untrained for this, as AME-2's released model gets its
variance from its own output probabilities). Evaluation fuses once per entry
on the same predictions, so one run answers whether the confidence head is
worth having. The first entry is the main result (`val/map/...`); each other
one is printed as a summary and logged as `val/map_<entry>/...`.
`minkocc_zero` lists both, at 9 ms per frame more.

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
   visible in it. Visibility is tested against the LiDAR range image, a
   camera z-buffer and the accumulated points rendered as surfels
   (`docs/data.md`).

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
| occupied voxels without a vote (phase 2) | EMA teacher | teacher 3D CE, unweighted |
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
| Does the DINOv3 ViT-B beat the paper's ResNet-50? | `configs/ablations/resnet50.yaml` |
| Fine-tune the image backbone or freeze it? | `model.image.frozen=true` |
| Does the usual ViT fine-tuning recipe beat the paper's optimizer? | `configs/ablations/paper_optimizer.yaml` |
| Does a larger effective batch help? | `train.accumulate=4` |
| Does attention among voxels help? | `configs/ablations/sparse_conv.yaml` |
| Do the fine keep-or-drop decisions need image evidence? | `configs/ablations/depth_cue.yaml`, `camera_s4.yaml`; all of this section together: `fine_decisions.yaml` |
| Do recall-based keep thresholds beat p = 0.5? | `configs/ablations/keep_recall.yaml` |
| Does depth supervision from the accumulated target help? | `configs/ablations/target_depth.yaml` |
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
| pseudo-label prompts | `classes.prompts`: all Occ3D classes + sky |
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
ResNet-50 at the full learning rate, Adam without weight decay, per-point fusion, no depth head, no
attention among voxels, no confidence head, no mixed precision. To separate
the effect of the training fixes from the effect of the
new architecture, run the reference protocol with the paper's architecture
too:

```bash
minkocc-train configs/labelled/semi10.yaml model.fusion.type=point model.depth.enabled=false \
    model.bottleneck.type=none model.window_attention.strides=[] model.confidence=false \
    model.image.backbone=resnet model.image.drop_path=0 train.backbone_lr_mult=1.0 \
    train.layer_decay=1.0 train.optimizer=adam train.weight_decay=0 train.warmup_iters=200 \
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

## Tracking

A long run is started from the host, in the container, in a tmux session that
outlives the shell:

```bash
docker/train.sh configs/minkocc_zero.yaml [key=value ...]
docker/tensorboard.sh        # charts at http://localhost:6006
```

`docker/train.sh` resumes from `<work_dir>/latest.pth` when there is one, so
running it again after a crash or a reboot continues the run. Each run writes
to `train.work_dir`:

| File | What |
|:--|:--|
| `config.yaml` | the resolved config |
| `train.log`, `work_dirs/console/<session>.log` | the console |
| `log.jsonl` | every logged number, one record per line |
| `tensorboard/` | the same numbers, the pictures and the config (`train.tracking.tensorboard`) |
| `wandb/` | the Weights & Biases run (`train.tracking.wandb_project`) |
| `latest.pth`, `epoch_<n>.pth`, `best.pth` | checkpoints; `best.pth` has the best `train.best_metric` of the periodic evaluations |

What is logged (`minkocc/engine/tracking.py`):

* **Every `train.log_interval` steps** (`train/`): each loss term, the
  learning rate, the gradient norm before clipping, decoder voxels per frame,
  seconds per step and per step spent waiting for data, frames per second,
  hours left, and peak GPU memory.
* **Each evaluation** (`val/`): mIoU, geometry IoU, RayIoU, per-class IoU and
  RayIoU, the neural map's scores (`val/map/`), the time it took, and a table
  of per-class scores. Evaluations before the last score every
  `train.eval_scene_stride`-th val scene (4: 38 of 150 scenes, about 40
  minutes instead of 2.5 hours); the last scores the whole split.
  `val/scene_stride` tells them apart. `best.pth` and `best/` in the W&B
  summary hold the best mIoU among the evaluations on the same scenes.
* **Pictures**: a bird's-eye view (the highest occupied voxel of each column,
  darker when lower, ego vehicle in the middle, front up) next to the front
  camera. At each evaluation:
  * `train.tracking.preview_frames` fixed val frames: Occ3D against the
    prediction. Predictions outside Occ3D's camera mask (inside buildings,
    behind walls), which Occ3D does not score, are faded.
  * `train.tracking.preview_train_frames` fixed training frames: Occ3D, the
    pseudo-label target the model trains on, and the prediction, to tell label
    errors from model errors. Occ3D is read for the picture only. The model
    has trained on these frames, so they show how well it fits its targets.

  Every `train.tracking.preview_interval` steps a training frame from the
  current batch: its target against the prediction. A legend is logged at the
  start.
* **The run**: git commit, branch and uncommitted changes, config file, target
  folder, a hash of the class counts, GPU, parameter count, class weights.

**Weights & Biases.** `minkocc_zero.yaml` logs to the W&B project `minkocc`.
Log in once in the container (`docker exec -it <container> wandb login`); the
key is kept in the cache volume (`$NETRC`), so it survives a rebuild, and
`docker/start.sh` also passes `WANDB_API_KEY` through from the host. Without a
login, runs are kept offline in `<work_dir>/wandb` and uploaded later with
`wandb sync <work_dir>/wandb/offline-run-*`. Runs are grouped by config file;
the full config is the run's W&B config, so runs can be compared and filtered
by any setting. A resumed run continues the same W&B run; a new run in the same
`work_dir` starts a new one.

Tuning uses the val split, as published work does, so val numbers that guided
a choice are optimistic.

## What has not been verified

* No training run on real nuScenes data. There is no accuracy number for
  this code, zero-label or otherwise, and the paper's numbers have not been
  reproduced with it.
* Whether the DINOv3 backbone gives better occupancy than the ResNet-50 in
  this model. The evidence is from other models; here only its cost and
  memory are measured, with random weights.
* Whether the transformer bottleneck and window attention train better than
  the sparse-convolutional decoder. The tests show that they start as the
  identity, that attention reaches where it should and that gradients flow;
  the benchmark shows the cost and that the decoder can now reach every
  voxel. Neither shows accuracy.
* Whether the neural map improves the scores on real scenes, and whether the
  confidence head is calibrated enough to serve as a variance (evaluation
  of `minkocc_zero` compares it with the class probability). Its constants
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
