# Status

What exists, where it is, and what tests it. First the parts that make up
MinkOcc-Zero, then the gap analysis of the first release that the rewrite
started from, then what is still open.

## MinkOcc-Zero

| Part | What | Code | Tests |
|:--|:--|:--|:--|
| Zero-label targets | 2D pseudo-labels voted into voxel classes over all views (range-image and z-buffer visibility, edge down-weighting); movable classes kept in their own frame instead of 3D boxes; ghost voxels made unknown | `label_lifting.py`, `lidar_accumulation.py`, `scripts/build_lidar_targets.py --dynamic semantic --semantics` | `test_label_lifting` |
| Parked objects | Movable-class points that other keyframes re-observe and never see through are accumulated like static structure | `label_lifting.parked_points` | `test_label_lifting::test_parked_points_are_found_without_boxes` |
| Mover shadows | Voxels behind a moving object's returns are unknown, not free | `lidar_accumulation.raycast_shadow`, `build_target` | `test_label_lifting::test_space_behind_a_mover_is_unknown_not_free` |
| Zero-label training | Empty split, voted 3D CE, class weights from voted targets, EMA teacher for the voxels the votes leave open | `configs/minkocc_zero.yaml`, `losses.py`, `targets.py` | `test_engine::test_zero_label_training` |
| Deformable camera fusion | Multi-camera, multi-scale deformable cross-attention at the input voxels, in the bottleneck and at the final voxels | `models/fusion.py`, `models/minkocc.py` | `test_fusion`, `test_model_smoke` |
| Depth head | Depth bins supervised by projected LiDAR; depth-aware attention | `models/fusion.py`, `data/dataset.lidar_depth_map`, `losses.depth_loss` | `test_fusion` |
| Transformer bottleneck | Every stride-8 cell a token; global self-attention and camera cross-attention; occupancy proposed for the whole grid | `models/voxel_transformer.DenseBottleneck`, `models/sparse_unet.py` | `test_voxel_transformer` |
| Window attention | Swin-style voxel self-attention at stride 4 | `models/voxel_transformer.WindowAttention` | `test_voxel_transformer` |
| Confidence head | Per-voxel P(class is right), trained against the targets | `models/minkocc.py`, `losses.confidence_loss` | `test_voxel_transformer::test_confidence_head_learns_whether_the_class_is_right` |
| Neural map | World-aligned (label, variance) map, AME-2 winner-take-all fusion, ageing of movable classes and free space, three states | `neural_map.py` | `test_neural_map` |
| Scene-ordered evaluation | Single-frame and fused scores side by side; whole scenes per process | `eval/evaluator.py` | `test_neural_map::test_evaluation_scores_the_fused_predictions` |
| Benchmark | Time and memory of a config on a synthetic full-size scene | `scripts/benchmark.py` | run by hand |

## Gap analysis of the first release

Each item of the gap analysis, what was done and where it is tested.
"Synthetic" tests use a nuScenes-like scene with exact, known geometry
(`tests/conftest.py`): real calibration conventions, an Occ3D-format label
grid, LiDAR in the LiDAR frame and images whose pixels encode their own
coordinates.

| # | Gap | Status | Code | Tests |
|:--|:--|:--|:--|:--|
| 1 | Renderer drops camera translation | Fixed. Rays come from explicit `cam_from_grid` 4x4 matrices. | `geometry.pixel_rays`, `rendering.py` | `test_rendering`, `test_alignment::test_rendered_labels_match_pseudo_labels` |
| 2 | Renderer frame mismatch (LiDAR range, `lidar2cam`, C@R) | Fixed. Points, voxels and cameras share the grid (ego) frame. | `data/dataset.py` | `test_alignment` |
| 3 | 3D flip flips input and target on different axes | Fixed. One flip matrix for points, labels, LiDAR targets and cameras. | `geometry.bev_flip_matrix`, `flip_grid` | `test_geometry`, `test_alignment` (flips on) |
| 4 | Crop offset and rotation never reach fusion | Fixed. Image augmentation is one matrix, used for the warp and folded into `img_from_grid`. | `geometry.image_aug_matrix`, `data/dataset.py` | `test_geometry`, `test_alignment::test_fusion_projection_samples_the_right_pixel` |
| 5 | Approximate LiDAR-to-Occ3D alignment | Fixed. Full `lidar2ego`, Occ3D indices, half-voxel centres. | `geometry.GridSpec` | `test_alignment::test_lidar_lands_in_occupied_voxels` |
| 6 | LiDAR-accumulation targets for unlabelled frames | Done. Static points plus box-compensated dynamic points, ego removal, ray-cast free space. | `lidar_accumulation.py`, `scripts/build_lidar_targets.py` | `test_lidar_accumulation` |
| 7 | Fixed random scene split on disk | Done. Seeded, scene level, saved, mismatches fail. | `data/splits.py`, `scripts/make_split.py` | `test_data_utils` |
| 8 | Warm start | Done. Training phases. | `config.PhaseConfig`, `engine/trainer.py` | `test_engine` |
| 9 | CE normalisation; labelled samples in each batch | Done. CE averaged over samples with targets; `mixed` sampler. | `losses.semantic_ce`, `data/sampler.py` | `test_targets_losses`, `test_data_utils` |
| 10 | Ignore unobserved voxels | Done. Unknown state, ignored by BCE and CE. | `targets.py` | `test_targets_losses` |
| 11 | 2D labels for all classes | Done. Prompts for every Occ3D class but "others", plus sky; Occ3D label space. | `data/pseudo_labels.py` | `test_pseudo_labels_and_configs` |
| 12 | Pseudo-label and accumulation scripts | Done. | `scripts/` | logic tested; model calls not run |
| 13 | Mean-teacher 3D pseudo-labels; ray-cast free space | Done. EMA teacher (`labelled/semi10_teacher.yaml`, `minkocc_zero.yaml`); free space in the LiDAR targets. | `models/teacher.py`, `lidar_accumulation.py` | `test_model_smoke`, `test_engine` |
| 14 | Effective-number class weights | Done. From the labelled split; see `docs/training.md` for beta. | `losses.py` | `test_targets_losses`, `test_engine` |
| 15 | Render probabilities at reduced resolution, opacity term, loss normalisation | Done. Coverage term, no depth term. | `losses.render_loss`, `rendering.py` | `test_rendering`, `test_model_smoke` |
| 16 | SE blocks and multi-sweep input as options | Done. `model.backbone.se_reduction`, `data.num_sweeps`. | `models/sparse_unet.py`, `data/dataset.py` | `test_model_smoke` (SE on) |
| 17 | Missing pseudo-labels; pre-downsampled cache | Done. Per-camera `has_sup2d`; 1/4-resolution cache and converter. | `data/supervision2d.py`, `scripts/downsample_pseudo_labels.py` | `test_data_utils` |
| 18 | Modern code base with tests | Done. mmdet3d fork removed. | `minkocc/` | `tests/` |
| 19 | Pick and record a training config | Done. | `configs/`, `docs/training.md`; each run saves `config.yaml` | `test_pseudo_labels_and_configs` |

Other bugs found and fixed along the way:

* **Evaluation masking.** mIoU now drops voxels outside the camera mask from
  prediction and ground truth alike (the old code masked ground truth only).
* **Fusion averaging.** Point-image fusion averaged over all six cameras,
  including cameras that cannot see the point. It now averages over the
  cameras that see it.
* **Weighted CE.** A sample whose voxels all had class weight 0 produced
  0/0 = NaN. Such samples are now skipped.
* **Config parsing.** YAML reads `1e-4` as a string. Float fields now accept
  it, and unknown config keys are errors.
* **Points at the grid boundary.** Point jitter ran after the crop to the
  grid, so points near the 5.4 m ceiling or the +-40 m edges left the grid
  and voxelization raised on the first real batch. The crop now runs last,
  with a 1 mm margin for float32 rounding on the GPU.
* **Mixed precision.** With `train.amp=true` the sparse convolution added
  bf16 products into a float32 buffer and crashed. GEMMs now run in the
  autocast dtype and sums accumulate in float32. Window attention had the
  same kind of bug and is tested under autocast too.
* **Free space behind moving objects.** With box-free dynamics, rays from
  other keyframes marked the far side of a moving object as free. It is now
  unknown (mover shadows, above).

## Still open

* **Any training run on real data.** Nothing above has an accuracy number.
  The order that makes sense: build the zero-label targets for a few scenes
  and compare them with Occ3D; train `minkocc_zero_mini.yaml` end to end;
  then `minkocc_zero.yaml` and the ablations in `docs/training.md`.
* **Tuning.** The target builder's thresholds (votes, windows, ghost rule,
  mover shadow, parked test) and the neural map's constants are defaults.
* **A ground-height output.** AME-2's map is an elevation map; a per-column
  ground height with a variance would be the direct counterpart and is not
  implemented.
* **The label-using references** (`configs/labelled/`) have not been re-run
  either; the paper's 10% number is the comparison point for zero-label.
* **Speed of the default sparse backend.** On an RTX 5080 with a synthetic
  full-size scene and the DINOv3 ViT-B/16: 486 ms per batch-2 training step
  with mixed precision (352 ms with the ResNet-50) and about 119 ms per
  inference frame, mostly in the sparse network.
  An spconv or MinkowskiEngine adapter can be plugged in through
  `minkocc.sparse.register_backend`.
