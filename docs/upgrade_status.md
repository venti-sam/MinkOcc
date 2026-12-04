# Gap analysis: status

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
| 13 | Mean-teacher 3D pseudo-labels; ray-cast free space | Done. EMA teacher (`minkocc_semi10_teacher.yaml`); free space in the LiDAR targets. | `models/teacher.py`, `lidar_accumulation.py` | `test_model_smoke`, `test_engine` |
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
  autocast dtype and sums accumulate in float32.

Beyond the gap analysis:

| Addition | What | Code | Tests |
|:--|:--|:--|:--|
| Zero-label targets | 2D pseudo-labels voted into voxel classes over all views (range-image and z-buffer visibility, edge down-weighting); movable classes kept in their own frame instead of 3D boxes; ghost voxels made unknown | `label_lifting.py`, `lidar_accumulation.py`, `scripts/build_lidar_targets.py --dynamic semantic --semantics` | `test_label_lifting` |
| Zero-label training | Empty split, voted 3D CE, class weights from voted targets | `configs/minkocc_zero.yaml`, `losses.py`, `targets.py` | `test_engine::test_zero_label_training` |
| Deformable camera fusion | Multi-camera, multi-scale deformable cross-attention at the input voxels, a decoder level and the final voxels | `models/fusion.py`, `models/minkocc.py` | `test_fusion`, `test_model_smoke` |
| Depth head | Depth bins supervised by projected LiDAR; depth-aware attention | `models/fusion.py`, `data/dataset.lidar_depth_map`, `losses.depth_loss` | `test_fusion` |

Still open:

* Re-running the 10% baseline on nuScenes. It needs data and GPUs. The
  guideline asks for it before any architecture change, so run it with
  `model.fusion.type=point model.depth.enabled=false` too (see
  `docs/training.md`), to keep the protocol fixes and the new fusion apart.
* Speed of the default sparse backend. On an RTX 5080 with synthetic
  full-size inputs: 280-345 ms per batch-2 training step in fp32 (the lower
  figure with the paper's per-point fusion), about 95 ms per inference frame,
  mostly in the sparse network. An spconv or MinkowskiEngine adapter can be
  plugged in through `minkocc.sparse.register_backend`.
