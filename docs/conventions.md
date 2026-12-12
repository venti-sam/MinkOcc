# Frames and conventions

## Transforms

Every pose or projection is a 4x4 matrix acting on column vectors and named
`dst_from_src`: `p_dst = dst_from_src @ p_src`. Chains read right to left.
There are no row-vector or transposed layouts anywhere. The first release
stored `lidar2cam` transposed and read its translation from the wrong place
(gap #1).

| Frame | Axes | Notes |
|:--|:--|:--|
| lidar | nuScenes LiDAR: x right, y forward, z up | raw `.pcd.bin` points |
| ego | x forward, y left, z up | Occ3D labels live here |
| grid | ego after the BEV flip of this sample | what the model sees |
| cam | OpenCV: x right, y down, z forward | |
| img | pixels, pixel centres at integer coordinates | |
| global | nuScenes map frame, z up | where the neural map lives; kilometres from the origin, so float64 |

Info files store `lidar2ego`, `ego2global`, and for each camera `cam2ego` and
`lidar_from_cam`. `lidar_from_cam` is motion-compensated: camera, then ego at
camera time, then global, then LiDAR at keyframe time. The dataset builds:

```
cam_from_ego  = inv(lidar_from_cam) @ inv(lidar2ego)
ego_from_grid = inv(grid_from_ego)                      # BEV flip (its own inverse)
cam_from_grid = cam_from_ego @ ego_from_grid
img_from_grid = A4 @ K4 @ cam_from_grid                 # A4: image augmentation, K4: intrinsics
global_from_grid = ego2global @ ego_from_grid           # float64; with the scene name and the
                                                        # timestamp (seconds), for fusing over time
```

## Occupancy grid

`GridSpec(range_min=(-40, -40, -1), voxel_size=0.4, shape=(200, 200, 16))`.
Voxel `(i, j, k)` covers `range_min + [i, i+1) * 0.4` (and the same for j,
k) and its centre is at `range_min + (i + 0.5) * 0.4`. These are exactly
the Occ3D array indices, so sparse coordinates `[b, i, j, k]` index the
labels directly. The first release's index swaps, missing lidar-to-ego
translation, `200 - x` off-by-one and missing half-voxel centre are gone
(gap #5).

BEV flips mirror the grid about the ego origin: `i -> X - 1 - i`. This is exact
because the grid is symmetric (checked at start-up). The same flip matrix is
applied to points, Occ3D labels, LiDAR targets and every camera matrix, so
they stay consistent (gap #3).

## Image augmentation

Resize, crop, horizontal flip and rotation are combined into one 3x3 pixel
matrix `A` (`geometry.image_aug_matrix`). The image is warped with exactly
this matrix (`cv2.warpAffine`), and `A` is folded into `img_from_grid`.
Fusion samples features at `img_from_grid @ p`, so the image and the
projection cannot disagree. The first release dropped the crop offset and
rotation in fusion (gap #4). `tests/test_alignment.py` checks this pixel by
pixel through the real dataset code.

The 2D pseudo-labels are not augmented. The renderer uses `cam_from_grid`
and the original intrinsics scaled to the label resolution
(`scale_intrinsics`, which keeps pixel centres aligned).

## Labels and states

| Value | Meaning |
|:--|:--|
| 0 .. n-2 | the occupied classes of `classes.names` (Occ3D: 0-16) |
| n-1 | free, always the last class (Occ3D: 17) |
| 254 | sky (2D labels only) |
| 255 | ignore / no label |

The class list is the config's `classes:` section (`minkocc/taxonomy.py`),
Occ3D-nuScenes by default. `cfg.classes.free_label` is the free id, and the
model's output has `cfg.classes.num_classes` channels. Code that sees only
the model's logits takes `logits.shape[1] - 1` as free.

Occupancy state grids used by the BCE: 0 free, 1 occupied, 255 unknown.
Occ3D voxels outside `mask_camera` are unknown, not free (gap #10).

## Neural map

The map (`minkocc/neural_map.py`) is an array aligned with the global axes,
at the grid's voxel size. Cell `(i, j, k)` covers
`offset + (origin + [i, j, k] + [0, 1)) * voxel_size`. `origin` is an integer
cell index that follows the vehicle, so stored cells are moved but never
resampled. `offset` puts the cells on the voxels of the scene's first frame,
so voxel centres fall in the middle of cells: the Occ3D voxel centres sit at
multiples of 0.4 m in height, which would otherwise be cell boundaries.

Frames are resampled to and from the map by nearest cell (the cell holding
the voxel's centre). A stored label is 0-16, 17 (free) or 255 (unknown: the
map holds nothing there), with a variance in (0, `init_var`].

Depth targets (`depth_target`, train only): (V, ceil(H/s), ceil(W/s)) per
sample, with `s` the depth head's FPN stride (8). Each cell holds the
distance along the camera axis (metres) of the nearest keyframe LiDAR return
projected through `img_from_grid` into the augmented image, or 0 if none.
