"""Image and point-cloud augmentation.

Image augmentation is described by one 3x3 matrix per sample (see
:func:`minkocc.geometry.image_aug_matrix`). The image is warped with that
matrix and the same matrix is folded into the projection used for
point-image fusion, so the two cannot disagree. 2D pseudo-labels are never
augmented: the renderer projects with the original intrinsics.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import AugmentConfig, PhotometricConfig
from ..geometry import image_aug_matrix

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def sample_image_aug(
    cfg: AugmentConfig,
    original_hw: tuple[int, int],
    out_hw: tuple[int, int],
    train: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one augmentation (shared by all cameras of a sample)."""
    h, w = original_hw
    fh, fw = out_hw
    scale = fw / w
    if train:
        scale += rng.uniform(*cfg.resize_range)
        crop_frac = rng.uniform(*cfg.crop_h_range)
    else:
        crop_frac = float(np.mean(cfg.crop_h_range))
    new_w, new_h = w * scale, h * scale
    crop_y = int((1.0 - crop_frac) * new_h) - fh  # keep the bottom of the image
    if train:
        crop_x = int(rng.uniform(0, max(0.0, new_w - fw)))
        flip = bool(cfg.image_flip and rng.random() < 0.5)
        rotate = float(rng.uniform(*cfg.rotate_range))
    else:
        crop_x = int(max(0.0, new_w - fw) / 2)
        flip, rotate = False, 0.0
    return image_aug_matrix(scale, (crop_x, crop_y), flip, rotate, (fw, fh))


def photometric_distortion(
    img: np.ndarray, cfg: PhotometricConfig, rng: np.random.Generator
) -> np.ndarray:
    """Random brightness, contrast, saturation and hue on an RGB float32 image."""
    img = img.astype(np.float32)
    if rng.random() < cfg.prob:
        img += rng.uniform(-cfg.brightness_delta, cfg.brightness_delta)
    if rng.random() < cfg.prob:
        img *= rng.uniform(*cfg.contrast_range)
    do_sat, do_hue = rng.random() < cfg.prob, rng.random() < cfg.prob
    if do_sat or do_hue:
        hsv = cv2.cvtColor(np.clip(img, 0, 255) / 255.0, cv2.COLOR_RGB2HSV)
        if do_sat:
            hsv[..., 1] *= rng.uniform(*cfg.saturation_range)
        if do_hue:
            hsv[..., 0] = (hsv[..., 0] + rng.uniform(-cfg.hue_delta, cfg.hue_delta)) % 360.0
        img = (
            cv2.cvtColor(np.clip(hsv, 0, [360, 1, 1]).astype(np.float32), cv2.COLOR_HSV2RGB) * 255.0
        )
    return np.clip(img, 0, 255)


def normalize_image(img_rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) RGB 0-255 -> (3, H, W) float32 ImageNet-normalised."""
    out = (img_rgb.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def jitter_points(
    points: np.ndarray, std: float, clip: float, rng: np.random.Generator
) -> np.ndarray:
    if std <= 0:
        return points
    noise = np.clip(rng.normal(0.0, std, size=(points.shape[0], 3)), -clip, clip)
    points = points.copy()
    points[:, :3] += noise.astype(points.dtype)
    return points
