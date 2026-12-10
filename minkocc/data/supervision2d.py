"""2D pseudo-label maps: label spaces, loading and downsampling.

On-disk format (one ``.npz`` per camera image)::

    label       uint8 (H, W)  class id of ``classes`` (Occ3D: 0-16), 254 = sky, 255 = no label
    confidence  uint8 (H, W)  confidence * 255 (see scripts/generate_pseudo_labels.py)

Legacy files from the original MinkOcc release (``label_map`` /
``confidence_map`` in the 18-class Grounded-SAM space below) are still
readable with ``label_space="legacy_gsam18"``. That list was reconstructed
after the fact (ids 13 and 15 were never verified), so regenerating labels
with the new script is recommended.
"""

from __future__ import annotations

import os

import numpy as np

from ..constants import IGNORE_LABEL, SKY_LABEL
from ..taxonomy import OCC3D, Taxonomy

LEGACY_GSAM18_CLASSES: tuple[str, ...] = (
    "background",
    "barrier",
    "bicycle",
    "bus",
    "sedan",
    "motorcycle",
    "crane",
    "highway",
    "people",
    "traffic_cone",
    "sidewalk",
    "truck",
    "building",
    "overhead bridge",
    "pole",
    "billboard",
    "tree",
    "sky",
)

_LEGACY_TO_OCC3D = {
    "barrier": "barrier",
    "bicycle": "bicycle",
    "bus": "bus",
    "sedan": "car",
    "motorcycle": "motorcycle",
    "crane": "construction_vehicle",
    "highway": "driveable_surface",
    "people": "pedestrian",
    "traffic_cone": "traffic_cone",
    "sidewalk": "sidewalk",
    "truck": "truck",
    "building": "manmade",
    "overhead bridge": "manmade",
    "pole": "manmade",
    "billboard": "manmade",
    "tree": "vegetation",
}


def legacy_lut(classes: Taxonomy = OCC3D) -> np.ndarray:
    """Lookup table from legacy Grounded-SAM ids to class ids / SKY / IGNORE.

    The legacy classes map to Occ3D names; a name ``classes`` does not have gives IGNORE.
    """
    lut = np.full(256, IGNORE_LABEL, dtype=np.uint8)
    for i, name in enumerate(LEGACY_GSAM18_CLASSES):
        if name == "sky":
            lut[i] = SKY_LABEL
        elif name in _LEGACY_TO_OCC3D and _LEGACY_TO_OCC3D[name] in classes.names:
            lut[i] = classes.index(_LEGACY_TO_OCC3D[name])
    return lut


def _first_key(data, *names):
    for name in names:
        if name in data:
            return data[name]
    raise KeyError(f"none of {names} found in npz (keys: {list(data.keys())})")


def _resample_nearest(array: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Pick the pixel at the centre of each output cell."""
    h, w = array.shape[:2]
    oh, ow = out_hw
    if (h, w) == (oh, ow):
        return array
    rows = np.minimum(((np.arange(oh) + 0.5) * h / oh).astype(np.int64), h - 1)
    cols = np.minimum(((np.arange(ow) + 0.5) * w / ow).astype(np.int64), w - 1)
    return array[rows][:, cols]


def load_label_map(
    path: str | None, label_space: str, out_hw: tuple[int, int], classes: Taxonomy = OCC3D
):
    """Load one camera's pseudo-labels at ``out_hw``.

    Returns ``(label uint8, confidence float32)`` or ``None`` if the file is
    missing, so callers can skip the 2D loss for that camera instead of
    failing the whole batch.
    """
    if not path or not os.path.exists(path):
        return None
    with np.load(path) as data:
        label = np.asarray(_first_key(data, "label", "label_map", "label_map.npy"))
        conf = np.asarray(_first_key(data, "confidence", "confidence_map", "confidence_map.npy"))
    if label_space == "legacy_gsam18":
        label = legacy_lut(classes)[label.astype(np.int64).clip(0, 255)]
    elif label_space != "occ3d":
        raise ValueError(f"unknown label space {label_space!r}")
    label = _resample_nearest(label.astype(np.uint8), out_hw)
    conf = _resample_nearest(conf, out_hw)
    conf = conf.astype(np.float32) / 255.0 if conf.dtype == np.uint8 else conf.astype(np.float32)
    return label, np.clip(conf, 0.0, 1.0)


def save_label_map(path: str, label: np.ndarray, confidence: np.ndarray) -> None:
    """Write the on-disk format described in the module docstring."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conf = np.clip(np.round(np.asarray(confidence, dtype=np.float32) * 255.0), 0, 255).astype(
        np.uint8
    )
    np.savez_compressed(path, label=np.asarray(label, dtype=np.uint8), confidence=conf)
