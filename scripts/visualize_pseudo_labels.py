"""Draw the 2D pseudo-labels of some keyframes as PNG files.

    python scripts/visualize_pseudo_labels.py configs/minkocc_zero.yaml --num-frames 12
    python scripts/visualize_pseudo_labels.py configs/minkocc_zero.yaml --scene scene-0103

One PNG per keyframe, ``{out_dir}/{scene}_{token}.png``, with the six cameras
laid out as on the car (front row: front left, front, front right; back row:
back left, back, back right):

* top half: each image with its label map blended over it;
* bottom half: the label map alone, darker where Grounding-DINO was less sure
  (the stored confidence is its box score);
* a legend with each class's share of the frame's labelled pixels.

Sky is light blue; pixels no prompt claimed are dark grey and get no loss in
training. Only keyframes with a label file for every camera are drawn.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from minkocc.config import load_config
from minkocc.constants import IGNORE_LABEL, SKY_LABEL
from minkocc.data import load_infos
from minkocc.data.dataset import sup2d_path

LAYOUT = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"),
)
TILE_W, TILE_H = 640, 360
SKY_RGB, NONE_RGB = (135, 206, 235), (40, 40, 40)


def palette_bgr(classes) -> np.ndarray:
    lut = np.zeros((256, 3), np.uint8)
    lut[: classes.num_classes] = classes.palette()
    lut[SKY_LABEL], lut[IGNORE_LABEL] = SKY_RGB, NONE_RGB
    return lut[:, ::-1].copy()


def caption(img: np.ndarray, text: str) -> None:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (0, 0), (w + 12, h + 12), (0, 0, 0), -1)
    cv2.putText(
        img, text, (6, h + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )


def camera_tiles(root: str, image_rel: str, label: np.ndarray, conf: np.ndarray, lut: np.ndarray):
    """(image with labels blended over it, label map shaded by confidence), both BGR."""
    size = (TILE_W, TILE_H)
    image = cv2.resize(
        cv2.imread(os.path.join(root, image_rel)), size, interpolation=cv2.INTER_AREA
    )
    label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST)
    conf = cv2.resize(conf, size, interpolation=cv2.INTER_NEAREST)
    colour = lut[label].astype(np.float32)
    known = (label != IGNORE_LABEL)[..., None]
    blended = np.where(known, 0.45 * image + 0.55 * colour, image)
    shaded = np.where(known, colour * (0.3 + 0.7 * conf[..., None] / 255.0), colour)
    return blended.astype(np.uint8), shaded.astype(np.uint8)


def legend(counts: np.ndarray, lut: np.ndarray, title: str, names: dict[int, str]) -> np.ndarray:
    width, per_row, row_h = 3 * TILE_W, 6, 30
    labelled = counts[:IGNORE_LABEL].sum()
    shown = [c for c in np.argsort(-counts) if counts[c] > 0 and c != IGNORE_LABEL]
    rows = max(1, -(-len(shown) // per_row))
    strip = np.full((44 + rows * row_h, width, 3), 255, np.uint8)
    cv2.putText(strip, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    for n, c in enumerate(shown):
        x, y = 10 + (n % per_row) * (width // per_row), 44 + (n // per_row) * row_h
        cv2.rectangle(strip, (x, y), (x + 18, y + 18), tuple(int(v) for v in lut[c]), -1)
        cv2.rectangle(strip, (x, y), (x + 18, y + 18), (120, 120, 120), 1)
        text = f"{names[int(c)]} {100 * counts[c] / labelled:.1f}%"
        cv2.putText(
            strip, text, (x + 26, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
        )
    return strip


def draw_frame(cfg, info: dict, lut: np.ndarray) -> np.ndarray:
    names = {**dict(enumerate(cfg.classes.names)), SKY_LABEL: "sky"}
    top, bottom, counts = [], [], np.zeros(256, np.int64)
    for row in LAYOUT:
        blended_row, shaded_row = [], []
        for cam in row:
            with np.load(sup2d_path(cfg.data, info, cam), allow_pickle=False) as d:
                label, conf = d["label"], d["confidence"]
            counts += np.bincount(label.ravel(), minlength=256)
            blended, shaded = camera_tiles(
                cfg.data.root, info["cams"][cam]["path"], label, conf, lut
            )
            name = cam.removeprefix("CAM_").replace("_", " ").lower()
            caption(blended, name)
            caption(shaded, name)
            blended_row.append(blended)
            shaded_row.append(shaded)
        top.append(np.hstack(blended_row))
        bottom.append(np.hstack(shaded_row))
    total = counts.sum()
    title = (
        f"{info['scene_name']}  {info['token']}   labelled {100 * (1 - counts[IGNORE_LABEL] / total):.0f}%"
        f" of pixels (sky {100 * counts[SKY_LABEL] / total:.0f}%), shares below are of labelled pixels"
    )
    return np.vstack([*top, *bottom, legend(counts, lut, title, names)])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--num-frames", type=int, default=12, help="spread evenly over the split")
    parser.add_argument("--scene", default=None, help="every keyframe of this scene instead")
    parser.add_argument("--out-dir", default="work_dirs/vis/pseudo_labels")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    infos = load_infos(cfg.data.train_info if args.split == "train" else cfg.data.val_info)
    if args.scene:
        infos = [i for i in infos if i["scene_name"] == args.scene]
    cams = [c for row in LAYOUT for c in row]
    infos = [i for i in infos if all(os.path.exists(sup2d_path(cfg.data, i, c)) for c in cams)]
    if not infos:
        raise SystemExit("no keyframe has pseudo-labels for all six cameras")
    if not args.scene and len(infos) > args.num_frames:
        infos = [
            infos[k] for k in np.linspace(0, len(infos) - 1, args.num_frames).round().astype(int)
        ]

    os.makedirs(args.out_dir, exist_ok=True)
    lut = palette_bgr(cfg.classes)
    for info in infos:
        path = os.path.join(args.out_dir, f"{info['scene_name']}_{info['token']}.png")
        cv2.imwrite(path, draw_frame(cfg, info, lut))
    print(f"{len(infos)} frames -> {args.out_dir}")


if __name__ == "__main__":
    main()
