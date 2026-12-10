"""Zero-label LiDAR targets against Occ3D: how good are they? Evaluation only.

    python scripts/compare_targets_with_occ3d.py configs/minkocc_zero.yaml --stride 14

Reads the targets of ``scripts/build_lidar_targets.py --semantics`` and the Occ3D
ground truth of the same training frames, and compares them inside Occ3D's
camera mask. Occ3D never reaches a loss: this only tells you, before a long run,
whether the targets are worth training on and which classes they get wrong.

* Geometry: how much of Occ3D's occupied space the target occupies, leaves
  unknown (no supervision) or calls free (wrong), and how much of Occ3D's free
  space it calls occupied.
* Semantics, per Occ3D class: the share of its voxels the target labels with the
  same class, calls free, labels with another class, or leaves without a class;
  and the precision of the target's label, i.e. of the voxels it calls that class,
  how many are that class in Occ3D.
* Classes the target (almost) never produces, with the class-weight consequence.

Choosing target-builder thresholds from this output uses Occ3D as a validation
signal; say so when reporting results.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from minkocc.config import load_config
from minkocc.constants import (
    FREE_LABEL,
    IGNORE_LABEL,
    NUM_CLASSES,
    OCC3D_CLASSES,
    STATE_FREE,
    STATE_OCCUPIED,
)
from minkocc.data import NuScenesOccDataset

NONE = NUM_CLASSES  # column: the target says nothing (unknown, or occupied without a class)


def compare(ds: NuScenesOccDataset, stride: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Confusion counts over every ``stride``-th frame that has both files.

    Returns ``(frames, classes, states)``: ``classes`` has Occ3D classes as rows
    and the target's classes plus NONE as columns; ``states`` has Occ3D
    free/occupied as rows and the target's free/occupied/unknown as columns.
    """
    classes = np.zeros((NUM_CLASSES, NUM_CLASSES + 1), np.int64)
    states = np.zeros((2, 3), np.int64)
    frames = 0
    for i in range(0, len(ds), stride):
        info = ds.infos[i]
        try:
            occ3d, camera, _ = ds.load_occ3d(info)
        except FileNotFoundError:
            continue
        target = ds.load_lidar_target(info)
        if target is None or target[1] is None:
            continue
        state, semantics = target
        label = np.full(state.shape, NONE, np.int64)
        label[state == STATE_FREE] = FREE_LABEL
        classed = (state == STATE_OCCUPIED) & (semantics != IGNORE_LABEL)
        label[classed] = semantics[classed]
        np.add.at(classes, (occ3d[camera].astype(np.int64), label[camera]), 1)
        occupied = (occ3d[camera] != FREE_LABEL).astype(np.int64)
        column = np.where(
            state[camera] == STATE_FREE, 0, np.where(state[camera] == STATE_OCCUPIED, 1, 2)
        )
        np.add.at(states, (occupied, column), 1)
        frames += 1
    return frames, classes, states


def report(frames: int, classes: np.ndarray, states: np.ndarray, min_voxels: float) -> dict:
    free, occ = states
    tp, fp, fn = occ[1], free[1], occ[0] + occ[2]
    known = occ[:2].sum() + free[:2].sum()
    geometry = {
        "occ3d_occupied_per_frame": occ.sum() / frames,
        "occupied_target_occupied": occ[1] / occ.sum(),
        "occupied_target_free": occ[0] / occ.sum(),
        "occupied_target_unknown": occ[2] / occ.sum(),
        "free_target_occupied": free[1] / free.sum(),
        "free_target_free": free[0] / free.sum(),
        "free_target_unknown": free[2] / free.sum(),
        "occupied_precision": tp / (tp + fp),
        "occupied_recall": tp / (tp + fn),
        "occupied_iou": tp / (tp + fp + fn),
        "accuracy_where_known": (occ[1] + free[0]) / known,
        "known_share": known / (occ.sum() + free.sum()),
    }
    print(f"{frames} frames, voxels inside the camera mask\n")
    print("geometry, Occ3D rows -> target columns")
    for name, row in (("occupied", occ), ("free", free)):
        print(
            f"  Occ3D {name:9s}{row.sum() / frames:8.0f}/frame  target occupied {row[1] / row.sum():6.1%}"
            f"  free {row[0] / row.sum():6.1%}  unknown {row[2] / row.sum():6.1%}"
        )
    print(
        f"  occupied: precision {geometry['occupied_precision']:.3f}  recall {geometry['occupied_recall']:.3f}"
        f"  IoU {geometry['occupied_iou']:.3f}  (unknown counts as not occupied)"
    )
    print(
        f"  where the target knows: accuracy {geometry['accuracy_where_known']:.3f};"
        f" it knows {geometry['known_share']:.1%} of the voxels"
    )

    print(
        "\nsemantics per Occ3D class: target says own class | free | other class | none (rows sum to 100%)"
    )
    produced = classes[:, :NUM_CLASSES].sum(0)
    per_class = {}
    for c in range(NUM_CLASSES - 1):
        row = classes[c]
        if row.sum() / frames < min_voxels:
            continue
        own, nothing = row[c], row[NONE]
        other = row.sum() - own - row[FREE_LABEL] - nothing
        precision = own / produced[c] if produced[c] else float("nan")
        per_class[OCC3D_CLASSES[c]] = {
            "occ3d_per_frame": row.sum() / frames,
            "own": own / row.sum(),
            "free": row[FREE_LABEL] / row.sum(),
            "other": other / row.sum(),
            "none": nothing / row.sum(),
            "precision": precision,
        }
        print(
            f"  {OCC3D_CLASSES[c]:21s}{row.sum() / frames:7.0f}/frame  {own / row.sum():6.1%} |"
            f" {row[FREE_LABEL] / row.sum():6.1%} | {other / row.sum():6.1%} | {nothing / row.sum():6.1%}"
            f"   precision {precision:6.1%}"
        )

    print("\nwhat the target's labels really are (columns): voxels it calls X, by Occ3D class")
    for c in range(NUM_CLASSES - 1):
        col = classes[:, c]
        if col.sum() / frames < min_voxels:
            continue
        top = sorted(((col[r] / col.sum(), r) for r in range(NUM_CLASSES)), reverse=True)[:4]
        text = ", ".join(f"{OCC3D_CLASSES[r]} {p:.0%}" for p, r in top if p >= 0.02)
        print(f"  target {OCC3D_CLASSES[c]:19s}{col.sum() / frames:7.0f}/frame -> {text}")

    rare = [
        (OCC3D_CLASSES[c], produced[c] / frames)
        for c in range(NUM_CLASSES - 1)
        if produced[c] / frames < min_voxels and classes[c].sum() / frames >= min_voxels
    ]
    if rare:
        print(
            "\nin Occ3D but (almost) never in the target, per frame: "
            + ", ".join(f"{n} {v:.3f}" for n, v in rare)
            + "\n  (zero-label training cannot learn these; loss.class_weights.min_count keeps them"
            " from taking the class weights)"
        )
    return {
        "frames": frames,
        "geometry": {k: float(v) for k, v in geometry.items()},
        "classes": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--stride", type=int, default=14, help="every n-th training frame")
    parser.add_argument(
        "--min-voxels", type=float, default=1.0, help="hide classes with fewer voxels per frame"
    )
    parser.add_argument("--json", default="", help="also write the numbers to this file")
    args = parser.parse_intermixed_args()
    cfg = load_config(args.config, args.overrides)
    ds = NuScenesOccDataset(cfg, "train", load_sup2d=False, load_lidar_targets=False)
    frames, classes, states = compare(ds, args.stride)
    if not frames:
        raise SystemExit("no frame has both an Occ3D file and a target with semantics")
    result = report(frames, classes, states, args.min_voxels)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
