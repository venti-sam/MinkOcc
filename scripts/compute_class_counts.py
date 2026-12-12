"""Count classes for the class weights (gap #14).

    python scripts/compute_class_counts.py configs/minkocc_zero.yaml
    python scripts/compute_class_counts.py configs/labelled/semi10.yaml

Writes ``loss.class_weights.counts_file``: mean voxels per frame and class.
With labelled frames, Occ3D labels inside the camera mask over the labelled
split only (no leakage from unlabelled frames). With no labelled frames
(zero-label training), the voted semantics of the LiDAR targets. Training
computes it automatically when it is missing.
"""

from __future__ import annotations

import argparse
import json
import os

from minkocc.config import load_config
from minkocc.data import NuScenesOccDataset
from minkocc.losses import class_counts_for_dataset, effective_number_weights


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    cfg = load_config(args.config, args.overrides)
    ds = NuScenesOccDataset(cfg, "train", load_sup2d=False, load_lidar_targets=False)
    counts = class_counts_for_dataset(ds, cfg.classes.num_classes)
    counts["split_file"] = cfg.data.split_file
    out = cfg.loss.class_weights.counts_file
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(counts, f, indent=2)
    cw = cfg.loss.class_weights
    weights = effective_number_weights(counts["counts"], cw.beta, cw.min_count)
    print(f"{counts['num_frames']} frames ({counts['unit']}) -> {out}")
    for name, n, w in zip(cfg.classes.names, counts["counts"], weights):
        print(f"{name:<22}{n:14.1f}{w:8.3f}")


if __name__ == "__main__":
    main()
