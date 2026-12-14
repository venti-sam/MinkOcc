"""Convert existing full-resolution 2D labels into the compact training cache (gap #17).

    python scripts/downsample_pseudo_labels.py configs/labelled/semi10.yaml \
        --src-template "{root}/samples/{cam}_SAM/2d/{stem}.npz" --src-label-space legacy_gsam18

Reads each camera image's label file (keys ``label``/``label_map`` and
``confidence``/``confidence_map``), maps it to Occ3D ids, resamples it to
1/``data.sup2d_downsample`` resolution and writes it to ``data.sup2d_template``.
Missing source files are counted and skipped; training skips those cameras.
Template fields: ``{root}``, ``{cam}``, ``{stem}`` (image file name without extension).
"""

from __future__ import annotations

import argparse
import os

from tqdm import tqdm

from minkocc.config import load_config
from minkocc.data import load_infos
from minkocc.data.supervision2d import load_label_map, save_label_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--src-template", required=True)
    parser.add_argument(
        "--src-label-space", default="legacy_gsam18", choices=["legacy_gsam18", "occ3d"]
    )
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_intermixed_args()

    cfg = load_config(args.config, args.overrides)
    if cfg.data.sup2d_label_space != "occ3d":
        raise SystemExit("the cache is written in Occ3D ids: set data.sup2d_label_space=occ3d")
    infos = load_infos(cfg.data.train_info if args.split == "train" else cfg.data.val_info)
    ds = cfg.data.sup2d_downsample
    out_hw = (
        round(cfg.data.original_image_size[0] / ds),
        round(cfg.data.original_image_size[1] / ds),
    )
    written = missing = 0
    for info in tqdm(infos):
        for cam in cfg.data.cameras:
            stem = os.path.splitext(os.path.basename(info["cams"][cam]["path"]))[0]
            dst = cfg.data.sup2d_template.format(root=cfg.data.root, cam=cam, stem=stem)
            if os.path.exists(dst) and not args.overwrite:
                continue
            src = args.src_template.format(root=cfg.data.root, cam=cam, stem=stem)
            loaded = load_label_map(src, args.src_label_space, out_hw, cfg.classes)
            if loaded is None:
                missing += 1
                continue
            save_label_map(dst, *loaded)
            written += 1
    print(f"wrote {written} label maps at {out_hw[0]}x{out_hw[1]}; {missing} source files missing")


if __name__ == "__main__":
    main()
