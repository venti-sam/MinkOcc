"""Create (or check) the labelled/unlabelled scene split named in a config (gap #7).

    python scripts/make_split.py configs/labelled/semi10.yaml

Scenes are drawn in a seeded random order until the labelled frames reach
``data.labelled_ratio``; the split is saved to ``data.split_file`` and reused by
every later run. Training creates it too if it is missing; run this first to
inspect or version it.
"""

from __future__ import annotations

import argparse

from minkocc.config import load_config
from minkocc.data import labelled_mask, load_infos, load_or_create_split


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    cfg = load_config(args.config, args.overrides)
    infos = load_infos(cfg.data.train_info)
    split = load_or_create_split(
        cfg.data.split_file, infos, cfg.data.labelled_ratio, cfg.data.split_seed
    )
    mask = labelled_mask(infos, split)
    scenes = sorted({i["scene_name"] for i in infos})
    print(f"split file: {cfg.data.split_file}")
    print(f"labelled scenes: {len(split['labelled_scenes'])}/{len(scenes)}")
    print(f"labelled frames: {int(mask.sum())}/{len(infos)} ({mask.mean():.2%})")


if __name__ == "__main__":
    main()
