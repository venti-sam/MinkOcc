"""Train MinkOcc-Zero.

    minkocc-train configs/minkocc_zero.yaml [key=value ...]
    torchrun --nproc_per_node 8 -m minkocc.cli.train configs/minkocc_zero.yaml

Overrides use dotted keys, e.g. ``train.lr=2e-4 data.batch_size=1``.
"""

from __future__ import annotations

import argparse
import os

from ..config import load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="minkocc-train",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="YAML config")
    parser.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    parser.add_argument("--work-dir", help="shortcut for train.work_dir=...")
    parser.add_argument(
        "--resume", default="", help="checkpoint path, or 'auto' for <work_dir>/latest.pth"
    )
    parser.add_argument("--device", default=None, help="e.g. cuda:0 or cpu (default: per-rank GPU)")
    args = parser.parse_intermixed_args(argv)
    overrides = list(args.overrides)
    if args.work_dir:
        overrides.append(f"train.work_dir={args.work_dir}")
    cfg = load_config(args.config, overrides)
    # Grow GPU memory in place instead of in fixed blocks: less fragmentation,
    # so a frame with more voxels than usual is less likely to run out.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from ..engine.trainer import Trainer

    Trainer(cfg, resume=args.resume, device=args.device, config_path=args.config).fit()


if __name__ == "__main__":
    main()
