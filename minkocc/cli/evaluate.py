"""Evaluate a checkpoint on the Occ3D-nuScenes validation split.

    minkocc-eval configs/minkocc_zero.yaml work_dirs/minkocc_zero/latest.pth
    torchrun --nproc_per_node 8 -m minkocc.cli.evaluate CONFIG CHECKPOINT

Reports the standard Occ3D mIoU (camera-mask voxels only, for prediction and
ground truth alike), geometry IoU and RayIoU, frame by frame. With
``eval.neural_map.enabled=true`` (the default of minkocc_zero.yaml) it also
reports them for each scene's predictions fused over time by the neural map.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import torch

from ..config import load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="minkocc-eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    parser.add_argument("--teacher", action="store_true", help="evaluate the EMA teacher weights")
    parser.add_argument(
        "--save-predictions", default="", help="directory for {token}.npz predictions"
    )
    parser.add_argument("--out", default="", help="write the metrics to this JSON file")
    parser.add_argument("--device", default=None)
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    cfg = load_config(args.config, args.overrides)

    from ..engine.distributed import default_device, init_distributed
    from ..eval import build_val_loader, evaluate, format_metrics
    from ..models import MinkOcc

    info = init_distributed()
    device = torch.device(args.device) if args.device else default_device(info)
    model = MinkOcc(cfg).to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    key = "teacher" if args.teacher else "model"
    if isinstance(state, dict) and key in state:
        if state[key] is None:
            raise ValueError(f"{args.checkpoint} has no {key} weights")
        state = state[key]
    model.load_state_dict(state)
    result = evaluate(
        model,
        build_val_loader(cfg, info),
        cfg,
        device,
        info,
        save_dir=args.save_predictions or None,
    )
    if info.is_main:
        print(format_metrics(result))
        if args.out:
            with open(args.out, "w") as f:
                json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
