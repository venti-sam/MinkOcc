"""Build LiDAR-accumulation targets (gaps #6, #12, #13; zero-label training).

    # Zero-label (the main line): no human labels at all. Moving objects found
    # from the 2D pseudo-labels, and per-voxel classes voted from them over all views.
    python scripts/build_lidar_targets.py configs/minkocc_zero.yaml --dynamic semantic --semantics --device cuda

    # Semi-supervised reference: geometry only, moving objects compensated with 3D boxes
    python scripts/build_lidar_targets.py configs/labelled/semi10.yaml --device cuda

    # in parallel: --shard 0 --num-shards 8 (one process per GPU / core)

    # Val labels, only to score them (scripts/score_labels.py), never to train on:
    # keep them and their 2D pseudo-labels in their own folders
    python scripts/build_lidar_targets.py configs/minkocc_zero.yaml --split val \
        --dynamic semantic --semantics --device cuda \
        data.lidar_target_dir=data/nuscenes/minkocc/val_only/labels_v1 \
        'data.sup2d_template="{root}/minkocc/val_only/pseudo2d_ds4/{cam}/{stem}.npz"'

For every keyframe of ``--split`` (train by default), writes ``{data.lidar_target_dir}/{scene}/{token}.npz``
with ``state`` (200, 200, 16) uint8: 0 free, 1 occupied, 255 unknown, in the
unflipped ego frame (see minkocc/lidar_accumulation.py). With ``--semantics``
also ``semantics`` (200, 200, 16) uint8: voted Occ3D class of each occupied
voxel, 255 where the votes are missing or disagree (see
minkocc/label_lifting.py). Voting needs the 2D pseudo-labels of
``data.sup2d_template``.

``--dynamic boxes`` uses the nuScenes 3D boxes (human labels) for moving
objects; ``--dynamic semantic`` uses none: points whose own-frame 2D label is
a movable class stay in their own frame, unless other keyframes re-observe
them and never see through them (parked objects, accumulated like static
scene). A point votes only from cameras that see it: by default the accumulated
points are rendered as discs (``--visibility surfels``), so rays cannot slip
between them. The space behind a moving object stays unknown (``--mover-shadow``),
and voxels occupied only by other frames' points but crossed by
``--ghost-passes`` rays near the target frame become unknown.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from minkocc.config import load_config
from minkocc.constants import STATE_FREE, STATE_OCCUPIED
from minkocc.data import grid_spec_from_config, labelled_mask, load_infos, load_or_create_split
from minkocc.label_lifting import VoteConfig, frame_views, lift_scene
from minkocc.lidar_accumulation import AccumulationConfig, build_target, make_frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--only-unlabelled", action="store_true", help="skip frames of labelled scenes"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dynamic",
        choices=["boxes", "semantic"],
        default="boxes",
        help="moving objects from 3D boxes (human labels) or 2D pseudo-labels (none)",
    )
    parser.add_argument(
        "--semantics", action="store_true", help="vote 2D pseudo-labels into per-voxel classes"
    )
    parser.add_argument("--occupancy-window", type=int, default=AccumulationConfig.occupancy_window)
    parser.add_argument("--free-window", type=int, default=AccumulationConfig.free_window)
    parser.add_argument("--box-margin", type=float, default=AccumulationConfig.box_margin)
    parser.add_argument(
        "--ghost-passes",
        type=int,
        default=None,
        help="rays near t that clear voxels only other frames occupy (default: 3 with "
        "--dynamic semantic, else off)",
    )
    parser.add_argument(
        "--mover-shadow",
        type=float,
        default=None,
        help="metres behind a movable return of the target frame kept unknown unless that "
        "frame sees through them (default: 6 with --dynamic semantic, else off)",
    )
    parser.add_argument(
        "--parked-min-support",
        type=int,
        default=VoteConfig.parked_min_support,
        help="other keyframes that must re-observe a movable point for it to count as "
        "parked and be accumulated like static scene (0: never)",
    )
    parser.add_argument(
        "--visibility",
        choices=["surfels", "points"],
        default=VoteConfig.visibility,
        help="occluders of the scene votes: the accumulated points as discs, or the points alone",
    )
    parser.add_argument("--vote-window", type=int, default=VoteConfig.window)
    parser.add_argument("--vote-max-depth", type=float, default=VoteConfig.max_depth)
    parser.add_argument("--min-votes", type=float, default=VoteConfig.min_votes)
    parser.add_argument("--min-purity", type=float, default=VoteConfig.min_purity)
    args = parser.parse_intermixed_args()
    if args.dynamic == "semantic" and not args.semantics:
        parser.error("--dynamic semantic needs --semantics (movable points come from the votes)")

    cfg = load_config(args.config, args.overrides)
    grid = grid_spec_from_config(cfg)
    ghost = (
        args.ghost_passes
        if args.ghost_passes is not None
        else (3 if args.dynamic == "semantic" else 0)
    )
    shadow = (
        args.mover_shadow
        if args.mover_shadow is not None
        else (6.0 if args.dynamic == "semantic" else 0.0)
    )
    acc = AccumulationConfig(
        occupancy_window=args.occupancy_window,
        free_window=args.free_window,
        box_margin=args.box_margin,
        ghost_passes=ghost,
        mover_shadow=shadow,
    )
    vote_cfg = VoteConfig.for_classes(
        cfg.classes,
        window=args.vote_window,
        max_depth=args.vote_max_depth,
        min_votes=args.min_votes,
        min_purity=args.min_purity,
        parked_min_support=args.parked_min_support,
        visibility=args.visibility,
    )
    infos = load_infos(cfg.data.train_info if args.split == "train" else cfg.data.val_info)
    wanted = np.ones(len(infos), dtype=bool)
    if args.only_unlabelled and args.split == "train":
        split = load_or_create_split(
            cfg.data.split_file, infos, cfg.data.labelled_ratio, cfg.data.split_seed
        )
        wanted = ~labelled_mask(infos, split)
    scenes: dict[str, list[int]] = defaultdict(list)
    for i, info in enumerate(infos):
        scenes[info["scene_name"]].append(i)
    names = sorted(scenes)[args.shard :: args.num_shards]

    stats, class_hist, labelled_share = [], np.zeros(cfg.classes.num_occupied), []
    movable_count = parked_count = 0
    for name in tqdm(names, desc=f"scenes (shard {args.shard}/{args.num_shards})"):
        idx = scenes[name]
        todo = [
            k
            for k, i in enumerate(idx)
            if wanted[i] and (args.overwrite or not os.path.exists(_out_path(cfg, infos[i])))
        ]
        if not todo:
            continue
        frames = []
        for i in idx:
            info = infos[i]
            path = os.path.join(cfg.data.root, info["lidar_path"])
            pts = np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :3]
            annotations = info.get("annotations", []) if args.dynamic == "boxes" else []
            frames.append(
                make_frame(
                    info["token"], pts, info["lidar2ego"], info["ego2global"], annotations, acc
                )
            )
        votes = None
        if args.semantics:
            origin = np.asarray(infos[idx[0]]["ego2global"])[:3, 3]
            views = [frame_views(infos[i], cfg, origin, args.device) for i in idx]
            if all(v is None for vs in views for v in vs):
                print(f"{name}: no pseudo-labels found, skipping semantics")
            else:
                votes = lift_scene(
                    frames, views, vote_cfg, args.dynamic == "semantic", origin, args.device
                )
                for f in frames:
                    if f.movable is not None:
                        parked = int(f.parked.sum()) if f.parked is not None else 0
                        parked_count += parked
                        movable_count += int(f.movable.sum()) + parked
        for k in todo:
            target = build_target(frames, k, grid, acc, args.device, votes, vote_cfg)
            out = _out_path(cfg, infos[idx[k]])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            arrays = {"state": target.state}
            if target.semantics is not None:
                arrays["semantics"] = target.semantics
                occ = target.state == STATE_OCCUPIED
                labelled = target.semantics[occ] < len(class_hist)
                labelled_share.append(labelled.mean() if occ.any() else 0.0)
                class_hist += np.bincount(
                    target.semantics[occ][labelled], minlength=len(class_hist)
                )
            np.savez_compressed(out, **arrays)
            state = target.state
            stats.append(((state == STATE_OCCUPIED).mean(), (state == STATE_FREE).mean()))
    if stats:
        occ, free = np.mean(stats, axis=0)
        print(
            f"{len(stats)} targets: {occ:.2%} occupied, {free:.2%} free, {1 - occ - free:.2%} unknown"
        )
    if movable_count:
        print(
            f"movable-class points: {movable_count}, of which parked (accumulated as static): "
            f"{parked_count / movable_count:.1%}"
        )
    if labelled_share:
        print(f"occupied voxels with a voted class: {np.mean(labelled_share):.1%}")
        share = class_hist / max(class_hist.sum(), 1)
        for name, p in sorted(zip(cfg.classes.names, share), key=lambda x: -x[1]):
            print(f"  {name:<22}{p:7.2%}")


def _out_path(cfg, info: dict) -> str:
    return os.path.join(cfg.data.lidar_target_dir, info["scene_name"], f"{info['token']}.npz")


if __name__ == "__main__":
    main()
