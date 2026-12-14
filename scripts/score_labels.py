"""Score pseudo-labels against Occ3D as if they were a model's predictions. Evaluation only.

    python scripts/score_labels.py configs/minkocc_zero.yaml --split val --out labels_v1_val.json
    python scripts/score_labels.py configs/minkocc_zero.yaml --split val --scenes pilot.txt \
        data.lidar_target_dir=data/nuscenes/minkocc/labels_v2

Reads the label grids of ``scripts/build_lidar_targets.py --semantics``
(``data.lidar_target_dir``) and turns each into a prediction:

* occupied with a class: that class;
* occupied without a class (the vote was too weak): ``--unclassified-as``,
  ``others`` by default, so it counts for geometry but is never a right class;
* free, and unknown: free.

That prediction is scored like a model's (``minkocc-eval``): Occ3D mIoU and
geometry IoU in the camera mask, and RayIoU. This is how PseudoWorld
(arXiv 2611.37459, Table 4) reports the quality of its labels, so the numbers
compare with theirs (22.9 mIoU, 54.1 IoU, 22.0 RayIoU on nuScenes val).

Labels built on val scenes are for this measurement only and are never trained
on. Scoring labels of training scenes reads Occ3D as a development signal; say
so when reporting. Also printed: how much of the scored space the labels leave
unknown or unclassified, and the scores of night and rain scenes on their own
(from the scene descriptions, when ``{data.root}/*/scene.json`` exists).
``--per-scene`` saves each scene's counts, so any other subset can be scored
later without reading the labels again.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

from minkocc.config import load_config
from minkocc.constants import IGNORE_LABEL, STATE_OCCUPIED, STATE_UNKNOWN
from minkocc.data import NuScenesOccDataset
from minkocc.eval.metrics import OccupancyMetrics, format_metrics
from minkocc.eval.rayiou import RayIoU, RayOrigins


def labels_as_prediction(
    state: np.ndarray, semantics: np.ndarray | None, free_label: int, unclassified: int
) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y, Z) class ids: occupied voxels keep their class (``unclassified``
    if they have none), everything else, unknown included, is free. Also
    returns the mask of occupied voxels without a class."""
    pred = np.full(state.shape, free_label, np.uint8)
    occupied = state == STATE_OCCUPIED
    classed = occupied & (semantics != IGNORE_LABEL) if semantics is not None else occupied & False
    pred[occupied] = unclassified
    pred[classed] = semantics[classed] if semantics is not None else unclassified
    return pred, occupied & ~classed


class SceneScores:
    """mIoU and RayIoU counts of one group of frames; groups add up."""

    def __init__(self, cfg, grid, rayiou: bool):
        self.metrics = OccupancyMetrics(cfg.classes, cfg.eval.use_camera_mask)
        self.ray = RayIoU(grid, cfg.classes) if rayiou else None
        self.coverage = np.zeros(
            3, np.int64
        )  # scored voxels: all, unknown, occupied without a class

    def add(self, other: SceneScores) -> None:
        self.metrics.merge(other.metrics.confusion, other.metrics.num_frames)
        if self.ray is not None and other.ray is not None:
            self.ray.merge(other.ray.counts, other.ray.num_frames)
        self.coverage += other.coverage

    def compute(self) -> dict:
        result = self.metrics.compute()
        if self.ray is not None:
            result.update({k: v for k, v in self.ray.compute().items() if k != "num_frames"})
        total = max(int(self.coverage[0]), 1)
        result["unknown_fraction"] = float(self.coverage[1] / total)
        result["unclassified_fraction"] = float(self.coverage[2] / total)
        return result


def scene_tags(root: str) -> dict[str, set[str]]:
    """Scene name -> {"night", "rain"} from the nuScenes scene descriptions."""
    tags: dict[str, set[str]] = {}
    for path in glob.glob(os.path.join(root, "*", "scene.json")):
        with open(path) as f:
            for scene in json.load(f):
                text = scene.get("description", "").lower()
                tags[scene["name"]] = {t for t in ("night", "rain") if t in text}
    return tags


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--scenes", default="", help="text file with one scene name per line")
    parser.add_argument("--stride", type=int, default=1, help="every n-th frame")
    parser.add_argument(
        "--unclassified-as", default="others", help="class for occupied voxels without one"
    )
    parser.add_argument("--no-rayiou", action="store_true")
    parser.add_argument("--skip-missing", action="store_true", help="skip frames without labels")
    parser.add_argument("--out", default="", help="write the metrics to this JSON file")
    parser.add_argument("--per-scene", default="", help="write each scene's counts to this .npz")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_intermixed_args(argv)

    cfg = load_config(args.config, args.overrides)
    classes = cfg.classes
    unclassified = classes.index(args.unclassified_as)
    ds = NuScenesOccDataset(cfg, args.split, load_sup2d=False, load_lidar_targets=False)
    infos = ds.infos
    wanted = None
    if args.scenes:
        with open(args.scenes) as f:
            wanted = {line.strip() for line in f if line.strip() and not line.startswith("#")}
        unknown_names = wanted - {i["scene_name"] for i in infos}
        if unknown_names:
            sys.exit(f"not in the {args.split} split: {sorted(unknown_names)}")
    frames = [
        i
        for i in range(0, len(infos), args.stride)
        if wanted is None or infos[i]["scene_name"] in wanted
    ]
    origins = RayOrigins(infos) if not args.no_rayiou else None
    device = torch.device(args.device)

    scenes: dict[str, SceneScores] = {}
    missing = 0
    for n, i in enumerate(frames):
        info = infos[i]
        target = ds.load_lidar_target(info)
        if target is None:
            missing += 1
            if args.skip_missing:
                continue
            sys.exit(
                f"no labels for {info['token']} ({ds.lidar_target_path(info)}); --skip-missing skips"
            )
        state, semantics = target
        occ3d, camera, _ = ds.load_occ3d(info)
        pred, no_class = labels_as_prediction(state, semantics, classes.free_label, unclassified)
        s = scenes.setdefault(info["scene_name"], SceneScores(cfg, ds.grid, origins is not None))
        s.metrics.update(pred, occ3d, camera)
        scored = camera if cfg.eval.use_camera_mask else np.ones_like(camera)
        s.coverage += [
            int(scored.sum()),
            int((scored & (state == STATE_UNKNOWN)).sum()),
            int((scored & no_class).sum()),
        ]
        if origins is not None:
            s.ray.update(
                torch.from_numpy(pred).to(device), torch.from_numpy(occ3d).to(device), origins(info)
            )
        if (n + 1) % 500 == 0:
            print(f"{n + 1}/{len(frames)} frames", flush=True)

    total = SceneScores(cfg, ds.grid, origins is not None)
    for s in scenes.values():
        total.add(s)
    result = total.compute()
    result.update(
        split=args.split,
        scenes=len(scenes),
        missing_frames=missing,
        lidar_target_dir=cfg.data.lidar_target_dir,
        unclassified_as=args.unclassified_as,
    )
    print(format_metrics(result))
    print(
        f"{len(scenes)} scenes. Of the scored voxels, {100 * result['unknown_fraction']:.1f}% are"
        f" unknown and {100 * result['unclassified_fraction']:.1f}% occupied without a class."
    )
    tags = scene_tags(cfg.data.root)
    for tag in ("night", "rain"):
        group = [name for name in scenes if tag in tags.get(name, set())]
        if not group:
            continue
        sub = SceneScores(cfg, ds.grid, origins is not None)
        for name in group:
            sub.add(scenes[name])
        r = sub.compute()
        line = f"{tag}: {len(group)} scenes, mIoU {r['mIoU']:.2f}, IoU {r['geometry_IoU']:.2f}"
        if "RayIoU" in r:
            line += f", RayIoU {r['RayIoU']:.2f}"
        print(line)
        result[tag] = {k: r[k] for k in ("mIoU", "geometry_IoU", "RayIoU") if k in r} | {
            "scenes": len(group)
        }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    if args.per_scene:
        np.savez_compressed(
            args.per_scene,
            names=np.asarray(list(scenes)),
            confusion=np.stack([s.metrics.confusion.numpy() for s in scenes.values()]),
            frames=np.asarray([s.metrics.num_frames for s in scenes.values()]),
            coverage=np.stack([s.coverage for s in scenes.values()]),
            **(
                {"ray_counts": np.stack([s.ray.counts.numpy() for s in scenes.values()])}
                if origins is not None
                else {}
            ),
        )


if __name__ == "__main__":
    main()
