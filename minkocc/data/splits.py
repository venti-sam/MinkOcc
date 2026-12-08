"""Fixed, random, scene-level labelled/unlabelled splits saved to disk.

Whole scenes are labelled (annotators label sequences, and splitting inside a
scene would leak near-duplicate frames across the split). Scenes are drawn in
a seeded random order until the labelled frames reach the requested ratio.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict

import numpy as np

SPLIT_VERSION = 1


def make_scene_split(infos: list[dict], ratio: float, seed: int) -> dict:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    frames: OrderedDict[str, list[str]] = OrderedDict()
    for info in infos:
        frames.setdefault(info["scene_name"], []).append(info["token"])
    scenes = sorted(frames)
    order = np.random.default_rng(seed).permutation(len(scenes))
    total = sum(len(v) for v in frames.values())
    target = ratio * total
    labelled, count = [], 0
    for i in order:
        if count >= target:
            break
        labelled.append(scenes[i])
        count += len(frames[scenes[i]])
    labelled.sort()
    return {
        "version": SPLIT_VERSION,
        "ratio": ratio,
        "seed": seed,
        "num_scenes": len(scenes),
        "num_frames": total,
        "num_labelled_frames": count,
        "labelled_scenes": labelled,
    }


def save_split(split: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(split, f, indent=2)
    os.replace(tmp, path)


def load_or_create_split(path: str, infos: list[dict], ratio: float, seed: int) -> dict:
    """Load the split at ``path``; create and save it if it does not exist.

    Raises if an existing file was made with a different ratio or seed, so a
    config change cannot silently reuse a stale split.
    """
    if ratio >= 1.0:
        return {
            "ratio": 1.0,
            "seed": seed,
            "labelled_scenes": sorted({i["scene_name"] for i in infos}),
        }
    if ratio <= 0.0:  # zero-label training: no Occ3D labels at all
        return {"ratio": 0.0, "seed": seed, "labelled_scenes": []}
    if os.path.exists(path):
        with open(path) as f:
            split = json.load(f)
        if abs(split["ratio"] - ratio) > 1e-9 or split["seed"] != seed:
            raise ValueError(
                f"split file {path} has ratio={split['ratio']}, seed={split['seed']} "
                f"but the config asks for ratio={ratio}, seed={seed}"
            )
        return split
    split = make_scene_split(infos, ratio, seed)
    save_split(split, path)
    return split


def labelled_mask(infos: list[dict], split: dict) -> np.ndarray:
    scenes = set(split["labelled_scenes"])
    return np.array([info["scene_name"] in scenes for info in infos], dtype=bool)
