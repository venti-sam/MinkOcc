"""Create MinkOcc info files from nuScenes (needs ``pip install -e .[data]``).

    python scripts/create_infos.py --root data/nuscenes --version v1.0-trainval
    python scripts/create_infos.py --root data/nuscenes --version v1.0-mini
    python scripts/create_infos.py --root data/nuscenes --skip-missing   # partial download

Writes ``minkocc_infos_{train,val}.pkl`` (``minkocc_infos_mini_{train,val}.pkl``
for mini) next to the dataset. One record per keyframe, every pose a 4x4
column-vector matrix ``dst_from_src``:

    token, scene_name, scene_token, timestamp (us)
    lidar_path            relative to the root
    lidar2ego, ego2global (ego pose at the LiDAR timestamp)
    sweeps                [{path, lidar_from_sweep, time_lag (s)}], newest first
    cams[name]            {path, intrinsics (3x3), cam2ego, lidar_from_cam}
                          lidar_from_cam is motion-compensated to the LiDAR time
    annotations           [{instance_token, category, translation, size (w, l, h),
                            rotation (w, x, y, z), num_lidar_pts}] in the global frame
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
from tqdm import tqdm

from minkocc.constants import CAMERA_NAMES
from minkocc.geometry import invert_pose, make_pose, quaternion_to_matrix


def _pose(record: dict) -> np.ndarray:
    return make_pose(quaternion_to_matrix(record["rotation"]), record["translation"])


def _sensor_to_global(nusc, sd_token: str) -> np.ndarray:
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    return _pose(ego) @ _pose(cs)


def _rel(path: str, root: str) -> str:
    return os.path.relpath(path, root)


def make_info(nusc, sample: dict, root: str, max_sweeps: int) -> dict:
    lidar_token = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", lidar_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    lidar2ego, ego2global = _pose(cs), _pose(ego)
    global_from_lidar = ego2global @ lidar2ego
    lidar_from_global = invert_pose(global_from_lidar)
    scene = nusc.get("scene", sample["scene_token"])
    info = {
        "token": sample["token"],
        "scene_name": scene["name"],
        "scene_token": scene["token"],
        "timestamp": sample["timestamp"],
        "lidar_path": _rel(nusc.get_sample_data_path(lidar_token), root),
        "lidar2ego": lidar2ego,
        "ego2global": ego2global,
        "sweeps": [],
        "cams": {},
        "annotations": [],
    }
    # Previous non-key sweeps, newest first, expressed in the keyframe LiDAR frame.
    prev = sd["prev"]
    while prev and len(info["sweeps"]) < max_sweeps:
        s = nusc.get("sample_data", prev)
        info["sweeps"].append(
            {
                "path": _rel(nusc.get_sample_data_path(prev), root),
                "lidar_from_sweep": lidar_from_global @ _sensor_to_global(nusc, prev),
                "time_lag": (sample["timestamp"] - s["timestamp"]) * 1e-6,
            }
        )
        prev = s["prev"]
    for cam in CAMERA_NAMES:
        token = sample["data"][cam]
        csd = nusc.get("sample_data", token)
        ccs = nusc.get("calibrated_sensor", csd["calibrated_sensor_token"])
        info["cams"][cam] = {
            "path": _rel(nusc.get_sample_data_path(token), root),
            "intrinsics": np.asarray(ccs["camera_intrinsic"], dtype=np.float64),
            "cam2ego": _pose(ccs),
            # camera -> ego (camera time) -> global -> LiDAR (LiDAR time)
            "lidar_from_cam": lidar_from_global @ _sensor_to_global(nusc, token),
        }
    for ann_token in sample["anns"]:
        a = nusc.get("sample_annotation", ann_token)
        info["annotations"].append(
            {
                "instance_token": a["instance_token"],
                "category": a["category_name"],
                "translation": list(a["translation"]),
                "size": list(a["size"]),
                "rotation": list(a["rotation"]),
                "num_lidar_pts": a["num_lidar_pts"],
            }
        )
    return info


def keyframe_paths(info: dict) -> list[str]:
    """Files every configuration reads for a frame: the LiDAR sweep and the six images."""
    return [info["lidar_path"]] + [cam["path"] for cam in info["cams"].values()]


def drop_incomplete_scenes(infos: list[dict], root: str) -> tuple[list[dict], dict[str, int]]:
    """Keep the scenes whose keyframe files are all under ``root``.

    Returns the kept infos and ``{scene_name: missing file count}`` for the
    others. A scene goes as a whole: the LiDAR targets are accumulated over
    all of its frames, and a scene with holes would give thinner targets.
    """
    missing: dict[str, int] = {}
    for info in infos:
        n = sum(not os.path.exists(os.path.join(root, p)) for p in keyframe_paths(info))
        if n:
            missing[info["scene_name"]] = missing.get(info["scene_name"], 0) + n
    return [i for i in infos if i["scene_name"] not in missing], missing


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", default="data/nuscenes")
    parser.add_argument(
        "--version", default="v1.0-trainval", choices=["v1.0-trainval", "v1.0-mini"]
    )
    parser.add_argument("--out-dir", default=None, help="default: --root")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="leave out the scenes whose keyframe files are not on disk (a partial "
        "download); rerun once the rest has arrived",
    )
    args = parser.parse_args()

    from nuscenes import NuScenes
    from nuscenes.utils import splits

    nusc = NuScenes(version=args.version, dataroot=args.root, verbose=True)
    if args.version == "v1.0-mini":
        names, prefix = {"train": splits.mini_train, "val": splits.mini_val}, "minkocc_infos_mini"
    else:
        names, prefix = {"train": splits.train, "val": splits.val}, "minkocc_infos"
    out_dir = args.out_dir or args.root
    os.makedirs(out_dir, exist_ok=True)
    scene_split = {name: split for split, scenes in names.items() for name in scenes}
    infos = {"train": [], "val": []}
    for sample in tqdm(nusc.sample, desc="samples"):
        name = nusc.get("scene", sample["scene_token"])["name"]
        split = scene_split.get(name)
        if split is not None:
            infos[split].append(make_info(nusc, sample, args.root, args.max_sweeps))
    for split, items in infos.items():
        items.sort(key=lambda i: (i["scene_name"], i["timestamp"]))
        kept, missing = drop_incomplete_scenes(items, args.root)
        if missing and not args.skip_missing:
            raise SystemExit(
                f"{split}: {sum(missing.values())} keyframe files of {len(missing)} scenes are "
                f"not under {args.root} (first: {sorted(missing)[0]}). Finish the download, or "
                "pass --skip-missing to leave those scenes out."
            )
        if missing:
            scenes = len({i["scene_name"] for i in items})
            print(
                f"{split}: left out {len(missing)} of {scenes} scenes "
                f"({len(items) - len(kept)} frames) with missing files"
            )
            items = kept
        path = os.path.join(out_dir, f"{prefix}_{split}.pkl")
        with open(path, "wb") as f:
            pickle.dump(
                {"infos": items, "metadata": {"version": args.version, "schema": "minkocc-2"}}, f
            )
        print(f"{split}: {len(items)} frames -> {path}")


if __name__ == "__main__":
    main()
