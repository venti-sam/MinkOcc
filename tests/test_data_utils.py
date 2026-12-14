import json

import numpy as np
import pytest

from minkocc.constants import IGNORE_LABEL, OCC3D_CLASSES, SKY_LABEL
from minkocc.data.sampler import SemiSupervisedBatchSampler
from minkocc.data.splits import labelled_mask, load_or_create_split, make_scene_split
from minkocc.data.supervision2d import (
    LEGACY_GSAM18_CLASSES,
    legacy_lut,
    load_label_map,
    save_label_map,
)


def _infos(n_scenes=50, frames=40):
    return [
        {"scene_name": f"scene-{s:04d}", "token": f"{s}-{f}", "timestamp": f}
        for s in range(n_scenes)
        for f in range(frames)
    ]


def test_split_is_scene_level_random_and_reproducible(tmp_path):
    infos = _infos()
    a = make_scene_split(infos, 0.1, seed=0)
    b = make_scene_split(infos, 0.1, seed=0)
    c = make_scene_split(infos, 0.1, seed=1)
    assert a == b and a["labelled_scenes"] != c["labelled_scenes"]
    assert a["num_labelled_frames"] >= 0.1 * len(infos)
    # Not simply the first scenes in time order (the old behaviour).
    assert a["labelled_scenes"] != [f"scene-{s:04d}" for s in range(5)]
    mask = labelled_mask(infos, a)
    for s in {i["scene_name"] for i in infos}:
        m = [mask[k] for k, i in enumerate(infos) if i["scene_name"] == s]
        assert all(m) or not any(m)
    path = tmp_path / "split.json"
    saved = load_or_create_split(str(path), infos, 0.1, 0)
    assert json.loads(path.read_text()) == saved == a
    with pytest.raises(ValueError):
        load_or_create_split(str(path), infos, 0.2, 0)


def test_sampler_modes():
    lab = np.arange(10)
    unl = np.arange(10, 100)
    s = SemiSupervisedBatchSampler(lab, unl, batch_size=2, mode="mixed", labelled_per_batch=1)
    batches = list(s)
    assert len(batches) == len(s) == 50
    assert all(b[0] < 10 and b[1] >= 10 for b in batches)
    s.configure("labelled")
    assert all(i < 10 for b in s for i in b)
    s.configure("all")
    flat = [i for b in s for i in b]
    assert sorted(flat) == list(range(100))
    s.set_epoch(1)
    assert [i for b in s for i in b] != flat


def test_sampler_ranks_are_disjoint():
    lab, unl = np.arange(8), np.arange(8, 64)
    r0 = SemiSupervisedBatchSampler(lab, unl, 2, rank=0, world_size=2, mode="all")
    r1 = SemiSupervisedBatchSampler(lab, unl, 2, rank=1, world_size=2, mode="all")
    a = {i for b in r0 for i in b}
    b = {i for b in r1 for i in b}
    assert not a & b and len(a | b) == 64


def test_legacy_label_space_mapping():
    lut = legacy_lut()
    idx = {n: i for i, n in enumerate(LEGACY_GSAM18_CLASSES)}
    assert lut[idx["sedan"]] == OCC3D_CLASSES.index("car")
    assert lut[idx["sky"]] == SKY_LABEL
    assert lut[idx["background"]] == IGNORE_LABEL
    assert lut[idx["highway"]] == OCC3D_CLASSES.index("driveable_surface")


def test_label_map_roundtrip_and_missing(tmp_path):
    label = np.arange(64, dtype=np.uint8).reshape(8, 8) % 17
    conf = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    path = tmp_path / "x.npz"
    save_label_map(str(path), label, conf)
    lab, c = load_label_map(str(path), "occ3d", (4, 4))
    np.testing.assert_array_equal(lab, label[1::2, 1::2])
    np.testing.assert_allclose(c, conf[1::2, 1::2], atol=1 / 255)
    assert load_label_map(str(tmp_path / "missing.npz"), "occ3d", (4, 4)) is None


def test_create_infos_leaves_out_scenes_with_missing_keyframes(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "create_infos.py"
    spec = importlib.util.spec_from_file_location("create_infos", script)
    create_infos = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(create_infos)

    def info(scene, frame):
        stem = f"{scene}-{frame}"
        return {
            "scene_name": scene,
            "lidar_path": f"samples/LIDAR_TOP/{stem}.bin",
            "cams": {"CAM_FRONT": {"path": f"samples/CAM_FRONT/{stem}.jpg"}},
            # Sweeps are read only with data.num_sweeps > 1, so they do not count.
            "sweeps": [{"path": f"sweeps/LIDAR_TOP/{stem}.bin"}],
        }

    infos = [info(scene, frame) for scene in ("scene-0001", "scene-0002") for frame in range(3)]
    for i in infos:
        for rel in create_infos.keyframe_paths(i):
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    (tmp_path / infos[4]["cams"]["CAM_FRONT"]["path"]).unlink()  # one image of scene-0002

    kept, missing = create_infos.drop_incomplete_scenes(infos, str(tmp_path))
    assert missing == {"scene-0002": 1}
    assert [i["scene_name"] for i in kept] == ["scene-0001"] * 3
