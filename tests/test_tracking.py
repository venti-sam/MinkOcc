"""Experiment tracking: bird's-eye pictures, log.jsonl, TensorBoard and W&B (offline)."""

import json

import numpy as np
import pytest

from minkocc.config import load_config
from minkocc.constants import FREE_LABEL, OCC3D_CLASSES
from minkocc.engine.tracking import NO_CLASS, Tracker, bev_image, wandb_logged_in

CAR = OCC3D_CLASSES.index("car")
PALETTE = np.array([[10 * i, 5 * i, 255 - 10 * i] for i in range(len(OCC3D_CLASSES))], np.uint8)


def test_bev_shows_the_top_class_front_up_left_left():
    sem = np.full((10, 8, 4), FREE_LABEL, np.uint8)
    sem[9, 7, 3] = CAR  # front-most row, left-most column, top voxel
    sem[0, 0, 0] = NO_CLASS  # back right, bottom: grey and dark
    sem[9, 7, 0] = 0  # under the car: hidden
    img = bev_image(sem, PALETTE, FREE_LABEL, scale=1)
    assert img.shape == (10, 8, 3)
    assert (img[0, 0] == PALETTE[CAR]).all()  # x forward -> up, y left -> left
    assert img[9, 7].max() < 150 and len(set(img[9, 7].tolist())) == 1  # grey, darker when low
    assert (img[5, 1] == 48).all()  # empty column
    known = np.ones((10, 8), bool)
    known[4] = False
    assert (bev_image(sem, PALETTE, FREE_LABEL, scale=1, known=known)[5, 1] == 24).all()


def test_bev_fades_what_is_not_scored():
    sem = np.full((10, 10, 4), FREE_LABEL, np.uint8)  # the ego marker covers rows 3-6
    sem[0, 0, 3] = CAR  # unscored, above a scored voxel: the scored one is drawn
    sem[0, 0, 0] = CAR
    sem[1, 1, 3] = CAR  # unscored only: faded
    sem[2, 2, 3] = CAR  # scored: full colour
    scored = np.zeros(sem.shape, bool)  # nothing else scored
    scored[0, 0, 0] = scored[2, 2, 3] = True
    img = bev_image(sem, PALETTE, FREE_LABEL, scale=1, scored=scored)[::-1, ::-1]  # back to x, y
    full, faded = img[2, 2].astype(int), img[1, 1].astype(int)
    assert (full == PALETTE[CAR]).all()
    assert (np.abs(faded - (0.35 * PALETTE[CAR] + 0.65 * 48)) <= 1).all()
    assert img[0, 0].max() < PALETTE[CAR].max()  # the low scored voxel, shaded darker


def _cfg(tmp_path, **tracking):
    overrides = [f"train.work_dir={tmp_path}"] + [
        f"train.tracking.{k}={v}" for k, v in tracking.items()
    ]
    return load_config(None, overrides)


def test_tracker_writes_jsonl_and_tensorboard(tmp_path):
    pytest.importorskip("tensorboard")
    t = Tracker(_cfg(tmp_path), str(tmp_path), meta={"git_commit": "abc"})
    t.log({"epoch": 1, "step": 3, "loss": 0.5, "note": "text"}, 3, section="train")
    t.images({"preview/x": np.zeros((8, 8, 3), np.uint8)}, 3)
    t.table("val/per_class", ["class", "IoU"], [["car", 12.5]], 3)
    t.close()
    record = json.loads((tmp_path / "log.jsonl").read_text())
    assert record == {"epoch": 1, "step": 3, "loss": 0.5, "note": "text"}
    assert list((tmp_path / "tensorboard").glob("events.out.tfevents.*"))
    off = Tracker(_cfg(tmp_path), str(tmp_path), enabled=False)
    off.log({"loss": 1.0}, 4)
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 1


def test_wandb_offline_run_resumes_the_same_run(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_SILENT", "true")
    cfg = _cfg(tmp_path, wandb_project="test", wandb_mode="offline", tensorboard=False)
    t = Tracker(cfg, str(tmp_path), meta={"config": "configs/x.yaml"})
    t.log({"step": 1, "loss": 0.5}, 1, section="train")
    t.close()
    run_id = (tmp_path / "wandb_run_id").read_text()
    assert list((tmp_path / "wandb").glob(f"offline-run-*-{run_id}"))
    again = Tracker(cfg, str(tmp_path), resumed=True)
    again.close()
    assert (tmp_path / "wandb_run_id").read_text() == run_id
    fresh = Tracker(cfg, str(tmp_path))  # a new run in the same work_dir: a new W&B run
    fresh.close()
    assert (tmp_path / "wandb_run_id").read_text() != run_id


def test_wandb_login_is_found_in_netrc(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.example-wandb.test")
    path = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(path))
    assert not wandb_logged_in()
    path.write_text("machine api.example-wandb.test\n  login user\n  password test-key-not-real\n")
    path.chmod(0o600)
    assert wandb_logged_in()
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.other.test")  # a login for another server
    assert not wandb_logged_in()
    monkeypatch.setenv("WANDB_API_KEY", "test-key-not-real")
    path.unlink()
    assert wandb_logged_in()


def test_val_loader_keeps_whole_scenes(synthetic_root):
    from minkocc.eval import build_val_loader

    from .conftest import make_test_config

    cfg = make_test_config(synthetic_root)
    full = build_val_loader(cfg).dataset
    every = build_val_loader(cfg, scene_stride=2).dataset
    infos = full.dataset.infos
    scenes = sorted({infos[i]["scene_name"] for i in full.indices})
    kept = {infos[i]["scene_name"] for i in every.indices}
    assert kept == set(scenes[::2])
    assert len(every.indices) == sum(infos[i]["scene_name"] in kept for i in full.indices)
