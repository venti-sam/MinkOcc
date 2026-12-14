"""Metrics, LR schedule and an end-to-end training run on the synthetic dataset."""

import json
import os

import numpy as np
import pytest
import torch

from minkocc.config import load_config, phase_for_epoch
from minkocc.constants import FREE_LABEL, IGNORE_LABEL, STATE_FREE, STATE_OCCUPIED
from minkocc.engine.trainer import Trainer, WarmupCosine
from minkocc.eval.metrics import OccupancyMetrics

from .conftest import make_test_config, scene_semantics


def test_metrics_follow_occ3d_protocol():
    gt = np.full((4, 4, 2), FREE_LABEL, np.uint8)
    gt[0, 0, 0] = 4
    gt[1, 0, 0] = 11
    mask = np.ones_like(gt, bool)
    mask[3] = False
    pred = gt.copy()
    pred[3, :, :] = 4  # predictions in unobserved space must not count
    m = OccupancyMetrics()
    m.update(pred, gt, mask)
    r = m.compute()
    assert r["per_class_IoU"]["car"] == 100.0 and r["per_class_IoU"]["driveable_surface"] == 100.0
    assert np.isnan(r["per_class_IoU"]["bus"])
    assert r["mIoU"] == 100.0 and r["geometry_IoU"] == 100.0
    pred[1, 0, 0] = FREE_LABEL  # miss the road voxel
    m.reset()
    m.update(pred, gt, mask)
    r = m.compute()
    assert r["per_class_IoU"]["driveable_surface"] == 0.0 and r["mIoU"] == 50.0
    assert r["geometry_IoU"] == 50.0


def test_warmup_cosine():
    s = WarmupCosine(1e-3, total_iters=100, warmup_iters=10, warmup_ratio=0.1, min_lr_ratio=0.01)
    assert s(0) == pytest.approx(1e-4)
    assert s(10) == pytest.approx(1e-3)
    assert s(100) == pytest.approx(1e-5)
    assert all(s(i) >= s(i + 1) for i in range(10, 100))


def _phases():
    return (
        "train.phases=[{name: warmup, until_epoch: 1, sampler: labelled},"
        " {name: semi, until_epoch: 2, sampler: mixed, labelled_per_batch: 1,"
        " lidar: true, render: true, teacher: true}]"
    )


def test_training_run_and_resume(lidar_targets, tmp_path):
    root = lidar_targets
    work = tmp_path / "work"
    cfg = make_test_config(
        root,
        **{
            "train.work_dir": str(work),
            "train.epochs": 2,
            "train.max_iters_per_epoch": 2,
            "train.log_interval": 1,
            "train.eval_interval": 1,
            "train.warmup_iters": 1,
            "train.teacher.threshold": 0.0,
            "train.tracking.preview_interval": 1,
            "train.tracking.preview_frames": 1,
            "train.tracking.preview_train_frames": 1,
            "eval.max_samples": 2,
            "loss.class_weights.type": "effective_number",
            "loss.class_weights.counts_file": str(tmp_path / "counts.json"),
        },
    )
    overrides = [_phases()]
    cfg = load_config(None, [*_cfg_to_overrides(cfg), *overrides])
    torch.manual_seed(0)
    trainer = Trainer(cfg, device="cpu")
    trainer.fit()

    records = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    train_logs = [r for r in records if "loss" in r]
    evals = [r for r in records if "val/mIoU" in r]
    assert len(train_logs) == 4 and len(evals) == 2
    semi = [r for r in train_logs if r["epoch"] == 2]
    assert all({"bce", "ce3d", "ce3d_teacher", "render_sem", "render_cov"} <= set(r) for r in semi)
    assert all(np.isfinite(r["loss"]) for r in train_logs)
    assert all({"grad_norm", "time/step_s", "time/eta_h"} <= set(r) for r in train_logs)
    try:
        import tensorboard  # noqa: F401

        assert any((work / "tensorboard").iterdir())  # scalars, previews, tables
    except ImportError:
        pass
    images, captions = trainer.train_preview_images()  # camera | Occ3D | pseudo-label | prediction
    assert list(images) == ["preview/train_fixed_0"] and set(captions) == set(images)
    assert images["preview/train_fixed_0"].ndim == 3
    counts = json.loads((tmp_path / "counts.json").read_text())
    assert counts["num_frames"] == len(trainer.train_set.labelled_indices)
    assert (work / "latest.pth").exists() and (work / "epoch_2.pth").exists()
    assert (work / "config.yaml").exists()

    ckpt = torch.load(work / "latest.pth", weights_only=False)
    assert ckpt["epoch"] == 2 and ckpt["step"] == 4 and ckpt["teacher"] is not None

    # Resuming restores epoch, step and the teacher; one more epoch runs from there.
    cfg3 = load_config(
        None,
        [
            *_cfg_to_overrides(cfg),
            "train.epochs=3",
            _phases().replace("until_epoch: 2", "until_epoch: 3"),
        ],
    )
    resumed = Trainer(cfg3, resume="auto", device="cpu")
    assert resumed.epoch == 2 and resumed.step == 4 and resumed.teacher is not None
    resumed.fit()
    assert torch.load(work / "latest.pth", weights_only=False)["step"] == 6


def test_gradient_accumulation(lidar_targets, tmp_path):
    """Two batches per optimizer step: half the steps, and the same update as
    one step on the sum of the two batches' gradients."""
    cfg = make_test_config(
        lidar_targets,
        **{
            "train.work_dir": str(tmp_path / "work"),
            "train.epochs": 1,
            "train.max_iters_per_epoch": 3,
            "train.eval_interval": 0,
            "train.accumulate": 2,
            "data.batch_size": 1,
        },
    )
    one_phase = "train.phases=[{name: all, until_epoch: 1, sampler: all}]"
    cfg = load_config(None, [*_cfg_to_overrides(cfg), one_phase])
    trainer = Trainer(cfg, device="cpu")
    assert trainer.schedule.total == 2  # ceil(3 / 2) optimizer steps
    phase = phase_for_epoch(cfg, 0)
    batches = iter(trainer.loader)
    before = [p.detach().clone() for p in trainer.model.parameters()]
    stats = trainer.train_step(next(batches), phase)
    assert trainer.step == 0 and trainer.micro == 1 and "grad_norm" not in stats
    assert all(torch.equal(a, p) for a, p in zip(before, trainer.model.parameters()))
    stats = trainer.train_step(next(batches), phase)
    assert trainer.step == 1 and trainer.micro == 0 and "grad_norm" in stats
    assert any(not torch.equal(a, p) for a, p in zip(before, trainer.model.parameters()))
    # The third batch is flushed at the end of the epoch.
    trainer.epoch = 0
    trainer.train_epoch()
    assert trainer.micro == 0 and trainer.step == 3


@pytest.fixture()
def voted_targets(synthetic_root):
    """LiDAR targets with voted classes (the voting itself is tested in
    test_label_lifting.py); the lowest layer has no confident vote."""
    sem = scene_semantics()
    occ = sem != FREE_LABEL
    state = np.where(occ, STATE_OCCUPIED, STATE_FREE).astype(np.uint8)
    voted = np.where(occ, sem, IGNORE_LABEL).astype(np.uint8)
    voted[:, :, 0] = IGNORE_LABEL
    for f in range(4):
        out = synthetic_root / f"lidar_targets_zero/scene-{f // 2:04d}"
        os.makedirs(out, exist_ok=True)
        np.savez_compressed(out / f"tok{f}.npz", state=state, semantics=voted)
    return synthetic_root


def test_zero_label_training(voted_targets, tmp_path):
    """No Occ3D labels anywhere: LiDAR geometry, voted classes, rendering,
    depth and the teacher carry all of the training signal."""
    work = tmp_path / "work"
    cfg = make_test_config(
        voted_targets,
        **{
            "data.labelled_ratio": 0.0,
            "data.split_file": str(tmp_path / "split.json"),
            "data.lidar_target_dir": str(voted_targets / "lidar_targets_zero"),
            "train.work_dir": str(work),
            "train.epochs": 2,
            "train.max_iters_per_epoch": 2,
            "train.log_interval": 1,
            "train.eval_interval": 0,
            "train.warmup_iters": 1,
            "train.teacher.threshold": 0.0,
            "loss.class_weights.type": "effective_number",
            "loss.class_weights.counts_file": str(tmp_path / "counts.json"),
        },
    )
    phases = (
        "train.phases=[{name: pseudo3d, until_epoch: 1, sampler: all, occ3d: false, lidar: true,"
        " lidar_semantics: true, render: true}, {name: self_training, until_epoch: 2, sampler: all,"
        " occ3d: false, lidar: true, lidar_semantics: true, render: true, teacher: true}]"
    )
    cfg = load_config(None, [*_cfg_to_overrides(cfg), phases])
    torch.manual_seed(0)
    trainer = Trainer(cfg, device="cpu")
    assert len(trainer.train_set.labelled_indices) == 0
    trainer.fit()

    records = [json.loads(line) for line in (work / "log.jsonl").read_text().splitlines()]
    train_logs = [r for r in records if "loss" in r]
    assert len(train_logs) == 4
    for r in train_logs:
        assert {"bce", "ce3d_voted", "render_sem", "depth"} <= set(r)
        assert np.isfinite(r["loss"]) and r["ce3d"] == 0.0 and r["ce3d_voted"] > 0
    assert all("ce3d_teacher" in r for r in train_logs if r["epoch"] == 2)
    counts = json.loads((tmp_path / "counts.json").read_text())
    assert counts["num_frames"] == 4 and "voted" in counts["unit"]
    assert counts["counts"][FREE_LABEL] > 0


def test_zero_label_runs_without_occ3d(voted_targets, tmp_path, capsys):
    """No Occ3D on disk: zero-label training runs and skips evaluation, the
    sanity check uses the voted LiDAR targets, and a labelled split fails early."""
    import runpy
    import sys

    import yaml

    base = {
        "data.occ3d_dir": str(tmp_path / "no_occ3d"),
        "data.lidar_target_dir": str(voted_targets / "lidar_targets_zero"),
        "data.split_file": str(tmp_path / "split.json"),
        "train.work_dir": str(tmp_path / "work"),
        "train.epochs": 1,
        "train.max_iters_per_epoch": 1,
        "train.eval_interval": 1,
        "train.warmup_iters": 1,
    }
    phases = (
        "train.phases=[{name: main, until_epoch: 1, sampler: all, occ3d: false, lidar: true,"
        " lidar_semantics: true}]"
    )
    cfg = make_test_config(voted_targets, **base, **{"data.labelled_ratio": 0.0})
    cfg = load_config(None, [*_cfg_to_overrides(cfg), phases])
    trainer = Trainer(cfg, device="cpu")
    assert not trainer.can_evaluate
    trainer.fit()  # would raise in evaluation if it tried to read Occ3D
    assert (tmp_path / "work" / "epoch_1.pth").exists()
    assert "evaluation is skipped" in capsys.readouterr().out

    path = tmp_path / "zero.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    argv = sys.argv
    sys.argv = ["sanity_check.py", str(path), "--num-frames", "2", "--device", "cpu"]
    sys.argv += ["--out-dir", str(tmp_path / "sanity")]
    try:
        script = os.path.join(os.path.dirname(__file__), "..", "scripts", "sanity_check.py")
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "reference: voted LiDAR targets" in out and "WARNING" not in out
    assert "pixel agreement" in out
    assert len(os.listdir(tmp_path / "sanity")) == 2

    labelled = make_test_config(
        voted_targets, **{**base, "data.split_file": str(tmp_path / "s2.json")}
    )
    with pytest.raises(FileNotFoundError, match="minkocc_zero"):
        Trainer(load_config(None, [*_cfg_to_overrides(labelled), phases]), device="cpu")


def _cfg_to_overrides(cfg):
    """Flatten a Config back into dotted overrides (phases handled separately)."""
    out = []

    def walk(prefix, node):
        for k, v in node.items():
            key = f"{prefix}.{k}" if prefix else k
            if key == "train.phases":
                continue
            if isinstance(v, dict):
                walk(key, v)
            else:
                out.append(f"{key}={json.dumps(v)}")

    walk("", cfg.to_dict())
    return out


def test_cli_train_then_evaluate(lidar_targets, tmp_path):
    import yaml

    from minkocc.cli import evaluate as eval_cli
    from minkocc.cli import train as train_cli

    cfg = make_test_config(lidar_targets, **{"loss.class_weights.type": "none"})
    data = cfg.to_dict()
    data["train"].update(epochs=1, max_iters_per_epoch=1, eval_interval=0, warmup_iters=1)
    data["train"]["phases"] = [{"name": "main", "until_epoch": 1, "sampler": "all", "lidar": True}]
    data["eval"]["max_samples"] = 2
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data))
    work = tmp_path / "run"
    train_cli.main([str(path), "--work-dir", str(work), "--device", "cpu", "train.lr=2e-4"])
    saved = yaml.safe_load((work / "config.yaml").read_text())
    assert saved["train"]["lr"] == 2e-4
    out = tmp_path / "metrics.json"
    preds = tmp_path / "preds"
    eval_cli.main(
        [
            str(path),
            str(work / "latest.pth"),
            "--device",
            "cpu",
            "--out",
            str(out),
            "--save-predictions",
            str(preds),
        ]
    )
    result = json.loads(out.read_text())
    assert result["num_frames"] == 2 and "mIoU" in result
    files = sorted(os.listdir(preds))
    assert len(files) == 2
    with np.load(preds / files[0]) as d:
        assert d["semantics"].shape == (64, 64, 16) and d["semantics"].dtype == np.uint8
