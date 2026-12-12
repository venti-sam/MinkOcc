"""The class list is a config: rules, defaults, and a toy list through the whole pipeline."""

import ast
import pathlib

import numpy as np
import pytest
import torch

from minkocc.config import NeuralMapConfig, PhaseConfig, load_config
from minkocc.constants import IGNORE_LABEL, OCC3D_CLASSES, SKY_LABEL
from minkocc.data import NuScenesOccDataset, collate
from minkocc.data.pseudo_labels import phrase_to_label, prompt_groups, prompt_table
from minkocc.data.supervision2d import legacy_lut
from minkocc.eval.metrics import OccupancyMetrics
from minkocc.eval.rayiou import RayIoU
from minkocc.geometry import intrinsics_to_4x4
from minkocc.label_lifting import VoteConfig, make_view, movable_points, view_votes
from minkocc.losses import Objective, compute_lidar_class_counts
from minkocc.models import EMATeacher, MinkOcc
from minkocc.models.minkocc import dense_prediction
from minkocc.neural_map import NeuralMap, Observation, frame_observation
from minkocc.targets import build_targets
from minkocc.taxonomy import OCC3D, Taxonomy

from .conftest import CAR, GRID, ROAD, WALL, make_test_config

ROOT = pathlib.Path(__file__).resolve().parents[1]

# car, road, wall are 0, 1, 2; free is 3
TOY = Taxonomy(
    names=("car", "road", "wall", "free"),
    movable=("car",),
    prompts={"car": ("car", "van"), "road": ("road",), "wall": ("wall",), "sky": ("sky",)},
)


def test_default_is_occ3d():
    cfg = load_config(None)
    assert cfg.classes == OCC3D == Taxonomy()
    assert OCC3D.names == OCC3D_CLASSES and OCC3D.num_classes == 18
    assert OCC3D.free_label == 17 and OCC3D.num_occupied == 17
    assert OCC3D.movable_mask().sum() == 8 and OCC3D.movable_mask()[OCC3D.index("car")]
    assert OCC3D.palette().shape == (18, 3)
    # What the lifting used before the list was configurable: 17 voted classes, and
    # bicycle, bus, car, construction vehicle, motorcycle, pedestrian, trailer, truck.
    assert VoteConfig().num_classes == 17
    assert VoteConfig().movable == (2, 3, 4, 5, 6, 7, 9, 10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"names": ("car", "road")},  # free must be last
        {"names": ("free",)},  # needs an occupied class
        {"names": ("car", "car", "free")},
        {"names": ("car", "sky", "free")},  # sky is a 2D label
        {"names": tuple(f"c{i}" for i in range(254)) + ("free",)},  # 255 classes
        {"names": ("car", "free"), "movable": ("bus",), "prompts": {}},
        {"names": ("car", "free"), "movable": ("free",), "prompts": {}},
        {"names": ("car", "free"), "movable": ("car", "car"), "prompts": {}},
        {"names": ("car", "free"), "movable": (), "prompts": {"bus": ("bus",)}},
        {"names": ("car", "free"), "movable": (), "prompts": {"car": ()}},
        {"names": ("car", "free"), "movable": (), "prompts": {"car": ("",)}},
    ],
)
def test_taxonomy_rejects_bad_lists(kwargs):
    with pytest.raises(ValueError):
        Taxonomy(**kwargs)


def test_taxonomy_from_yaml_and_old_key():
    cfg = load_config(
        None,
        [
            "classes.names=[car, road, free]",
            "classes.movable=[car]",
            "classes.prompts={car: [car], road: [road], sky: [sky]}",
        ],
    )
    assert cfg.classes.num_classes == 3 and cfg.classes.free_label == 2
    assert cfg.classes.prompts["road"] == ("road",)
    assert cfg.to_dict()["classes"]["names"] == ["car", "road", "free"]
    with pytest.raises(KeyError):  # the class count is read from the list now
        load_config(None, ["model.num_classes=3"])
    with pytest.raises(ValueError):  # default prompts name classes that are gone
        load_config(None, ["classes.names=[car, road, free]", "classes.movable=[car]"])


def test_palette_for_other_lists():
    p = TOY.palette()
    assert p.shape == (4, 3) and len({tuple(c) for c in p}) == 4


def test_pseudo_label_prompts_follow_the_list():
    assert [p for p, _ in prompt_table(TOY)] == ["car", "van", "road", "wall", "sky"]
    assert [label for _, label in prompt_table(TOY)] == [0, 0, 1, 2, SKY_LABEL]
    assert prompt_groups(TOY, 2) == [["car", "van"], ["road", "wall"], ["sky"]]
    assert phrase_to_label("Van.", TOY) == 0 and phrase_to_label("sky", TOY) == SKY_LABEL
    assert phrase_to_label("traffic cone", TOY) == IGNORE_LABEL
    # The legacy label space maps by name: only classes the list has survive.
    lut = legacy_lut(TOY)
    assert lut[4] == 0 and lut[17] == SKY_LABEL  # "sedan" is a car
    assert lut[3] == IGNORE_LABEL  # "bus": the list has none
    assert (lut[(lut != IGNORE_LABEL) & (lut != SKY_LABEL)] < TOY.num_occupied).all()


def test_lifting_votes_only_for_the_lists_classes():
    k = np.array([[10.0, 0, 9.5], [0, 10.0, 9.5], [0, 0, 1]])
    pts = torch.tensor([[0.0, 0.0, 5.0], [5.0, 0.0, 10.0]])
    cfg = VoteConfig.for_classes(TOY)
    assert cfg.num_classes == 3 and cfg.movable == (0,)
    for label, expect in ((0, [0, 1]), (3, [])):  # class 3 is "free" here: nobody votes it
        view = make_view(
            intrinsics_to_4x4(k), np.full((20, 20), label, np.uint8), np.ones((20, 20))
        )
        idx, _, _ = view_votes(pts, view, pts, cfg)
        assert sorted(idx.tolist()) == expect
    votes = torch.tensor([[2.0, 0, 0], [0, 1.0, 0], [0, 0, 0]])
    assert movable_points(votes, cfg).tolist() == [True, False, False]


def test_class_counts_use_the_last_class_as_free(tmp_path):
    state = np.array([[[1, 0, 255]]], np.uint8)
    sem = np.array([[[1, 255, 255]]], np.uint8)
    np.savez(tmp_path / "t.npz", state=state, semantics=sem)
    counts = compute_lidar_class_counts([str(tmp_path / "t.npz")], 4)["counts"]
    assert counts == [0.0, 1.0, 0.0, 1.0]  # one road voxel, one free voxel


def test_metrics_and_rayiou_name_the_lists_classes():
    m = OccupancyMetrics(TOY)
    gt = torch.tensor([0, 1, 2, 3, 3])
    m.update(gt, gt, mask_camera=torch.ones(5, dtype=torch.bool))
    out = m.compute()
    assert list(out["per_class_IoU"]) == ["car", "road", "wall"] and out["mIoU"] == 100.0
    r = RayIoU(GRID, TOY)
    assert r.num_classes == 4 and r.free_label == 3 and r.counts.shape[1] == 4


def _toy_batch(root):
    """The synthetic scene, its Occ3D ids translated to the toy list."""
    cfg = make_test_config(
        root,
        **{
            "classes.names": "[car, road, wall, free]",
            "classes.movable": "[car]",
            "classes.prompts": "{car: [car, van], road: [road], wall: [wall], sky: [sky]}",
        },
    )
    ds = NuScenesOccDataset(cfg, "train", augment=False, load_sup2d=True)
    batch = collate([ds[int(ds.labelled_indices[0])], ds[int(ds.unlabelled_indices[0])]])
    lut = np.full(256, IGNORE_LABEL, np.uint8)
    lut[[CAR, ROAD, WALL]] = [0, 1, 2]
    lut[OCC3D.free_label] = TOY.free_label
    lut[SKY_LABEL] = SKY_LABEL
    lut_t = torch.from_numpy(lut)
    for b in range(2):
        if bool(batch["has_occ3d"][b]):
            batch["occ3d_semantics"][b] = lut_t[batch["occ3d_semantics"][b].long()]
    batch["sup2d_label"] = lut_t[batch["sup2d_label"].long()]
    assert int(batch["occ3d_semantics"][1].unique()) == TOY.free_label  # the unlabelled frame
    return cfg, batch


def test_toy_list_through_model_losses_teacher_and_map(synthetic_root):
    cfg, batch = _toy_batch(synthetic_root)
    assert cfg.classes == TOY
    model = MinkOcc(cfg)
    model.train()
    phase = PhaseConfig(occ3d=True, lidar=True, render=True)
    targets = build_targets(
        batch, phase, cfg.data.ignore_unobserved, free_label=cfg.classes.free_label
    )
    out = model(batch, occupied_target=targets.occupied)
    assert out.logits.shape[1] == 4
    known = targets.semantics[targets.semantics != IGNORE_LABEL]
    assert len(known) and int(known.max()) <= TOY.free_label

    losses = Objective(cfg, GRID, class_weight=None)(out, batch, targets, phase)
    assert {"bce", "ce3d", "render_sem", "render_cov"} <= set(losses)
    for name, value in losses.items():
        assert torch.isfinite(value), name
    assert losses["render_sem"] > 0 and losses["ce3d"] > 0
    sum(losses.values()).backward()

    model.eval()
    with torch.no_grad():
        out = model(batch)
    dense = dense_prediction(out, GRID.shape)
    assert int(dense.max()) <= TOY.free_label
    c = out.coords[
        ((out.coords[:, 1:] >= 0) & (out.coords[:, 1:] < torch.tensor(GRID.shape))).all(1)
    ]
    seen = torch.zeros(dense.shape, dtype=torch.bool)
    seen[c[:, 0], c[:, 1], c[:, 2], c[:, 3]] = True
    assert (~seen).any() and (dense[~seen] == TOY.free_label).all()  # unpredicted = free

    pseudo = EMATeacher(model).pseudo_labels(batch, 0.0, GRID.shape)
    assert ((pseudo == IGNORE_LABEL) | (pseudo < TOY.free_label)).all()

    nm = NeuralMapConfig(stochastic=False)
    obs = frame_observation(out, 0, GRID, nm)
    assert set(obs.label.unique().tolist()) <= {0, 1, 2, 3, IGNORE_LABEL}
    amap = NeuralMap(GRID, nm, classes=TOY)
    eye = torch.eye(4, dtype=torch.float64)
    car = torch.full(GRID.shape, IGNORE_LABEL, dtype=torch.uint8)
    car[10, 10, 3] = 0  # a car; the list says it moves, so the map forgets it
    road = car.clone()
    road[10, 10, 3] = 1
    for label, kept in ((car, False), (road, True)):
        amap.reset()
        var = torch.full(GRID.shape, nm.init_var)
        var[label != IGNORE_LABEL] = 0.1
        amap.update(Observation(label.clone(), var), eye, 0.0)
        amap.update(
            Observation(torch.full_like(label, IGNORE_LABEL), torch.full_like(var, 1.0)), eye, 10.0
        )
        fused, _ = amap.read(eye)
        assert (int(fused[10, 10, 3]) != IGNORE_LABEL) == kept


# ---------------------------------------------------------------------------
# Guard: the pipeline reads the class list from the config, not from constants.
# ---------------------------------------------------------------------------

OCC3D_ONLY = {"FREE_LABEL", "NUM_CLASSES", "OCC3D_CLASSES", "OCC3D_COLORS"}
# Code that is about Occ3D itself: its class ids are the point.
OCC3D_SPECIFIC = {
    "minkocc/constants.py",
    "minkocc/taxonomy.py",  # holds the defaults
    "scripts/benchmark.py",  # a synthetic scene in Occ3D classes (refuses other lists)
    "scripts/compare_targets_with_occ3d.py",  # compares with Occ3D's own labels
}


def test_pipeline_does_not_hard_code_occ3d_classes():
    offenders = []
    for path in [*ROOT.glob("minkocc/**/*.py"), *ROOT.glob("scripts/*.py")]:
        rel = path.relative_to(ROOT).as_posix()
        if rel in OCC3D_SPECIFIC:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Name) and node.id in OCC3D_ONLY:
                offenders.append(f"{rel}:{node.lineno} {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in OCC3D_ONLY:
                offenders.append(f"{rel}:{node.lineno} {node.attr}")
            elif isinstance(node, ast.ImportFrom):
                offenders += [
                    f"{rel}:{node.lineno} {a.name}" for a in node.names if a.name in OCC3D_ONLY
                ]
    assert not offenders, "use cfg.classes (minkocc/taxonomy.py) instead:\n" + "\n".join(offenders)
