import glob
import os

import pytest
import torch

from minkocc.config import load_config
from minkocc.constants import IGNORE_LABEL, OCC3D_CLASSES, SKY_LABEL
from minkocc.data.pseudo_labels import downsample_masks, merge_detections, phrase_to_label
from minkocc.taxonomy import OCC3D

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def test_prompts_cover_every_class_but_others_and_free():
    covered = set(OCC3D.prompts) - {"sky"}
    assert covered == set(OCC3D_CLASSES) - {"others", "free"}


def test_phrase_mapping():
    car = OCC3D_CLASSES.index("car")
    assert phrase_to_label("car", OCC3D) == car and phrase_to_label("Car.", OCC3D) == car
    assert phrase_to_label("cone", OCC3D) == OCC3D_CLASSES.index("traffic_cone")
    assert phrase_to_label("traffic light", OCC3D) == OCC3D_CLASSES.index("manmade")
    assert phrase_to_label("sky", OCC3D) == SKY_LABEL
    assert phrase_to_label("unicorn", OCC3D) == IGNORE_LABEL


def test_highest_score_wins_on_overlap():
    masks = torch.zeros((3, 4, 4), dtype=torch.bool)
    masks[0, :, :2] = True  # road, low score, left half
    masks[1, :2, :] = True  # car, high score, top half
    masks[2, 3, 3] = True  # unmapped phrase: dropped
    scores = torch.tensor([0.4, 0.9, 0.99])
    labels = torch.tensor([11, 4, IGNORE_LABEL])
    label, conf = merge_detections(masks, scores, labels)
    assert (label[:2] == 4).all() and (label[2:, :2] == 11).all()
    assert (label[2:, 2:] == IGNORE_LABEL).all() and conf[3, 3] == 0
    assert conf[0, 0] == pytest.approx(0.9) and conf[3, 0] == pytest.approx(0.4)


def test_downsample_masks_majority():
    m = torch.zeros((1, 4, 4), dtype=torch.bool)
    m[0, :2, :2] = True
    m[0, 2, 2] = True
    out = downsample_masks(m, (2, 2))
    assert out[0].tolist() == [[True, False], [False, False]]


CONFIGS = sorted(glob.glob(os.path.join(CONFIG_DIR, "**", "*.yaml"), recursive=True))


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.relpath(p, CONFIG_DIR) for p in CONFIGS])
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.train.phases[-1].until_epoch >= cfg.train.epochs


def test_config_layout():
    """One main config, without labels; label-using and ablation configs apart."""
    names = {os.path.relpath(p, CONFIG_DIR) for p in CONFIGS}
    assert {"base.yaml", "minkocc_zero.yaml", "minkocc_zero_mini.yaml"} == {
        n for n in names if os.sep not in n
    }
    main = load_config(os.path.join(CONFIG_DIR, "minkocc_zero.yaml"))
    assert main.data.labelled_ratio == 0.0 and not any(p.occ3d for p in main.train.phases)
    assert main.model.bottleneck.type == "transformer" and main.model.window_attention.strides
    assert main.model.fusion.type == "deformable" and main.model.confidence
    assert main.eval.neural_map.enabled
    for name in names:
        cfg = load_config(os.path.join(CONFIG_DIR, name))
        if name.startswith("labelled"):
            assert cfg.data.labelled_ratio > 0 and not cfg.eval.neural_map.enabled
        elif name.startswith("ablations"):  # the main config with one thing changed
            assert cfg.data.labelled_ratio == 0.0 and cfg.train.work_dir != main.train.work_dir
            if name != os.path.join("ablations", "point_visibility.yaml"):  # its own targets
                assert cfg.data.lidar_target_dir == main.data.lidar_target_dir
    ablation = load_config(os.path.join(CONFIG_DIR, "ablations", "sparse_conv.yaml"))
    assert ablation.model.bottleneck.type == "none" and not ablation.model.window_attention.strides
    assert load_config(os.path.join(CONFIG_DIR, "ablations", "sweeps5.yaml")).data.num_sweeps == 5


def test_paper_config_matches_paper_settings():
    cfg = load_config(os.path.join(CONFIG_DIR, "labelled", "semi10_paper.yaml"))
    sup, weak = cfg.train.phases
    assert cfg.train.optimizer == "adam" and cfg.train.lr == 1e-4 and cfg.train.epochs == 30
    assert cfg.data.batch_size == 2 and cfg.data.labelled_ratio == 0.1
    assert sup.occ3d and sup.sampler == "labelled" and not sup.render
    assert not weak.occ3d and weak.lidar and weak.render and weak.sampler == "all"
    assert (
        cfg.loss.ce_weight == 0.5 and cfg.loss.render_weight == 0.5 and cfg.loss.bce_weight == 1.0
    )
    assert cfg.model.backbone.se_reduction > 0
    assert cfg.model.fusion.type == "point" and not cfg.model.depth.enabled
    assert cfg.model.bottleneck.type == "none" and not cfg.model.window_attention.strides
    assert cfg.model.image.backbone == "resnet" and cfg.model.image.depth == 50
    assert cfg.train.backbone_lr_mult == 1.0
    assert cfg.train.optimizer == "adam" and cfg.train.weight_decay == 0  # the paper's optimizer


def test_image_backbone_of_the_main_config_and_its_ablation():
    main = load_config(os.path.join(CONFIG_DIR, "minkocc_zero.yaml"))
    assert main.model.image.backbone == "timm" and "dinov3" in main.model.image.name
    assert main.train.backbone_lr_mult < 1.0 and main.train.amp
    resnet = load_config(os.path.join(CONFIG_DIR, "ablations", "resnet50.yaml"))
    assert resnet.model.image.backbone == "resnet" and resnet.train.backbone_lr_mult == 1.0
    # The usual ViT fine-tuning recipe by default; the paper's optimizer is an ablation.
    assert main.train.optimizer == "adamw" and main.train.weight_decay > 0
    assert main.train.layer_decay < 1 and main.model.image.drop_path > 0
    assert main.train.accumulate == 1
    paper = load_config(os.path.join(CONFIG_DIR, "ablations", "paper_optimizer.yaml"))
    assert paper.train.optimizer == "adam" and paper.train.weight_decay == 0
    assert paper.train.layer_decay == 1.0 and paper.model.image.drop_path == 0
    assert resnet.train.layer_decay == 1.0 and resnet.model.image.drop_path == 0
    for bad in ("train.accumulate=0", "train.layer_decay=0", "train.layer_decay=1.5"):
        with pytest.raises(ValueError):
            load_config(os.path.join(CONFIG_DIR, "minkocc_zero.yaml"), [bad])
    with pytest.raises(ValueError, match="layer_decay"):
        load_config(
            os.path.join(CONFIG_DIR, "ablations", "resnet50.yaml"), ["train.layer_decay=0.7"]
        )


def test_config_overrides_and_errors():
    cfg = load_config(
        os.path.join(CONFIG_DIR, "minkocc_zero.yaml"), ["train.lr=2e-4", "data.batch_size=4"]
    )
    assert cfg.train.lr == 2e-4 and cfg.data.batch_size == 4
    with pytest.raises(KeyError):
        load_config(os.path.join(CONFIG_DIR, "base.yaml"), ["train.learning_rate=1"])
