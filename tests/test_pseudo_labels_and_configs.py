import glob
import os

import pytest
import torch

from minkocc.config import load_config
from minkocc.constants import IGNORE_LABEL, OCC3D_CLASSES, SKY_LABEL
from minkocc.data.pseudo_labels import PROMPTS, downsample_masks, merge_detections, phrase_to_label

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def test_prompts_cover_every_class_but_others_and_free():
    covered = set(PROMPTS) - {"sky"}
    assert covered == set(OCC3D_CLASSES) - {"others", "free"}


def test_phrase_mapping():
    car = OCC3D_CLASSES.index("car")
    assert phrase_to_label("car") == car and phrase_to_label("Car.") == car
    assert phrase_to_label("cone") == OCC3D_CLASSES.index("traffic_cone")
    assert phrase_to_label("traffic light") == OCC3D_CLASSES.index("manmade")
    assert phrase_to_label("sky") == SKY_LABEL
    assert phrase_to_label("unicorn") == IGNORE_LABEL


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


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(CONFIG_DIR, "*.yaml"))))
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.train.phases[-1].until_epoch >= cfg.train.epochs


def test_paper_config_matches_paper_settings():
    cfg = load_config(os.path.join(CONFIG_DIR, "minkocc_semi10_paper.yaml"))
    sup, weak = cfg.train.phases
    assert cfg.train.optimizer == "adam" and cfg.train.lr == 1e-4 and cfg.train.epochs == 30
    assert cfg.data.batch_size == 2 and cfg.data.labelled_ratio == 0.1
    assert sup.occ3d and sup.sampler == "labelled" and not sup.render
    assert not weak.occ3d and weak.lidar and weak.render and weak.sampler == "all"
    assert (
        cfg.loss.ce_weight == 0.5 and cfg.loss.render_weight == 0.5 and cfg.loss.bce_weight == 1.0
    )
    assert cfg.model.backbone.se_reduction > 0


def test_config_overrides_and_errors():
    cfg = load_config(
        os.path.join(CONFIG_DIR, "minkocc_semi10.yaml"), ["train.lr=2e-4", "data.batch_size=4"]
    )
    assert cfg.train.lr == 2e-4 and cfg.data.batch_size == 4
    with pytest.raises(KeyError):
        load_config(os.path.join(CONFIG_DIR, "base.yaml"), ["train.learning_rate=1"])
