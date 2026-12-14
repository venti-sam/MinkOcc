import numpy as np
import torch

from minkocc.config import PhaseConfig, load_config
from minkocc.constants import FREE_LABEL, IGNORE_LABEL, STATE_FREE, STATE_OCCUPIED, STATE_UNKNOWN
from minkocc.losses import (
    Objective,
    effective_number_weights,
    occupancy_bce,
    semantic_ce,
    teacher_targets,
)
from minkocc.models.minkocc import OccOutput
from minkocc.models.sparse_unet import DecoderLevel
from minkocc.targets import Targets, build_targets, lookup_grid, occ3d_state, pool_grid

SHAPE = (8, 8, 4)


def _batch(b=2):
    sem = torch.full((b, *SHAPE), FREE_LABEL, dtype=torch.uint8)
    sem[:, 2, 3, 1] = 4  # a car voxel
    sem[:, 5, 5, 0] = 11  # road
    mask = torch.ones((b, *SHAPE), dtype=torch.bool)
    mask[:, 6:] = False  # unobserved region
    sem[:, 7, 7, 3] = 15  # occupied but unobserved
    lidar = torch.full((b, *SHAPE), STATE_UNKNOWN, dtype=torch.uint8)
    lidar[:, 1, 1, 1] = STATE_OCCUPIED
    lidar[:, 1, 2, 1] = STATE_FREE
    return {
        "occ3d_semantics": sem,
        "occ3d_mask_camera": mask,
        "lidar_state": lidar,
        "has_occ3d": torch.tensor([True, False][:b]),
        "has_lidar": torch.tensor([True, True][:b]),
    }


def test_unobserved_voxels_are_unknown_not_free():
    batch = _batch()
    state = occ3d_state(
        batch["occ3d_semantics"],
        batch["occ3d_mask_camera"],
        ignore_unobserved=True,
        free_label=FREE_LABEL,
    )
    assert state[0, 7, 7, 3] == STATE_UNKNOWN
    assert state[0, 2, 3, 1] == STATE_OCCUPIED and state[0, 0, 0, 0] == STATE_FREE
    legacy = occ3d_state(
        batch["occ3d_semantics"],
        batch["occ3d_mask_camera"],
        ignore_unobserved=False,
        free_label=FREE_LABEL,
    )
    assert legacy[0, 7, 7, 3] == STATE_OCCUPIED


def test_build_targets_picks_source_per_sample():
    batch = _batch()
    t = build_targets(batch, PhaseConfig(occ3d=True, lidar=True), free_label=FREE_LABEL)
    assert t.has_semantics.tolist() == [True, False]
    assert t.state[0, 2, 3, 1] == STATE_OCCUPIED  # Occ3D for the labelled frame
    assert t.state[1, 2, 3, 1] == STATE_UNKNOWN  # LiDAR target for the unlabelled one
    assert t.state[1, 1, 1, 1] == STATE_OCCUPIED and t.state[1, 1, 2, 1] == STATE_FREE
    assert (t.semantics[1] == IGNORE_LABEL).all()
    # Paper phase 2: no Occ3D at all, LiDAR targets everywhere.
    t2 = build_targets(batch, PhaseConfig(occ3d=False, lidar=True), free_label=FREE_LABEL)
    assert not t2.has_semantics.any() and t2.state[0, 1, 1, 1] == STATE_OCCUPIED


def test_pool_and_lookup_handle_strides_and_negative_coords():
    occ = torch.zeros((1, *SHAPE), dtype=torch.bool)
    occ[0, 5, 2, 3] = True
    pooled = pool_grid(occ, 4)
    assert pooled.shape == (1, 2, 2, 1)
    coords = torch.tensor([[0, 4, 0, 0], [0, 0, 0, 0], [0, -4, 0, 0], [0, 8, 0, 0]])
    vals, inr = lookup_grid(pooled, coords, 4, fill=False)
    assert vals.tolist() == [True, False, False, False]
    assert inr.tolist() == [True, True, False, False]


def _output(coords, logits_sem, occ_logits):
    return OccOutput(coords, logits_sem, occ_logits, [DecoderLevel(coords, 1, occ_logits)], 2)


def test_bce_ignores_unknown_voxels():
    state = torch.full((2, *SHAPE), STATE_UNKNOWN, dtype=torch.uint8)
    state[0, 0, 0, 0] = STATE_OCCUPIED
    state[0, 1, 0, 0] = STATE_FREE
    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 3, 3, 3], [1, 2, 2, 2]])
    base = torch.tensor([2.0, -2.0, 0.0, 0.0])
    loss_a = occupancy_bce(_output(coords, torch.zeros(4, 18), base), state)
    changed = base.clone()
    changed[2:] = torch.tensor([9.0, -9.0])  # voxels with unknown state
    loss_b = occupancy_bce(_output(coords, torch.zeros(4, 18), changed), state)
    torch.testing.assert_close(loss_a, loss_b)


def test_ce_is_averaged_over_labelled_samples_only():
    sem = torch.full((2, *SHAPE), IGNORE_LABEL, dtype=torch.long)
    sem[0, 0, 0, 0] = 4
    sem[0, 1, 0, 0] = FREE_LABEL
    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]])
    logits = torch.randn(3, 18)
    out = _output(coords, logits, torch.zeros(3))
    both = semantic_ce(out, sem, torch.tensor([True, False]))
    alone = torch.nn.functional.cross_entropy(logits[:2], torch.tensor([4, FREE_LABEL]))
    torch.testing.assert_close(both, alone)  # not halved by the unlabelled sample
    none = semantic_ce(out, sem, torch.tensor([False, False]))
    assert none.item() == 0.0


def test_effective_number_weights():
    counts = [1e5, 1e3, 10, 0]
    w = effective_number_weights(counts, beta=0.999)
    assert w[3] == 0 and w[2] > w[1] > w[0]
    np.testing.assert_allclose(w[:3].mean(), 1.0)
    # With raw counts and beta = 0.9 every class saturates: uniform weights.
    np.testing.assert_allclose(effective_number_weights([1e6, 1e4, 500], 0.9), [1.0, 1.0, 1.0])


def test_effective_number_weights_ignore_classes_the_labels_almost_never_contain():
    # A class at 0.005 voxels per frame (the zero-label trailer) weighs about
    # 2000 times one at 10 voxels and would take nearly all the weight.
    counts = [1e5, 1e3, 10, 0.005, 0]
    unfloored = effective_number_weights(counts, beta=0.999)
    assert unfloored[3] > 1000 * unfloored[2]
    assert unfloored[3] > 0.9 * unfloored.sum()

    w = effective_number_weights(counts, beta=0.999, min_count=1.0)
    assert w[3] == 0 and w[4] == 0
    # The classes that stay are weighted exactly as if the rare ones were absent.
    np.testing.assert_allclose(w[:3], effective_number_weights(counts[:3], beta=0.999))
    np.testing.assert_allclose(w[:3].mean(), 1.0)
    # A class exactly at the floor stays.
    assert effective_number_weights([5.0, 1.0], 0.999, min_count=1.0)[1] > 0


def test_teacher_only_labels_occupied_voxels_without_a_class_and_is_not_class_weighted():
    # Frame 0 has a LiDAR target with votes; frame 1 has no geometry target at all.
    state = torch.full((2, *SHAPE), STATE_UNKNOWN, dtype=torch.uint8)
    sem = torch.full((2, *SHAPE), IGNORE_LABEL, dtype=torch.long)
    state[0, 0, 0, 0] = STATE_OCCUPIED  # occupied, the votes left it open
    state[0, 1, 0, 0] = STATE_OCCUPIED
    sem[0, 1, 0, 0] = 11  # occupied, voted road
    state[0, 3, 0, 0] = STATE_FREE
    sem[0, 3, 0, 0] = FREE_LABEL  # (frame 0, 2, 0, 0) stays unknown: no sensor saw it
    targets = Targets(
        state,
        sem,
        has_state=torch.tensor([True, False]),
        has_semantics=torch.tensor([True, False]),
        voted=torch.tensor([True, False]),
    )
    moto = 6
    pseudo = torch.full((2, *SHAPE), moto, dtype=torch.long)
    kept = teacher_targets(pseudo, targets)
    assert kept[0, 0, 0, 0] == moto
    assert kept[0, 1, 0, 0] == IGNORE_LABEL  # the vote wins
    assert kept[0, 2, 0, 0] == IGNORE_LABEL  # unseen space gets no teacher label
    assert kept[0, 3, 0, 0] == IGNORE_LABEL  # LiDAR free
    assert (kept[1] == moto).all()  # no geometry target: the teacher's own voxels

    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 0, 0], [0, 3, 0, 0], [1, 5, 5, 1]])
    logits = torch.randn(5, 18)
    out = _output(coords, logits, torch.zeros(5))
    w = torch.ones(18)
    w[moto] = 7.7
    cfg = load_config(None, [])
    losses = Objective(cfg, None, w)(
        out, {}, targets, PhaseConfig(lidar=True, lidar_semantics=True), pseudo
    )
    ce = torch.nn.functional.cross_entropy(
        logits[[0, 4]], torch.tensor([moto, moto]), reduction="none"
    )
    torch.testing.assert_close(losses["ce3d_teacher"], cfg.loss.teacher_weight * ce.mean())


def test_weighted_ce_matches_torch_and_skips_zero_weight_samples():
    sem = torch.full((2, *SHAPE), IGNORE_LABEL, dtype=torch.long)
    sem[0, 0, 0, 0], sem[0, 1, 0, 0] = 4, 11
    sem[1, 0, 0, 0] = 2  # only a class with weight 0
    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]])
    logits = torch.randn(3, 18)
    w = torch.ones(18)
    w[4], w[2] = 3.0, 0.0
    out = _output(coords, logits, torch.zeros(3))
    loss = semantic_ce(out, sem, torch.tensor([True, True]), w)
    ref = torch.nn.functional.cross_entropy(logits[:2], torch.tensor([4, 11]), weight=w)
    torch.testing.assert_close(loss, ref)
