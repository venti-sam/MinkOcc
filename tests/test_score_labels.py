"""scripts/score_labels.py: pseudo-labels scored as if they were predictions."""

import importlib.util
from pathlib import Path

import numpy as np

from minkocc.constants import IGNORE_LABEL, STATE_FREE, STATE_OCCUPIED, STATE_UNKNOWN

_spec = importlib.util.spec_from_file_location(
    "score_labels", Path(__file__).resolve().parents[1] / "scripts" / "score_labels.py"
)
score_labels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_labels)

FREE, OTHERS, CAR = 17, 0, 4


def test_labels_become_a_prediction():
    state = np.array([STATE_OCCUPIED, STATE_OCCUPIED, STATE_FREE, STATE_UNKNOWN], np.uint8)
    semantics = np.array([CAR, IGNORE_LABEL, CAR, CAR], np.uint8)
    pred, no_class = score_labels.labels_as_prediction(state, semantics, FREE, OTHERS)
    # a class where voted, the stand-in class where occupied without one, free otherwise:
    # a class stored in a free or unknown voxel is not a prediction
    assert pred.tolist() == [CAR, OTHERS, FREE, FREE]
    assert no_class.tolist() == [False, True, False, False]


def test_labels_without_semantics_are_geometry_only():
    state = np.array([STATE_OCCUPIED, STATE_UNKNOWN], np.uint8)
    pred, no_class = score_labels.labels_as_prediction(state, None, FREE, OTHERS)
    assert pred.tolist() == [OTHERS, FREE]
    assert no_class.tolist() == [True, False]
