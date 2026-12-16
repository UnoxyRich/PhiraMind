import numpy as np
import pytest

from phiramind import motion as m
from phiramind.chord_samples import build, pairs
from phiramind.spec import FLICK, HOLD


def test_hold_and_flick_labels_require_playable_simultaneous_spatial_agreement():
    data = np.zeros((7, 20), dtype="f")
    data[:, m.UID] = range(1, 8)
    data[:, m.KIND] = [HOLD, FLICK, FLICK, FLICK, FLICK, FLICK, HOLD]
    data[:, m.FRAME] = [0, 0, 0, 0, 0, 1, 0]
    data[:, m.ETA] = [-0.004, 0.007, -0.004, -0.004, -0.004, 0, 0.007]
    data[:, m.HX] = [0.5, 0.5, 0.9, 0.5, 0.51, 0.5, 0.82]
    data[3, m.FAKE] = 1
    assert pairs(data) == {1: 5}
    assert not pairs(data[:4])


def test_never_construct_patch_training_data_from_the_holdout():
    with pytest.raises(ValueError, match="restricted"):
        build(None, None, None, None, "test", 1, 1)
