import numpy as np
import pytest

from phiramind import motion as m
from phiramind.audit import align, match_events, read_trace


def track():
    table = np.zeros((120, 20))
    table[:, m.FRAME] = np.arange(120)
    table[:, m.ETA] = 1 - np.arange(120) / 60
    table[:, m.X] = table[:, m.HX] = 0.34
    table[:, m.Y] = 0.7 - table[:, m.ETA] * 1.7
    table[:, m.HY] = 0.7
    return table


def test_alignment_recovers_offset_without_using_actions():
    a = track()
    obs = [[i / 60 + 0.32, *a[i, [m.X, m.Y, m.KIND, m.ETA, m.END, m.HX, m.HY]]] for i in range(40, 60)]
    shift, agreement = align(a, np.array(obs))
    assert abs(shift + 0.32) < 0.009 and agreement > 0.99


def test_one_correct_gesture_per_note():
    g = np.array([[t, k, 1, 0.34, 0.7, 0.02, 0.98] for t, k in [(0.93, 0), (0.96, 0), (0.96, 2)]])
    labels, pairs, accepted = match_events(track(), g, 0)
    assert len(labels) == len(pairs) == 1
    assert accepted == {1}


def test_empty_trace_explains_how_to_record(tmp_path):
    p = tmp_path / "empty"
    p.write_text("")
    with pytest.raises(ValueError, match="--details"):
        read_trace(p)
