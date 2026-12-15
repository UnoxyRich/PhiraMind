import numpy as np
import pytest

from phiramind.android import Phase, Touch
from phiramind.screen import Viewport, results_visible, song_visible


def test_wide_display_reprojects_the_view_and_each_contact():
    view = Viewport(1200, 540)
    assert view.left == 120
    assert view.crop(np.zeros((540, 1200, 3))).shape == (540, 960, 3)
    for phase in (Phase.DOWN, Phase.MOVE, Phase.UP):
        left = view.contact(Touch(phase, 3, 0, 0.33))
        assert left.finger == 3 and left.phase == phase
        assert left.x == pytest.approx(120 / 1199) and left.y == 0.33
        right = view.contact(Touch(phase, 3, 1, 0.5))
        assert right.x == pytest.approx(1079 / 1199)
    assert Viewport(960, 540).contact(left) == left


def test_menus_require_buttons_and_contrast():
    blank = np.zeros((540, 960, 3), dtype=np.uint8)
    for solid in (blank, blank + 255):
        assert not results_visible(solid)
        assert not song_visible(solid)
    for y in range(410, 470):
        blank[y, 838 : 886 - abs(y - 439) * 3 // 2] = 255
    assert song_visible(blank)
    blank[:] = 0
    blank[473:521, 691:811] = [156, 145, 119]
    blank[473:521, 821:941] = [190, 86, 63]
    assert not results_visible(blank)
    blank[491:503, 720:788] = 255
    blank[491:503, 847:928] = 255
    assert results_visible(blank)
    assert not song_visible(blank)
