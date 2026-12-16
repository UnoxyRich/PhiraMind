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


def test_wide_menu_targets_are_anchored_to_the_bottom_of_the_screen():
    from phiramind.screen import start_point

    wide = np.zeros((432, 960, 3), dtype="uint8")
    for y in range(410, 470):
        wide[y - 108, 838 : 886 - abs(y - 439) * 3 // 2] = 255
    assert song_visible(wide)
    x, y = start_point(1200, 540, "play")
    assert x * 1200 == pytest.approx(1070.4)
    assert y * 540 == pytest.approx(415.125)
    assert not song_visible(np.roll(wide, 70, axis=0))
    assert not song_visible(np.zeros((540, 800, 3), np.uint8))
    assert start_point(960, 540, "play") == (0.892, 0.815)


def test_wide_retry_needs_both_buttons_and_is_not_the_play_icon():
    from phiramind.screen import start_point

    wide = np.zeros((432, 960, 3), np.uint8)
    wide[365:413, 691:811] = [156, 145, 119]
    wide[365:413, 821:941] = [190, 86, 63]
    wide[383:395, 720:788] = 255
    assert not results_visible(wide)
    wide[383:395, 847:928] = 255
    assert results_visible(wide)
    assert not song_visible(wide)
    x, y = start_point(1200, 540, "retry")
    assert x * 1200 == pytest.approx(937.2)
    assert y * 540 == pytest.approx(485.325)


def test_pause_overlay_matches_only_the_button_arrangement():
    from phiramind.screen import paused_visible

    image = np.full((540, 960, 3), 32, dtype=np.uint8)
    assert not paused_visible(image)
    image[243:297, 454:507] = 235
    image[262:278, 466:493] = 32
    image[246:294, 383:414] = 235
    assert not paused_visible(image)
    image[248:292, 545:580] = 235
    assert paused_visible(image)
    image[262:278, 466:493] = 235
    assert not paused_visible(image)
    assert not paused_visible(image[:100])


def test_departing_hud_requires_quiet_gameplay_and_both_moving_ui_elements():
    from phiramind.play import quiet_exit
    from phiramind.screen import departing_hud

    frame = np.full((540, 960, 3), 15, dtype=np.uint8)
    frame[:19, 18:25] = 199
    frame[:19, 33:40] = 199
    assert not departing_hud(frame)
    frame[3:20, 802:940:3] = 203
    assert departing_hud(frame)
    assert quiet_exit(frame, 90, 0.1, False, {})
    assert not quiet_exit(frame, 90, 0.1, True, {})
    assert not quiet_exit(frame, 90, 0.1, False, {1: object()})
    assert not quiet_exit(frame, 0.4, 0.1, False, {})
    assert not quiet_exit(frame, 90, 1.1, False, {})
    assert not departing_hud(np.roll(frame, 18, axis=0))
    frame[:19, 25:33] = 199
    assert not departing_hud(frame)


def test_departing_bars_with_hidden_score_require_progress_to_reach_the_right_edge():
    from phiramind.play import quiet_exit

    frame = np.full((540, 960, 3), 18, dtype=np.uint8)
    frame[5:25, 18:25] = frame[5:25, 33:40] = 198
    frame[:5, :940] = 155
    assert not quiet_exit(frame, 104, 7, False, {})
    frame[:5, 940:] = 155
    assert quiet_exit(frame, 104, 7, False, {})
    assert not quiet_exit(frame, 104, 7, True, {})
    frame[5:25, 18:25] = 18
    assert not quiet_exit(frame, 104, 7, False, {})


def test_hud_sliding_away_halfway_through_chart_does_not_signal_song_end():
    from phiramind.play import quiet_exit
    from phiramind.screen import ExitProgress

    def track(x):
        meter = ExitProgress()
        for i in range(100):
            tip = x + i // 12
            image = np.full((540, 960, 3), 12, dtype=np.uint8)
            image[18:42, 18:25] = image[18:42, 32:40] = 189
            image[:4, :tip] = 155
            image[:4, tip - 3 : tip] = 253
            meter.update(image, i / 60)
        return meter

    frame = np.full((540, 960, 3), 15, dtype=np.uint8)
    frame[6:28, 18:25] = frame[6:28, 33:40] = 199
    frame[3:20, 802:940:3] = 203
    halfway = track(465)
    ending = track(932)
    assert halfway.unfinished(1.9)
    assert not halfway.unfinished(3.0)
    assert not ending.unfinished(1.9)
    assert not quiet_exit(frame, 111, 0.21, False, {}, unfinished=halfway.unfinished(1.9))
    assert quiet_exit(frame, 224, 0.21, False, {}, unfinished=ending.unfinished(1.9))
    frame[:4] = 195
    assert quiet_exit(frame, 224, 0.21, False, {}, unfinished=True)


def test_scoreless_start_requires_a_growing_playhead_and_isolated_pause_icon():
    from phiramind.screen import ProgressGate, meter_position

    def frame(x):
        image = np.full((540, 960, 3), 50, dtype=np.uint8)
        image[18:42, 18:25] = image[18:42, 32:40] = 130
        image[:4, :x] = 170
        image[:4, x - 3 : x] = 253
        return image

    meter = ProgressGate()
    for i in range(15):
        assert not meter.update(frame(32), i / 60)
    assert not meter.active
    assert not meter.update(frame(300), 0.3)
    assert not meter.update(frame(299), 0.34)
    assert not meter.update(frame(11), 0.39)
    for i in range(9):
        result = meter.update(frame(11 + i // 3), 0.40 + i / 60)
    assert result and meter.active
    back = frame(20)
    back[18:42, 25:32] = 130
    assert meter_position(back) is None
    bare = frame(41)
    bare[18:42, 18:25] = 50
    assert meter_position(bare) is None
    assert not meter.update(bare, 0.63)
    assert not meter.update(frame(13), 1.9)
    assert meter_position(np.zeros((60, 80, 3))) is None


def test_hidden_pause_inset_needs_motion_even_after_the_bar_advances():
    from phiramind.screen import MotionGate, bright_playhead

    def frame(offset):
        data = np.full((540, 960, 3), 30, dtype="uint8")
        data[:5, 75 : 75 + offset] = 151
        data[:5, 75 + offset - 3 : 75 + offset] = 249
        return data

    gate = MotionGate()
    blank = frame(0)
    blank[:5] = 0
    assert bright_playhead(frame(15)) == (75, 90)
    for i in range(50):
        assert not gate.update(frame(15), i / 60)
    with pytest.raises(ValueError):
        gate.confirm()
    for i in range(90):
        eligible = gate.update(frame(15 + i // 6), 1 + i / 60)
    assert eligible and gate.inset == 75 and not gate.active
    assert gate.update(blank, 12) and not gate.active
    assert not gate.update(blank, 19)
    for i in range(30):
        eligible = gate.update(frame(125 + i // 5), 20 + i / 60)
    assert eligible
    gate.confirm()
    assert gate.active
    assert not gate.update(blank, 21)
    white = frame(18)
    white[:5, 75:93] = 255
    assert not bright_playhead(white)
    assert not bright_playhead(blank)


def test_centered_hud_needs_a_confirmed_margin_and_present_playhead():
    from phiramind.play import hud_visible, inset_hud_visible
    from phiramind.screen import MotionGate

    # A guide line passing through two blue patches can resemble result buttons.
    bgr = np.full((540, 960, 3), 35, np.uint8)
    bgr[475:520, 685:945] = (190, 83, 38)
    bgr[495:500, 680:956] = 252
    bgr[:5, 75:128] = 155
    bgr[:5, 125:128] = 255
    bgr[19:39, 90:96] = bgr[19:39, 102:108] = 255
    bgr[16:35, 750:872:4] = 255
    assert results_visible(bgr) and not hud_visible(bgr)
    gate = MotionGate()
    gate.inset = 75
    assert not inset_hud_visible(bgr, gate)
    gate.confirm()
    assert inset_hud_visible(bgr, gate)
    gate.inset = 0
    assert not inset_hud_visible(bgr, gate)
    gate.inset = 75
    missing = bgr.copy()
    missing[:5] = 0
    assert not inset_hud_visible(missing, gate)
    missing = bgr.copy()
    missing[:, 750:872] = 0
    assert not inset_hud_visible(missing, gate)
    bgr[19:39, 90:109] = 255
    assert not inset_hud_visible(bgr, gate)


@pytest.mark.parametrize("base", [184, 200, 212])
def test_bright_field_requires_a_moving_capped_bar_and_score(base):
    from phiramind.screen import MotionGate, bright_playhead

    def frame(stop):
        bgr = np.full((540, 960, 3), base, np.uint8)
        bgr[:5, :stop] = round(0.6 * 255 + 0.4 * base)
        bgr[:5, stop - 3 : stop] = 254
        for x in range(804, 944, 20):
            bgr[16:36, x + 2 : x + 5] = bgr[16:36, x + 16 : x + 19] = 250
        return bgr

    gate = MotionGate()
    sample = frame(100)
    assert bright_playhead(sample) == (0, 100)
    assert not any(gate.update(sample, n / 60) for n in range(65))
    for n in range(80):
        growing = gate.update(frame(100 + n // 5), 1.1 + n / 60)
    assert growing and not gate.active
    assert gate.inset == 0
    gate.confirm()
    assert gate.active
    flat = sample.copy()
    flat[:5, :100] = 254
    assert bright_playhead(flat) is None
    plain = sample.copy()
    plain[10:42] = base
    assert bright_playhead(plain) is None
    sample[0:5, 97:100] = sample[0, 15]
    assert bright_playhead(sample) is None
