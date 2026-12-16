import math

import numpy as np

from phiramind.android import Phase
from phiramind.controller import Controller
from phiramind.play import hud_visible
from phiramind.spec import DRAG, FLICK, HOLD, SUSTAIN, TAP
from phiramind.vision import Intent, decode


def obs(x, kind=TAP, y=0.75, eta=0.03):
    return Intent(x, y, kind, eta, 0.4, x, y, 0, 0.95, 0.88, 0.99)


def test_chord_does_not_retrigger():
    c = Controller()
    chord = [obs(0.23), obs(0.73)]
    first = c.update(0, chord)
    assert {e.finger for e in first} == {0, 1}
    for i in range(1, 10):
        assert all(e.phase != Phase.DOWN for e in c.update(i / 60, chord))
    assert c.active == {}


def test_continuing_hold_tracks_motion_then_releases():
    c = Controller()
    (down,) = c.update(0, [obs(0.2, HOLD)])
    for i in range(1, 40):
        events = c.update(i / 60, [obs(0.2 + i * 0.006, SUSTAIN)])
        assert all(e.phase == Phase.MOVE and e.finger == down.finger for e in events)
    assert c.active[down.finger].x > 0.42
    for i in range(40, 54):
        c.update(i / 60, [])
    assert not c.active


def test_flick_has_two_moves_and_stays_in_bounds():
    c = Controller()
    events = c.update(0, [obs(0.2, FLICK, y=0.05)])
    for i in range(1, 10):
        events += c.update(i / 60, [])
    assert events[-1].phase == Phase.UP
    moves = [e for e in events if e.phase == Phase.MOVE]
    assert len(moves) >= 2
    assert all(0 < e.x < 1 and 0 < e.y < 1 for e in events)
    assert moves[-1].y - moves[0].y > 0.08


def test_drag_reuses_one_finger_and_disconnect_is_safe():
    c = Controller()
    c.update(0, [obs(0.25, DRAG)])
    c.update(0.09, [obs(0.36, DRAG)])
    moves = c.update(0.11, [])
    assert len(moves) == 1 and moves[0].phase == Phase.MOVE
    assert 0.25 < moves[0].x < 0.36
    result = c.update(1.0, [])
    assert result[0].phase == Phase.UP
    assert c.reset() == []


def test_decode_and_hud_gate():
    scores = np.full((15, 36, 64), -12.0, dtype=np.float32)
    scores[:, 8, 4] = 0
    scores[0, 8, 4] = 8
    scores[3, 8, 4] = 6
    scores[8, 8, 4] = 0.25
    (item,) = decode(scores)
    assert item.kind == FLICK and math.isclose(item.eta, 0.05)
    blank = np.zeros((540, 960, 3), dtype=np.uint8)
    assert not hud_visible(blank)
    blank[19:42, 18:25] = 255
    blank[19:42, 32:40] = 255
    assert not hud_visible(blank)
    blank[20:30, 811:935] = 255
    assert hud_visible(blank)


def test_results_avatar_is_not_the_pause_icon():
    # The result page can have a bright portrait and text on a light stage.
    image = np.full((540, 960, 3), 148, dtype=np.uint8)
    image[19:42, 18:25] = 235
    image[19:42, 32:40] = 217
    image[19:42, 26:31] = 196
    image[25:40, 820:950] = 201
    assert not hud_visible(image)


def test_edge_swipes_stay_inside_the_gesture_insets():
    from phiramind.controller import constrain
    from phiramind.spec import ASPECT

    for x in (-0.12, 0, 0.04, 0.9, 1, 1.05):
        for y in (-0.02, 0.03, 0.24, 0.93, 1.15):
            for angle in (0, -1, 1, 3.1):
                u, v = constrain(x, y, angle)
                assert 0.065 <= u <= 0.935 and 0.12 <= v <= 0.88
                assert u >= 0.093 or v >= 0.16
    # On an angled line the clamped point still projects to the same note.
    u, v = constrain(0.04, 0.32, math.pi / 4)
    assert math.isclose(u + v / ASPECT, 0.04 + 0.32 / ASPECT)


def test_all_contacts_released_once_after_interruption():
    c = Controller()
    downs = c.update(1.1, [obs(0.07, FLICK), obs(0.51, HOLD), obs(0.86, DRAG)])
    ups = c.reset()
    assert {e.finger for e in ups} == {e.finger for e in downs}
    assert len(ups) == 3 and all(e.phase == Phase.UP for e in ups)
    assert c.reset() == []
    assert c.update(1.12, [obs(0.51)])[0].phase == Phase.DOWN


def test_decoder_suppresses_weaker_neighbor_on_border():
    field = np.full((15, 36, 64), 0.0, dtype=np.float32)
    field[0] = -6
    field[0, 0, 0] = 6.0
    field[0, 1, 1] = 5.0
    field[0, -1, -1] = 4.0
    detections = decode(field)
    assert len(detections) == 2
    assert detections[0].x < 0.01 < 0.99 < detections[1].x


def test_adjacent_taps_share_a_hand_but_not_an_impossible_jump():
    c = Controller()
    (first,) = c.update(0, [obs(0.46)])
    up, next_down = c.update(0.05, [obs(0.18)])
    assert up.finger == first.finger and up.phase == Phase.UP
    assert next_down.finger != up.finger
    assert first.finger % 2 == next_down.finger % 2 == 0


def test_colored_gameplay_ui_does_not_end_the_song():
    for channel in range(3):
        image = np.full((540, 960, 3), 40, dtype=np.uint8)
        image[18:42, 18:25, channel] = 250
        image[18:42, 32:40, channel] = 250
        assert not hud_visible(image)
        image[20:39, 814:942:4, channel] = 250
        assert hud_visible(image)
        image[18:42, 18:40, channel] = 250
        assert not hud_visible(image)


def test_fading_tinted_hud_requires_prior_gameplay():
    frame = np.full((540, 960, 3), 34, dtype="uint8")
    frame[18:42, 18:25] = [129, 110, 145]
    frame[18:42, 32:40] = [129, 110, 145]
    frame[17:39, 811:942:3] = [120, 100, 136]
    assert not hud_visible(frame)
    assert hud_visible(frame, continuity=True)


def test_decorative_sustain_does_not_exhaust_contacts():
    from dataclasses import replace

    from phiramind.controller import Tuning

    c = Controller(Tuning(confirm_holds=True))
    marks = [replace(obs(x, SUSTAIN), score=0.58) for x in (0.1, 0.22, 0.35, 0.48, 0.62, 0.77)]
    for tick in range(36):
        assert c.update(tick / 60, marks) == []
    assert len(c.update(0.6, [*marks, obs(0.91)])) == 1
    assert len(c.active) == 1


def test_confirmed_hold_survives_brief_occlusion():
    from phiramind.controller import Tuning

    c = Controller(Tuning(confirm_holds=True))
    (down,) = c.update(0, [obs(0.3, HOLD)])
    for tick in range(1, 36):
        c.update(tick / 60, [] if 7 <= tick <= 10 else [obs(0.3 + tick * 0.002, SUSTAIN)])
        assert down.finger in c.active
    assert len(c.active) == 1


def test_reassigned_finger_has_time_to_reach_its_new_target():
    import pytest

    from phiramind.controller import Tuning

    with pytest.raises(ValueError, match="nonnegative reach"):
        Controller(Tuning(reach_limit=float("nan")))
    c = Controller(Tuning(fingers=1, reach_limit=3.8))
    (first,) = c.update(0, [obs(0.33)])
    (up,) = c.update(0.05, [obs(0.52)])
    assert first.finger == up.finger and up.phase == Phase.UP
    assert not c.update(0.083, [obs(0.52, eta=0.0)])
    (second,) = c.update(0.105, [obs(0.52, eta=-0.023)])
    assert second.phase == Phase.DOWN and second.finger == up.finger
    assert abs(second.x - up.x) / 0.055 <= 3.8


def test_reach_limit_prefers_a_spare_finger_to_delaying_a_chord():
    from phiramind.controller import Tuning

    c = Controller(Tuning(fingers=4, reach_limit=3.8))
    first = c.update(0, [obs(0.35), obs(0.65)])
    events = c.update(0.05, [obs(0.17), obs(0.83)])
    downs = [e for e in events if e.phase == Phase.DOWN]
    assert len(downs) == 2
    assert {e.finger for e in first}.isdisjoint(e.finger for e in downs)


def test_faint_pause_strokes_need_isolation_and_a_bright_score():
    frame = np.full((540, 960, 3), 8, dtype=np.uint8)
    frame[18:42, 18:25] = frame[18:42, 32:40] = 51
    frame[17:39, 811:942:3] = 125
    assert not hud_visible(frame, continuity=True)
    frame[17:39, 811:942:3] = 227
    assert hud_visible(frame, continuity=True)
    frame[18:42, 10:16] = 51
    assert not hud_visible(frame, continuity=True)


def test_continuity_requires_a_confident_moving_track_in_time():
    from dataclasses import replace

    from phiramind.play import MotionEvidence

    prev = obs(0.31, eta=0.21)
    good = replace(prev, y=0.79, eta=0.17)
    for when, next_obs in (
        (1.04, good),
        (1.009, good),
        (1.17, good),
        (1.04, replace(good, eta=0.26)),
        (1.04, replace(good, score=0.5)),
        (1.04, replace(good, certainty=0.64)),
        (1.04, replace(good, y=prev.y)),
        (1.04, replace(good, landing_x=0.61)),
        (1.04, replace(good, kind=FLICK)),
    ):
        evidence = MotionEvidence()
        assert not evidence.update(1.0, [prev])
        assert evidence.update(when, [next_obs]) == (when == 1.04 and next_obs == good)
        assert not evidence.update(2.0, [])
        assert evidence.recent == [(2.0, [])]


def test_lift_velocity_is_limited_across_hidden_hud_and_stream_stalls():
    c = Controller()
    a = c.update(0, [obs(0.78)])[0]
    c.reset(0.02)
    b = c.update(0.052, [obs(0.50)])[0]
    assert b.finger != a.finger
    events = c.update(0.34, [obs(0.50)])
    assert events[0].phase == Phase.UP and events[1].phase == Phase.DOWN
    assert events[0].finger != events[1].finger
    c.reset()
    assert c.lifted == {}


def test_motion_grace_expires_and_does_not_survive_pause():
    from phiramind.play import MotionEvidence

    gate = MotionEvidence()
    assert not gate.supported(0)
    gate.update(0, [obs(0.31, eta=0.15)])
    assert gate.update(0.05, [obs(0.32, eta=0.10)])
    assert gate.supported(0.32)
    assert not gate.supported(0.51)
    assert not gate.supported(0.01)
    gate.clear()
    assert not gate.supported(0.32) and not gate.recent


def test_low_contrast_drag_needs_approach_or_an_established_chain():
    from dataclasses import replace

    import pytest

    from phiramind.controller import Tuning

    def faint(x, eta=0.03):
        return replace(obs(x, DRAG, eta=eta), score=0.53)

    with pytest.raises(ValueError, match="Drag confidence"):
        Controller(Tuning(drag_confidence=-0.1))
    c = Controller(Tuning(drag_confidence=0.77))
    for step in range(15):
        assert not c.update(step / 60, [faint(0.4)])
    assert not c.active
    c.reset()
    for step in range(3):
        events = c.update(step / 60, [faint(0.4 + 0.009 * step, 0.068 - step / 60)])
    assert len(events) == 1 and events[0].phase == Phase.DOWN
    finger = events[0].finger
    c.update(0.060, [faint(0.525)])
    c.update(0.080, [faint(0.525)])
    assert list(c.active) == [finger] and c.active[finger].tx == 0.525
    c.reset()
    assert c.update(0, [obs(0.83, DRAG)])[0].phase == Phase.DOWN


def test_two_approaching_heads_merge_into_one_continuous_flick_and_hold():
    from phiramind.controller import Tuning, distance

    c = Controller(Tuning(merge_flicks=True))
    for step in range(6):
        eta = 0.205 - step / 60
        assert not c.update(step / 60, [obs(0.51, FLICK, eta=eta)], overlaps=[(0, 0.98)])
    # The hold is hidden behind the flick in the last frame.
    (down,) = c.update(0.15, [obs(0.50, FLICK, eta=0.055)])
    contact = c.active[down.finger]
    assert contact.kind == HOLD and contact.sweep is not None
    positions = [(contact.x, contact.y)]
    for step in range(1, 20):
        events = c.update(0.15 + step / 60, [obs(0.5, SUSTAIN, eta=-0.01)])
        assert all(e.phase == Phase.MOVE and e.finger == down.finger for e in events)
        positions.append((contact.x, contact.y))
    assert min(v for _, v in positions) < 0.64 and abs(positions[-1][1] - 0.75) < 0.005
    assert max(distance(*a, *b) * 60 for a, b in zip(positions, positions[1:], strict=False)) < 2.71
    assert contact.sweep is None
    (up,) = c.reset()
    assert up.phase == Phase.UP and up.finger == down.finger
    assert not c.approaches


def test_flick_overlap_requires_spatial_and_temporal_agreement_in_multiple_frames():
    from phiramind.controller import Tuning

    for x, eta, count, prob in [
        (0.2, 0.205, 6, 0.99),
        (0.5, 0.244, 6, 0.99),
        (0.5, 0.205, 1, 0.99),
        (0.5, 0.205, 6, 0.88),
        (0.5, 0.205, 4, 0.99),
    ]:
        c = Controller(Tuning(merge_flicks=True))
        for k in range(count):
            # Even ten detections at a single instant give just one vote.
            assert not c.update(k / 60, [obs(x, FLICK, eta=eta - k / 60)], overlaps=[(0, prob)] * 10)
        (down,) = c.update(0.15, [obs(0.50, HOLD, eta=0.025)])
        assert c.active[down.finger].sweep is None


def test_nearby_detections_alone_do_not_imply_a_combination():
    from phiramind.controller import Tuning

    c = Controller(Tuning(merge_flicks=True))
    for k in range(6):
        eta = 0.205 - k / 60
        assert not c.update(k / 60, [obs(0.51, FLICK, eta=eta), obs(0.49, HOLD, eta=eta)])
    (down,) = c.update(0.15, [obs(0.50, HOLD, eta=0.025)])
    assert c.active[down.finger].sweep is None


def test_hidden_hud_tracking_requires_an_acquired_contact_and_a_matching_body():
    from dataclasses import replace

    from phiramind.play import tracking_body

    body = obs(0.31, SUSTAIN, eta=-0.01)
    c = Controller()
    assert not tracking_body([body], c.active)
    c.update(0, [obs(0.3, HOLD), obs(0.8, TAP)])
    assert tracking_body([body], c.active)
    for change in [dict(x=0.8), dict(score=0.4), dict(certainty=0.4), dict(kind=DRAG)]:
        assert not tracking_body([replace(body, **change)], c.active)


def test_an_extra_frame_for_uncertain_taps_requires_two_recent_votes():
    from dataclasses import replace

    from phiramind.controller import Track, Tuning

    c = Controller(Tuning(timing_history=True))
    cue = replace(obs(0.32, eta=0.058), ready=0.60)
    votes = ((0.89, 1.004), (0.92, 1.021))
    tr = Track(cue, 1.0, hits=8, same_kind=8, beats=votes)
    assert c._early_stroke(tr, 1, 0.045)
    assert not Controller()._early_stroke(tr, 1, 0.045)
    assert not c._early_stroke(replace(tr, beats=votes[:1]), 1, 0.045)
    assert not c._early_stroke(replace(tr, last=replace(cue, ready=0.35)), 1, 0.045)
    assert not c._early_stroke(replace(tr, last=replace(cue, eta=0.091)), 1, 0.045)


def test_isolated_flick_can_prepare_early_while_a_chord_waits():
    from phiramind.controller import Track, Tuning

    c = Controller(Tuning(timing_history=True))
    flick = Track(obs(0.65, FLICK, eta=0.103), 1, hits=10, same_kind=10, eta_rate=-0.92)
    c.tracks = [flick]
    assert c._early_stroke(flick, 1, 0.072)
    c.tracks.append(Track(obs(0.24, eta=0.091), 1))
    assert not c._early_stroke(flick, 1, 0.072)
    c.tracks.pop()
    c.approaches = [(0.96, 1.06, 0.65, 0.75)]
    assert not c._early_stroke(flick, 1, 0.072)


def test_edge_drag_needs_motion_toward_contact():
    from dataclasses import replace

    from phiramind.controller import Track, Tuning

    c = Controller(Tuning(timing_history=True))
    cue = obs(0.57, DRAG, y=0.96, eta=0.085)
    tr = Track(cue, 1.0, hits=7, same_kind=7, eta_rate=-1.1, vx=0.75)
    assert c._early_stroke(tr, 1.0, 0.063)
    assert not c._early_stroke(replace(tr, vx=0.1), 1.0, 0.063)
    assert not c._early_stroke(replace(tr, eta_rate=0.8), 1.0, 0.063)
    assert not c._early_stroke(replace(tr, last=replace(cue, y=0.7)), 1.0, 0.063)


def test_chord_confirmation_after_a_late_eta_correction_still_needs_close_votes():
    from phiramind.controller import Tuning

    c = Controller(Tuning(merge_flicks=True, timing_history=True))
    cue = obs(0.45, FLICK, eta=0.027)
    c.approaches = [
        (1.0 - j / 60, 1.0 + due, 0.45, 0.75)
        for j, due in enumerate((0.027, 0.066, 0.073, 0.090, 0.103, 0.104, 0.111))
    ]
    assert c._overlap(1.0, cue, 0.45, 0.75)
    assert not c._overlap(1.0, cue, 0.60, 0.75)
    c.approaches.append(c.approaches[-1])
    c.approaches.pop(1)
    assert not c._overlap(1.0, cue, 0.45, 0.75)
