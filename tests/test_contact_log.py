import pytest

from phiramind.android import Phase
from phiramind.spec import HOLD, SUSTAIN, TAP
from scripts.contact_log import ACTION, encode, event_counts, times


def test_action_archive_preserves_time_type_finger_and_position():
    rows = [
        dict(
            pts=100.006,
            events=[[Phase.DOWN, 2, 0.125, 0.75], [Phase.DOWN, 3, 0.9, 0.6]],
            gestures=[[HOLD, 2], [TAP, 3]],
            hold_flicks=[2],
        ),
        dict(pts=100.040, events=[[Phase.MOVE, 2, 0.125, 0.58], [Phase.UP, 3, 0.9, 0.6]]),
        dict(pts=101.56, events=[[Phase.UP, 2, 0.125, 0.75]]),
    ]
    raw = encode(rows, 100)
    assert event_counts(raw) == {"DOWN": 2, "UP": 2, "MOVE": 1}
    decoded = list(ACTION.iter_unpack(raw))
    assert decoded[0] == (6000, (HOLD << 6) | (2 << 2) | 3, 8192, 49151)
    assert decoded[2][1] == (HOLD << 6) | (2 << 2) | Phase.MOVE
    assert decoded[-1][0] == 1560000
    for corrupt in (
        raw[:-1],
        raw[:-9],
        raw[9:],
        raw + raw,
        raw[:9] + raw,
        ACTION.pack(0, 3, 0, 0),
        ACTION.pack(0, 40, 0, 0),
        raw[:18] + ACTION.pack(8000, 10, 0, 1) + raw[27:],
    ):
        with pytest.raises(ValueError):
            event_counts(corrupt)


@pytest.mark.parametrize(
    "rows",
    [
        [dict(pts=0.99, events=[])],
        [dict(pts=1.9, events=[]), dict(pts=1.8, events=[])],
        [dict(pts=2, events=[[0, 1, 0.5, 0.4]])],
        [dict(pts=2, events=[[0, 1, 0.5, 0.4], [0, 1, 0.3, 0.2]])],
        [dict(pts=2, events=[[0, 1, 0.5, 0.4], [1, 1, 0.5, 0.4]], gestures=[[SUSTAIN, 1]])],
        [dict(pts=2, events=[[2, 1, 0.5, 0.4]])],
        [dict(pts=2, events=[[0, 10, 0.5, 0.4]])],
        [dict(pts=2, events=[[0, 1, 1.01, 0.4]])],
    ],
)
def test_incomplete_or_invalid_trace_rejected(rows):
    with pytest.raises(ValueError):
        encode(rows, 1)


def test_screen_timestamp_checks(tmp_path):
    pts = tmp_path / "screen.pts"
    pts.write_text("1 111.300 0\n2 111.3164 0\n3 111.353 1\n")
    origin, ticks = times(pts)
    assert origin == 111.3 and ticks.tolist() == [0, 16400, 53000]
    for line in ("3 3.01 0", "2 2.99 0", "2 3.0 0", "2 nan 0"):
        pts.write_text("1 3 0\n" + line + "\n")
        with pytest.raises(ValueError):
            times(pts)


def test_air_samples_stay_separate_from_contacts_and_clear_when_idle():
    from scripts.contact_log import AIR, CLEAR, encode_air

    rows = [
        dict(pts=1, hover=[[1, 0.50, 0.5]], events=[]),
        dict(pts=1.05, events=[]),
        dict(pts=1.07, events=[]),
    ]
    assert encode(rows, 1) == b""
    assert list(AIR.iter_unpack(encode_air(rows, 1))) == [
        (0, (1 << 28) | (8192 << 14) | 8192),
        (50000, CLEAR),
    ]
    for bad in ([-1, 0.3, 0.1], [1, 0.3, 1.4], [3, float("nan"), 0.1], [10, 0.4, 0.6], [1, 0.1, 0.6]):
        with pytest.raises(ValueError):
            encode_air([dict(pts=4, hover=[[1, 0.4, 0.6], bad])], 1)


def test_dispatch_archive_preserves_per_contact_send_stamps_and_exact_packet_pixels():
    from scripts.contact_log import SEND, check_sent, encode_sent

    rows = [
        dict(pts=10.03, events=[[0, 0, 0.5, 0.47], [0, 1, 0.7, 0.62]], sent_us=[1750, 1779]),
        dict(pts=10.09, events=[[1, 0, 0.5, 0.47], [1, 1, 0.7, 0.62]], sent_us=[61250, 61274]),
    ]
    blob = encode(rows, 10)
    sent = encode_sent(rows)
    assert list(SEND.iter_unpack(sent))[:2] == [(1750, 480, 253), (1779, 671, 334)]
    check_sent(blob, sent)
    for changed in [
        sent[1:],
        sent[8:],
        sent + sent[:8],
        sent[:-8] + SEND.pack(202, 671, 334),
        SEND.pack(1750, 482, 253) + sent[8:],
    ]:
        with pytest.raises(ValueError):
            check_sent(blob, changed)
    rows[0]["sent_us"] = [1750, 1749]
    with pytest.raises(ValueError, match="timestamp"):
        encode_sent(rows)
    rows[0]["sent_us"] = [1750]
    with pytest.raises(ValueError):
        encode_sent(rows)
