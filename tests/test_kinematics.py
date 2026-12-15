import pytest

from phiramind.kinematics import describe


def test_short_trace_counts_required_air_travel():
    rows = [
        {"pts": t, "events": [[phase, 1, x, 0.5]]}
        for t, phase, x in [(0, 0, 0.2), (0.03, 2, 0.25), (0.05, 1, 0.25), (0.15, 0, 0.75), (0.2, 1, 0.75)]
    ]
    report = describe(rows)
    assert report["reaches_over_4_widths_per_s"] == 1
    assert report["between_contacts_widths"] == 0.5
    assert report["duration_ms"]["p50"] == 50
    assert report["peak_contacts"] == 1
    with pytest.raises(ValueError, match="still down"):
        describe(rows[:-1])
    with pytest.raises(ValueError, match="without"):
        describe(rows[1:])
