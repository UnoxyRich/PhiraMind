import pytest

from phiramind.android import Phase
from scripts.geometry import landings, pair_changes


def test_four_layouts_use_one_visual_stream_and_reproduce_the_tablet_controls():
    from scripts.geometry import COMPARISONS, LAYOUTS, VAL, digest, load, variant

    report = load(VAL / "geometry.json")
    reference = VAL / "matched/tablet/index.json"
    assert report["reference_sha256"] == digest(reference)
    rows = report["charts"]
    assert len(rows) == 22
    assert [r["runs"][0]["contact_sha256"] for r in rows] == [
        r["sha256"] for r in load(reference)["charts"]
    ]
    assert [r["id"] for r in rows] == [r["id"] for r in load(reference)["charts"]]
    for i, (width, fingers) in enumerate(LAYOUTS):
        setup = report["layouts"][i]
        assert (setup["width_mm"], setup["available_fingers"]) == (width, fingers)
        assert setup["counts"]["presses"] == sum(r["runs"][i]["presses"] for r in rows)
        assert not any(setup["checks"].values())
    for k, (a, b) in enumerate(COMPARISONS):
        pair = report["comparisons"][k]
        assert (pair["first"], pair["second"]) == (variant(a), variant(b))
        for field in ("paired", "changed_finger", "changed_hand", "with_prior_lifts"):
            assert pair[field] == sum(r["paired"][k].get(field, 0) for r in rows)
        assert 0 < pair["changed_hand"] < pair["changed_finger"] < pair["paired"]
    assert report["comparisons"][0]["changed_finger"] == 5632
    assert report["comparisons"][0]["paired"] == 18858


def test_geometry_changes_require_same_frame_unique_landing_and_kind():
    a = {(1, 0): [(2, 0.4, 0.5, 10), (3, 0.6, 0.5, None)]}
    b = {(1, 0): [(3, 0.59, 0.5, 24), (1, 0.43, 0.5, 40)]}
    counts, diff = pair_changes(a, b)
    assert counts == dict(paired=2, changed_hand=1, changed_finger=1, with_prior_lifts=1)
    assert diff == [30]
    for key in [(1, 1), (2, 0)]:
        assert pair_changes(a, {key: b[(1, 0)]}) == ({}, [])
    b[1, 0].append((0, 0.38, 0.5, None))
    assert pair_changes(a, b)[0]["paired"] == 1
    assert pair_changes(b, a)[0]["paired"] == 1


def test_reach_is_measured_from_the_most_recent_lift_of_each_finger():
    rows = [
        dict(
            seq=1,
            events=[(Phase.DOWN, 1, 0.9, 0.5), (Phase.UP, 1, 0.6, 0.5)],
            gestures=[(0, 1)],
            hold_flicks=[],
        ),
        dict(
            seq=2,
            events=[(Phase.DOWN, 1, 0.7, 0.5), (Phase.DOWN, 0, 0.2, 0.5)],
            gestures=[(0, 0), (1, 1)],
            hold_flicks=[1],
        ),
    ]
    hits = landings(rows, 210)
    assert hits[1, 0][0][-1] is None
    assert hits[2, 0][0][-1] is None
    assert hits[2, 4][0][-1] == pytest.approx(21)
