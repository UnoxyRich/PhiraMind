import numpy as np

from phiramind.motion import ETA, FAKE, KIND, label_frame, split_groups


def test_transitive_song_split():
    records = [
        {"id": 1, "name": "Ａ－Ｂ", "events": "a", "audio": "1"},
        {"id": 2, "name": "aB", "events": "b", "audio": "2"},
        {"id": 3, "name": "song", "events": "c", "audio": "2"},
        {"id": 4, "name": "other", "events": "c", "audio": "3"},
        {"id": 5, "name": "new", "events": "d", "audio": "4"},
    ]
    split_groups(records)
    assert len({r["group"] for r in records[:4]}) == 1
    assert len({r["split"] for r in records[:4]}) == 1
    assert records[4]["group"] != records[0]["group"]


def test_label_at_half_frame_excludes_lines_and_fake_notes():
    a = np.zeros((5, 20), dtype=np.float32)
    a[:, ETA] = [-1 / 120, 1 / 120, 0, 0, 0]
    a[2, KIND] = -1
    a[3, FAKE] = 1
    assert label_frame(a).tolist() == [True, False, False, False, True]
