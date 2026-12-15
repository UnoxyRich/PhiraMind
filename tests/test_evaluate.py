import numpy as np

from phiramind.evaluate import match, summarize
from phiramind.vision import Intent


def test_matching_is_one_to_one_and_type_sensitive():
    label = [0.40, 0.50, 0, 0.03, 0.03, 0.4, 0.55, 0, 1]

    def predicted(k, score):
        return Intent(0.40, 0.50, k, 0.02, 0.03, 0.4, 0.56, 0, 0.91, score, 0.8)

    pairs = match([predicted(0, 0.5), predicted(0, 0.8), predicted(1, 0.9)], [label])
    assert [index for _, index, _ in pairs] == [None, 0, None]
    report = summarize(
        np.asarray([[0.80, 0, 1, 10.0, 1.0], [0.50, 0, 0, np.nan, np.nan]]),
        np.array([1, 0, 0, 0, 0]),
        np.array([1, 0, 0, 0, 0]),
        0.6,
    )
    assert report["all"]["f1"] == 1
    assert report["near_contact"]["abs_time_error_ms"]["mean"] == 10
