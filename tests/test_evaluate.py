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


def test_decoy_probe_credits_a_real_target_first_and_keeps_the_original_cap():
    from scripts.decoys import detections, partition

    real = [0.4, 0.5, 0, 0, 0, 0.4, 0.5, 0, 4]
    fake = [0.401, 0.5, 0, 0, 0, 0.401, 0.5, 0, 7]
    padding = [0, 0, -1, 0, 0, 0, 0, 0, 0]
    newly_visible = [0.7, 0.8, 0, 0, 0, 0.7, 0.8, 0, 8]
    available, decoys = partition([real, fake, padding], [real, newly_visible, padding])
    assert available == [real] and decoys == [fake]
    cue = Intent(0.401, 0.5, 0, 0.0, 0.0, 0.4, 0.5, 0, 1, 0.8, 0.95)
    assert detections([cue], available, decoys) == (1, 0)
    assert detections([cue], [], decoys) == (0, 1)
    assert detections([cue, cue], available, decoys) == (1, 1)


def test_frozen_visual_report_counts_and_model_identity():
    import pytest

    from scripts.check_visual import verify
    from scripts.protocol import PROTOCOL
    from scripts.results import load

    plan = load(PROTOCOL)
    evidence = load(PROTOCOL.with_name("visual-examples.json"))
    results = load(PROTOCOL.with_name("visual.json"))
    verify(plan, evidence, results)
    assert results["examples"] == 4464
    assert results["reports"][1]["threshold"] == plan["settings"]["threshold"]
    with pytest.raises(ValueError, match="model"):
        verify(plan, evidence, dict(results, model_sha256="0" * 64))
    with pytest.raises(ValueError, match="counts"):
        verify(plan, dict(evidence, near_contact=1), results)
    results["reports"][1]["all"]["f1"] = 1
    with pytest.raises(ValueError, match="metrics"):
        verify(plan, evidence, results)
