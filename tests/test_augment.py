import numpy as np

from phiramind.augment import optics, zoom


def test_zoom_preserves_the_center():
    image = np.zeros((33, 65, 3), dtype="uint8")
    image[16, 32] = 250
    for scale in (0.9, 1.09):
        out = zoom(image, scale)
        assert out[16, 32].tolist() == [250, 250, 250]
        assert out.shape == image.shape


def test_optical_effects_are_reproducible_preserve_shape_and_leave_input_intact():
    window = np.random.default_rng(5).integers(256, size=(3, 44, 78, 3), dtype="uint8")
    expected = window.copy()
    changed = 0
    for seed in range(36):
        left = np.asarray(optics(list(window), np.random.default_rng(seed)))
        right = np.asarray(optics(list(window), np.random.default_rng(seed)))
        assert left.shape == expected.shape and left.dtype == expected.dtype
        assert np.array_equal(left, right)
        changed += int(not np.array_equal(left, expected))
    assert 0 < changed < 36
    assert np.array_equal(window, expected)


def test_stage_fade_is_coherent_and_survives_a_dim_scene():
    from phiramind.augment import contrast

    image = np.zeros((33, 65, 3), dtype="uint8")
    image[12:21, 22:43] = (110, 170, 230)
    for seed in range(30):
        window = contrast([image] * 3, np.random.default_rng(seed))
        assert np.array_equal(window, contrast([image] * 3, np.random.default_rng(seed)))
        assert len(window) == 3 and all(im.dtype == image.dtype for im in window)
        assert all(im[16, 32].mean() > 30 for im in window)
        assert all(im[0, 0].sum() == 0 for im in window)
