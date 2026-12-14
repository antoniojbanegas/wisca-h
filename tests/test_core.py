import numpy as np

from wiscah.core import class_mean, local_wisca_consensus, wisca_h_prototype, wisca_scale


def test_wisca_scale_preserves_sign_and_magnitude_order():
    x = np.array([-2.0, -1.0, 0.5, 3.0], dtype=np.float32)
    got = wisca_scale(x)
    expected = np.array([-0.6, -0.2, 0.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_local_consensus_is_mean_of_scaled_explainers():
    maps = np.array([[[-2.0, 3.0]], [[-1.0, 2.0]]], dtype=np.float32)
    expected = np.stack([wisca_scale(m) for m in maps]).mean(axis=0)
    np.testing.assert_allclose(local_wisca_consensus(maps), expected)


def test_uniform_weighting_matches_class_mean():
    maps = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    np.testing.assert_allclose(wisca_h_prototype(maps, np.ones(3)), class_mean(maps))
