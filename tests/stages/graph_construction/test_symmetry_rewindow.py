import numpy as np
import pytest

from scripts.module_map_cut_study.symmetry_rewindow import narrower_bounds


def test_three_rms_uses_saved_population_moments_and_extrema():
    # Eleven observations: nine zeros and two symmetric outliers.
    stats = np.array([[11, -10, 10, 0, 200], [100, -10, 10, 0, 200]])
    low, high = narrower_bounds(
        stats, 3, np.array([-10.0, -6.0]), np.array([10.0, 6.0])
    )
    np.testing.assert_allclose(low, [-10, -3 * np.sqrt(2)])
    np.testing.assert_allclose(high, [10, 3 * np.sqrt(2)])


def test_rewindow_refuses_inconsistent_source_windows():
    with pytest.raises(ValueError, match="source windows"):
        narrower_bounds(
            np.array([[100, -10, 10, 0, 200]]), 3, np.array([-1.0]), np.array([1.0])
        )


def test_rewindow_tolerates_only_roundoff_at_source_extrema():
    low, high = narrower_bounds(
        np.array([[2, 1, 1, 2, 2]]), 3, np.array([1.0 + 1e-15]), np.array([1.0 + 1e-15])
    )
    np.testing.assert_array_equal(low, high)
