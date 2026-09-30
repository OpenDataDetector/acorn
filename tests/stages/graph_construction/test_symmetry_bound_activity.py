import numpy as np

from scripts.module_map_cut_study.symmetry_bound_activity import bound_activity


def test_active_bounds_distinguish_extrema_rms_mixed_ties_and_empty():
    stats = np.array(
        [
            [100, -10, 10, 0, 100],
            [2, -1, 1, 0, 2],
            [100, -2, 10, 0, 100],
            [100, -3, 3, 0, 100],
            [2, 1, 1, 2, 2],
            [0, np.inf, -np.inf, 0, 0],
        ]
    )
    state, rms = bound_activity(stats, 3)
    np.testing.assert_array_equal(
        state, [[1, 1], [0, 0], [0, 1], [2, 2], [2, 2], [-1, -1]]
    )
    np.testing.assert_array_equal(rms[:5], [1, 1, 1, 1, 0])
