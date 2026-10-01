import numpy as np

from scripts.module_map_cut_study.symmetry_bound_changes import (
    compare_endpoints,
    histogram_record,
)


def test_displacement_sign_transition_tie_and_roundoff():
    old = np.array([[100, -2, 2, 0, 100], [100, -10, 10, 0, 100], [1, 1, 1, 1, 1]])
    new = np.array([[200, -10, 10, 0, 200], [200, -2, 2, 0, 200], [1, 1, 1, 1, 1]])
    a = np.array([[-2, 2], [-3, 3], [1, 1.0]])
    b = np.array([[-3, 3], [-2, 2], [1, np.nextafter(1.0, 2.0)]])
    result = compare_endpoints(a, b, old, new, 3)
    np.testing.assert_array_equal(result["delta"][:2], [[1, 1], [-1, -1]])
    np.testing.assert_array_equal(result["category"], [[1, 1], [2, 2], [4, 4]])
    assert result["unchanged"][2].all()
    assert not result["exact"][2, 1]


def test_weighted_histogram_conserves_tails_invalid_zero_rms_and_unchanged():
    delta = np.array([-3.0, -1.0, 0.0, 1.0, 3.0, 2.0, np.nan])
    valid = np.array([True] * 6 + [False])
    rms = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    weight = np.arange(1.0, 8.0)
    record = histogram_record(
        delta,
        np.zeros(7, dtype=int),
        weight,
        np.ones(7, dtype=bool),
        valid,
        delta == 0,
        delta == 0,
        rms,
        np.zeros(7, dtype=int),
        np.zeros(7, dtype=int),
        np.array([-2.0, 0.0, 0.5, 2.0]),
        True,
    )
    assert record["total"] == 28
    assert record["below"] == 1
    assert record["above"] == 5
    assert record["unchanged"] == 3
    assert record["zero_rms"] == 6
    assert record["invalid"] == 7
    np.testing.assert_array_equal(record["hist"][0], [2, 0, 4])
    assert np.sum(record["transitions"]) == 21
    assert record["category_movement"]["widened"] == [9, 0, 0, 0, 0]
    assert record["category_movement"]["tightened"] == [3, 0, 0, 0, 0]
