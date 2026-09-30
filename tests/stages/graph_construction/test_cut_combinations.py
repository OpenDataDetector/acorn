import numpy as np

from scripts.module_map_cut_study.cut_combinations import (
    add_support,
    subset_masks,
    verify_nested,
)


def test_all_subsets_match_direct_cuts_including_invalid_and_unknown():
    existing = np.array([[0.0], [0.0], [2.0], [0.0]])
    physics = np.array([[0, 2, 0, 2], [np.nan, 0, 2, 0], [0, 0, 0, 0], [9] * 4])
    indices = np.array([0, 0, 0, 1])
    old = np.array([[[-1.0, 1.0]], [[-1.0, 1.0]]])
    new = np.array([[[-1.0, 1.0]] * 4, [[-np.inf, np.inf]] * 4])
    actual = subset_masks(existing, physics, indices, old, new)
    expected = np.zeros((4, 16), dtype=bool)
    for row in range(4):
        for subset in range(16):
            expected[row, subset] = abs(existing[row, 0]) <= 1 and all(
                not (subset & (1 << cut))
                or not np.isfinite(physics[row, cut])
                or new[indices[row], cut, 0]
                <= physics[row, cut]
                <= new[indices[row], cut, 1]
                for cut in range(4)
            )
    np.testing.assert_array_equal(actual, expected)


def test_edge_union_requires_all_selected_cuts_on_the_same_triplet():
    supports = np.array([[0, 1], [0, 2]])
    bounds = np.array([[[-1.0, 1.0]] * 4])
    keep = subset_masks(
        np.zeros((2, 1)),
        np.array([[0, 2, 0, 0], [2, 0, 0, 0]]),
        np.zeros(2, dtype=int),
        np.array([[[-1.0, 1.0]]]),
        bounds,
    )
    graphs = np.zeros((16, 3), dtype=bool)
    add_support(graphs, supports, keep)
    np.testing.assert_array_equal(graphs[0], [True, True, True])
    np.testing.assert_array_equal(graphs[1], [True, True, False])
    np.testing.assert_array_equal(graphs[2], [True, False, True])
    assert not graphs[3].any()
    verify_nested(graphs)


def test_nesting_detects_an_edge_restored_by_an_additional_cut():
    import pytest

    graphs = np.zeros((16, 3), dtype=bool)
    graphs[3, 0] = True
    with pytest.raises(ValueError, match="not nested"):
        verify_nested(graphs)
