import numpy as np
import pytest

from scripts.module_map_cut_study.spatial_cuts import (
    edge_bins,
    histogram,
    retention_ratio,
)


def test_edges_use_cylindrical_midpoints_and_are_counted_once():
    xyz = np.array([[3.0, 4.0, -10.0], [-3.0, -4.0, 10.0], [0.0, 9.0, 30.0]])
    edges = np.array([[0, 1], [1, 2]])
    r_edges, z_edges = np.array([0, 6, 10]), np.array([-20, 10, 40])
    indices = edge_bins(xyz, edges, r_edges, z_edges)
    # Opposite transverse hits have midpoint radius 5, not Cartesian midpoint radius 0.
    np.testing.assert_array_equal(indices, [0, 3])
    np.testing.assert_array_equal(histogram(indices, 4), [1, 0, 0, 1])
    np.testing.assert_array_equal(
        histogram(indices, 4, np.array([False, True])), [0, 0, 0, 1]
    )


def test_edge_bins_include_final_boundary_and_reject_overflow():
    xyz = np.array([[0.0, 10.0, 40.0], [0.0, 10.0, 40.0]])
    edges = np.array([[0], [1]])
    np.testing.assert_array_equal(edge_bins(xyz, edges, [0, 6, 10], [-20, 10, 40]), [3])
    with pytest.raises(ValueError, match="outside"):
        edge_bins(xyz, edges, [0, 6, 9], [-20, 10, 40])


def test_ratio_uses_pooled_counts_masks_empty_bins_and_allows_old_reference_growth():
    ratio = retention_ratio(np.array([5, 7, 2]), np.array([10, 0, 1]), minimum=1)
    assert ratio[0] == 0.5 and ratio[2] == 2
    assert ratio.mask.tolist() == [False, True, False]
    ratio = retention_ratio(np.array([5, 7, 2]), np.array([10, 0, 1]), minimum=2)
    assert ratio.mask.tolist() == [False, True, True]
