import numpy as np

from scripts.module_map_cut_study.native_comparison import joint_masks, truth_mapping


def test_joint_cuts_require_same_triplet_and_leave_invalid_physics_uncut():
    existing = np.array([[0.0], [2.0], [0.0]])
    physics = np.array([[2.0], [0.0], [np.nan]])
    bounds = np.array([[[[-1.0, 1.0]]]])
    mask = joint_masks(existing, physics, np.zeros(3, dtype=int), bounds, bounds)
    np.testing.assert_array_equal(mask[:, 0], [False, False, True])


def test_truth_mapping_preserves_direction_and_original_edge_indices():
    edges = np.array([[5, 1, 2], [6, 2, 3]])
    truth = np.array([[2, 6, 5, 0], [3, 5, 6, 1]])
    labels, mapping = truth_mapping(edges, truth, 7)
    np.testing.assert_array_equal(labels, [True, False, True])
    np.testing.assert_array_equal(mapping, [2, -1, 0, -1])
