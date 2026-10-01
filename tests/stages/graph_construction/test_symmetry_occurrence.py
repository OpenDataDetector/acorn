import numpy as np

from scripts.module_map_cut_study.symmetry_occurrence import add_supports


def test_occurrence_cut_preserves_edges_supported_by_other_triplets():
    supports = np.array([[0, 1], [1, 2], [2, 3]])
    accepted = np.array([True, True, False])
    graph = np.zeros(4, dtype=bool)
    add_supports(graph, supports, accepted, np.array([1, 2, 10]), 2)
    np.testing.assert_array_equal(graph, [False, True, True, False])


def test_pooled_occurrences_can_rescue_a_singleton_connection():
    supports, accepted = np.array([[0, 1]]), np.array([True])
    for count, expected in ((1, False), (3, True)):
        graph = np.zeros(2, dtype=bool)
        add_supports(graph, supports, accepted, np.array([count]), 2)
        np.testing.assert_array_equal(graph, [expected, expected])
