import numpy as np
from scripts.module_map_cut_study.map_research_evaluate import (
    pack_passes,
    group_assignment,
    accept_groups,
)


def test_feature_choices_invalid_physics_and_redundant_support():
    bounds = np.tile([-1.0, 1.0], (2, 14, 1))
    values = np.zeros((2, 14))
    values[0, 0] = 2
    values[1, 10] = np.nan
    a = pack_passes(values, bounds)
    relaxed = bounds.copy()
    relaxed[:, 0] = [-3, 3]
    b = pack_passes(values, relaxed)
    passes = np.column_stack([a, b])
    np.testing.assert_array_equal(
        accept_groups(passes, group_assignment([0] * 14)), [False, True]
    )
    assignment = [0] * 14
    assignment[0] = 1
    np.testing.assert_array_equal(
        accept_groups(passes, group_assignment(assignment)), [True, True]
    )
    support = np.array([[0, 1], [1, 2]])
    graph = np.zeros(3, dtype=bool)
    graph[support[accept_groups(passes, group_assignment([0] * 14))].ravel()] = True
    np.testing.assert_array_equal(graph, [False, True, True])
    # Disabling a failing cut must recover its support without rejecting NaN physics.
    assignment = [0] * 14
    assignment[0] = -1
    assert accept_groups(passes, group_assignment(assignment)).all()
