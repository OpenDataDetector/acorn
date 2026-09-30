import numpy as np

from scripts.module_map_cut_study.spatial_efficiency import (
    efficiency_values,
    efficiency_ratio,
)


def test_absolute_efficiency_includes_truth_edges_missing_from_both_graphs():
    data = dict(
        methods=np.array(["old_rms4", "15"]),
        target=np.array([[[90, 0, 1]], [[80, 2, 1]]]),
        target_total=np.array([[100, 10, 1]]),
    )
    values = efficiency_values(data, "15", minimum=2)
    np.testing.assert_allclose(values.compressed(), [0.8, 0.2])
    assert values.mask.tolist() == [[False, False, True]]


def test_efficiency_masks_zero_truth_and_keeps_zero_efficiency():
    data = dict(
        methods=np.array(["old_rms4", "15"]),
        target=np.array([[[80, 0, 0, 1]], [[90, 0, 0, 1]]]),
        target_total=np.array([[100, 10, 0, 1]]),
    )
    values = efficiency_values(data, "15", minimum=2)
    np.testing.assert_allclose(values.compressed(), [0.9, 0])
    assert values.mask.tolist() == [[False, False, True, True]]


def test_efficiency_ratio_uses_common_truth_and_masks_undefined_reference():
    data = dict(
        methods=np.array(["old_rms4", "15"]),
        target=np.array([[[80, 0, 5, 1, 5]], [[90, 2, 4, 1, 0]]]),
        target_total=np.array([[100, 10, 10, 1, 10]]),
    )
    values = efficiency_ratio(data, "15", "old_rms4", minimum=2)
    np.testing.assert_allclose(values.compressed(), [1.125, 0.8, 0])
    assert values.mask.tolist() == [[False, True, False, True, False]]
