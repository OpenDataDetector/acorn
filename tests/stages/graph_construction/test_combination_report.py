import numpy as np

from scripts.module_map_cut_study.combination_report import comparison_metrics
from scripts.module_map_cut_study.combination_plots import matrix_subsets


def test_matrix_covers_every_subset_with_correct_row_and_column_bits():
    indices = matrix_subsets()
    assert sorted(indices.ravel()) == list(range(16))
    np.testing.assert_array_equal(indices[:, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(indices[0], [0, 4, 8, 12])
    assert indices[-1, -1] == 15


def test_paired_effect_uses_absolute_truth_denominator_and_weighted_graph_counts():
    result = comparison_metrics(
        edges=np.array([50, 150]),
        kept=np.array([8, 16]),
        total=np.array([10, 20]),
        reference_edges=np.array([100, 300]),
        reference_kept=np.array([9, 18]),
    )
    assert result["edge_efficiency"]["value"] == 0.8
    assert result["efficiency_loss"]["value"] == 0.1
    assert result["graph_reduction"]["value"] == 0.5
    assert result["mean_edges"]["value"] == 100
