import pytest

from scripts.module_map_cut_study.combination_scatter import combination_points


def summary():
    order = ["circle_d0", "curvature", "delta_curvature", "z_residual"]
    return dict(
        cut_order=order,
        subsets={
            str(i): dict(
                cuts=[name for bit, name in enumerate(order) if i & (1 << bit)],
                efficiency_loss=dict(value=i * 0.001),
                graph_reduction=dict(value=i * 0.01),
            )
            for i in range(16)
        },
    )


def test_plot_preserves_subset_identity_and_percentage_units():
    points = combination_points(summary())
    assert points[10] == (10, 1.0, 10.0)
    assert points[0] == (0, 0.0, 0.0)


def test_reject_inconsistent_cut_metadata_before_colouring():
    data = summary()
    data["subsets"]["10"]["cuts"] = ["circle_d0"]
    with pytest.raises(ValueError, match="cuts"):
        combination_points(data)
