import numpy as np

from scripts.module_map_cut_study.native_scalar import (
    fixed_bounds,
    keep_triplets,
    add_support,
    training_count_diagnostics,
)


def test_training_count_diagnostic_excludes_fake_triplets():
    counts = np.repeat(np.array([0, 1, 5, 100])[:, None], 4, axis=1)
    kept = np.ones((4, 4, 5), dtype=bool)
    kept[1, :, 0] = False
    kept[1, :, 4] = False
    kept[3] = False
    total, failed = training_count_diagnostics(
        kept, np.arange(4), counts, np.array([True, True, True, False])
    )
    np.testing.assert_array_equal(total, [1, 1, 0, 1, 0, 0, 0, 0])
    assert failed[1, :, 0].sum() == 4
    assert failed[1, :, 4].sum() == 4
    assert failed.sum() == 8


def test_fixed_bounds_caps_rms_and_leaves_missing_uncut():
    count = np.array([[100, 0]])
    low = np.array([[0.0, np.inf]])
    high = np.array([[100.0, -np.inf]])
    bounds = fixed_bounds(
        count, low, high, np.array([[100.0, 0.0]]), np.array([[10000.0, 0.0]])
    )
    assert bounds.shape == (4, 1, 2, 2)
    np.testing.assert_array_equal(bounds[0, 0, 0], [0, 100])
    for i, n in enumerate((2, 3, 4), 1):
        np.testing.assert_allclose(bounds[i, 0, 0], [0, 1 + n * np.sqrt(99)])
    assert np.isneginf(bounds[:, 0, 1, 0]).all()
    assert np.isposinf(bounds[:, 0, 1, 1]).all()


def test_combination_is_applied_before_edge_union():
    bounds = np.broadcast_to(np.array([-1.0, 1.0]), (4, 1, 4, 2))
    values = np.array([[0.0, 2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
    kept = keep_triplets(values, np.array([0, 0]), bounds)
    assert kept.shape == (2, 4, 5)
    edges = np.zeros((3, 4, 5), dtype=bool)
    add_support(edges, np.array([[0, 1], [0, 2]]), kept)
    assert edges[0, :, :4].all()
    assert not edges[0, :, 4].any()


def test_bounds_inclusive_and_invalid_coordinates_uncut():
    bounds = np.broadcast_to(np.array([-1.0, 1.0]), (4, 1, 4, 2))
    values = np.array([[-1.0, 1.0, np.nan, 0.0]])
    assert keep_triplets(values, np.array([0]), bounds).all()
