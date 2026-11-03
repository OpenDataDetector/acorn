import numpy as np

from scripts.module_map_cut_study.strip_doublets import (
    coordinates,
    pair_values,
    scan,
    stage_masks,
)


def test_native_coordinates_wrap_and_zero_radial_gap():
    xyz = np.array([[-10.0, 0.01, 2.0], [-10.0, -0.01, 3.0]])
    c = coordinates(xyz)
    v = pair_values(c[0], c[1])
    assert abs(v[1]) < 0.003
    assert v[0] == v[2] == v[6] == 0
    assert v[5] == 1
    np.testing.assert_allclose(c[:, 3], np.arcsinh(xyz[:, 2] / c[:, 0]))


def test_leave_one_out_is_conditional_and_not_additive():
    assert stage_masks(15).tolist() == [True] * 5
    assert stage_masks(14).tolist() == [False, True, False, False, False]
    assert not stage_masks(12).any()


def test_rejection_distinguishes_redundant_cuts_and_empty_denominators():
    from scripts.module_map_cut_study.strip_doublet_plots import rejection

    counts = np.zeros(16, dtype=int)
    counts[15] = 10
    counts[12] = 90
    np.testing.assert_allclose(rejection(counts), 0)
    np.testing.assert_allclose(rejection(counts, False), [90, 90, 0, 0])
    assert np.isnan(rejection(np.zeros(16))).all()


def test_streamed_pairs_truth_boundaries_and_histogram_conservation():
    # One directed module pair, four candidates; exactly one passes both maps.
    c = coordinates(
        np.array(
            [[10.0, 0.0, 0.0], [10.0, 0.0, 10.0], [20.0, 0.0, 0.0], [20.0, 0.0, 30.0]]
        )
    )
    offsets = np.array([0, 2, 4])
    pairs = np.array([[0, 1]])
    bounds = np.full((2, 1, 4, 2), [-np.inf, np.inf])
    bounds[:, :, 3] = [0.0, 0.0]
    bounds[:, :, 0] = [0.0, 0.0]
    # Truth adjacency: 0 -> 2 (target), 1 -> 3 (other truth).
    ptr = np.array([0, 1, 2, 2, 2])
    dst = np.array([2, 3])
    labels = np.array([2, 1])
    ranges = np.tile([-1.0, 1.0], (8, 1))
    result = scan(
        c,
        offsets,
        pairs,
        bounds,
        np.ones((2, 1), bool),
        np.array([0]),
        np.array([0]),
        ptr,
        dst,
        labels,
        ranges,
        10,
        1,
    )
    masks, hist, joint, layers = result
    assert masks.sum() == 8
    assert masks[:, 0, :, 15].sum() == 2
    assert masks[:, 0, 2, 15].sum() == 2
    assert layers.sum() == masks.sum()
    for m in range(2):
        for stage in range(5):
            expected = sum(
                masks[m, 0, :, mask].sum()
                for mask in range(16)
                if stage_masks(mask)[stage]
            )
            np.testing.assert_array_equal(
                hist[m, stage, 0].sum(axis=(0, 2)), np.full(8, expected)
            )
    assert joint.sum() == 2
