import numpy as np
import pytest

from scripts.module_map_cut_study.symmetry import pool_statistics, rms_bounds
from scripts.module_map_cut_study.symmetry_geometry import (
    SensorGeometry,
    transform_matrix,
)
from scripts.module_map_cut_study.symmetry_maps import (
    merge_links,
    labels,
    encode,
    locate,
    canonical_sign,
)
from scripts.module_map_cut_study.symmetry_evaluation import variant_masks
from scripts.module_map_cut_study.geometry import existing_features, circle_features
from scripts.module_map_cut_study.symmetry_maps import write_maps
from scripts.module_map_cut_study.extract import MapIndex
from scripts.module_map_cut_study.symmetry_root_export import validate_native_schema


def test_reflected_pool_matches_explicit_samples():
    samples = [np.array([1.0, 2.0]), np.array([-4.0, -3.0])]
    stats = np.array(
        [[len(x), x.min(), x.max(), x.sum(), (x * x).sum()] for x in samples]
    )
    pooled = pool_statistics(stats, np.array([0, 0]), np.array([1, -1]))
    np.testing.assert_allclose(pooled[0], [4, 1, 4, 10, 30])
    np.testing.assert_allclose(pooled[1], [4, -4, -1, -10, 30])


def test_identity_and_empty_statistics():
    stats = np.array([[0, np.inf, -np.inf, 0, 0], [2, 3, 3, 6, 18]])
    pooled = pool_statistics(stats, np.array([0, 1]), np.ones(2))
    np.testing.assert_array_equal(pooled, stats)
    low, high = rms_bounds(pooled)
    np.testing.assert_array_equal(low, [-np.inf, 3])
    np.testing.assert_array_equal(high, [np.inf, 3])


def test_each_feature_uses_its_own_count():
    stats = np.array([[10, 2, 2, 20, 40], [30, 4, 4, 120, 480]])
    pooled = pool_statistics(stats, np.zeros(2, dtype=int), np.ones(2))
    np.testing.assert_array_equal(pooled[:, 0], [40, 40])
    np.testing.assert_allclose(pooled[:, 3] / pooled[:, 0], 3.5)
    np.testing.assert_array_equal(rms_bounds(stats)[0], [2, 4])


def test_pool_is_order_independent_and_zero_count_does_not_set_extrema():
    stats = np.array([[0, 0, 0, 0, 0], [2, 3, 4, 7, 25], [1, -2, -2, -2, 4]])
    groups, signs = np.array([0, 0, 0]), np.array([1, 1, -1])
    pooled = pool_statistics(stats, groups, signs)
    order = np.array([2, 0, 1])
    np.testing.assert_array_equal(
        pool_statistics(stats[order], groups[order], signs[order]), pooled[order]
    )
    np.testing.assert_array_equal(pooled[0], [3, 2, 4, 9, 29])


def test_sensor_mapping_requires_shape_and_readout_equivalence():
    centres = np.array([[10.0, 0, 2], [-10.0, 0, 2]])
    corners = np.array([[-1.0, -2, 0], [-1, 2, 0], [1, -2, 0], [1, 2, 0]])
    axes = np.broadcast_to(np.eye(3), (2, 3, 3)).copy()
    geometry = SensorGeometry(
        np.arange(2), centres, centres[:, None] + corners, axes, np.array([0, 0])
    )
    mapping, _ = geometry.match(transform_matrix(np.pi, 1))
    np.testing.assert_array_equal(mapping, [1, 0])
    geometry.corners[1, :, 0] += 0.1
    mapping, _ = geometry.match(transform_matrix(np.pi, 1))
    np.testing.assert_array_equal(mapping, [-1, -1])


def test_reflection_and_inverse_sensor_mapping():
    centres = np.array([[10.0, 0, 2], [10.0, 0, -2]])
    corners = np.array([[-1.0, -2, 0], [-1, 2, 0], [1, -2, 0], [1, 2, 0]])
    geometry = SensorGeometry(
        np.arange(2),
        centres,
        centres[:, None] + corners,
        np.broadcast_to(np.eye(3), (2, 3, 3)),
        np.array([0, 0]),
    )
    mapping, _ = geometry.match(transform_matrix(0, -1))
    np.testing.assert_array_equal(mapping[mapping], [0, 1])
    geometry.kind[1] = 1
    np.testing.assert_array_equal(geometry.match(transform_matrix(0, -1))[0], [-1, -1])


def test_group_closure_and_missing_keys():
    parent = np.arange(5)
    merge_links(parent, np.array([0, 1, 2]), np.array([1, 2, 0]))
    merge_links(parent, np.array([3]), np.array([4]))
    group = labels(parent)
    np.testing.assert_array_equal(group, [0, 0, 0, 1, 1])
    keys = encode(np.array([[0, 1, 2], [1, 2, 3]]), 5)
    index, present = locate(keys, np.array([keys[0], keys[1], keys[1] + 1]))
    np.testing.assert_array_equal(present, [True, True, False])
    np.testing.assert_array_equal(index[:2], [0, 1])


def test_variant_masks_require_all_cuts_and_present_topology():
    values = np.zeros((3, 14))
    values[1, 13] = 2
    values[2, 10:] = np.nan
    low, high = np.full((2, 3, 14), -1.0), np.full((2, 3, 14), 1.0)
    present = np.ones((2, 3), dtype=bool)
    present[1, 0] = False
    keep = variant_masks(values, np.arange(3), low, high, present)
    np.testing.assert_array_equal(keep, [[True, False], [False, False], [True, True]])


def test_canonical_sign_handles_a_first_module_on_the_reflection_plane():
    z = np.array([[0, 1, 2], [0, -1, -2], [0, 0, 0], [-1, 2, 3]])
    np.testing.assert_array_equal(canonical_sign(z), [1, -1, 0, -1])


def test_canonical_sign_ignores_geometry_roundoff_on_the_reflection_plane():
    z = np.array([[1e-16, -108.5, -217], [-1e-16, -108.5, -217], [1e-16, 0, -1e-16]])
    np.testing.assert_array_equal(canonical_sign(z), [-1, -1, 0])


def test_all_four_new_features_and_existing_features_transform_as_expected():
    xyz = np.array([[[40.0, 5, 10], [80, 15, 40], [140, 38, 85]]])
    original, physics = existing_features(xyz), circle_features(xyz)
    assert physics["valid"].all()
    for angle in (0, 0.7, np.pi):
        for reflection in (1, -1):
            mapped = xyz @ transform_matrix(angle, reflection).T
            current = existing_features(mapped)
            signs = np.array([reflection, 1, 1, reflection] * 2 + [1, reflection])
            tested = np.arange(10) if abs(np.sin(angle)) < 1e-10 else np.r_[0:8, 9]
            np.testing.assert_allclose(
                current[:, tested], (original * signs)[:, tested], atol=1e-12
            )
            new = circle_features(mapped)
            for name in ("d0", "curvature", "delta_curvature", "z_residual"):
                sign = reflection if name == "z_residual" else 1
                np.testing.assert_allclose(new[name], sign * physics[name], atol=1e-10)


def test_root_export_roundtrip_and_unified_doublet_windows(tmp_path):
    import uproot

    modules = np.array([[1, 2, 3], [1, 2, 4]], dtype=np.uint64)
    low, high = np.full((2, 14), -1.0), np.full((2, 14), 1.0)
    low[1, 0], high[1, 0] = -2, 3
    prefix = tmp_path / "test"
    write_maps(prefix, modules, low, high, 1.3)
    index = MapIndex.read(str(prefix) + ".triplets.root")
    np.testing.assert_array_equal(index.lower, low[:, :10])
    np.testing.assert_array_equal(index.upper, high[:, :10])
    with uproot.open(str(prefix) + ".doublets.root") as source:
        rows = source["TreeModuleDoublet"].arrays(library="np")
    selected = (rows["Module1"] == 1) & (rows["Module2"] == 2)
    np.testing.assert_array_equal(rows["z0min_12"][selected], [-2])
    np.testing.assert_array_equal(rows["z0max_12"][selected], [3])
    with pytest.raises(ValueError, match="native ROOT export"):
        validate_native_schema(str(prefix) + ".triplets.root")
