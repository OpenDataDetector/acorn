import os

import numpy as np
import pytest

from scripts.module_map_cut_study.geometry import circle_features, PHYSICS_NAMES
from scripts.module_map_cut_study.native_physics import NativePhysics


def test_native_physics_matches_reference_and_checks_shape():
    path = os.environ.get("MMG_PHYSICS_LIBRARY")
    if not path:
        pytest.skip("Set MMG_PHYSICS_LIBRARY to the native batch library")
    model = NativePhysics(path)
    xyz = np.random.default_rng(42).normal(size=(1000, 3, 3)) * 100
    xyz[0, 1] = xyz[0, 0]
    expected = circle_features(xyz)
    actual = model(xyz)
    np.testing.assert_allclose(
        actual,
        np.column_stack([expected[n] for n in PHYSICS_NAMES]),
        rtol=1e-8,
        atol=1e-8,
        equal_nan=True,
    )
    with pytest.raises(ValueError, match="shape"):
        model(np.zeros((2, 4, 3)))
