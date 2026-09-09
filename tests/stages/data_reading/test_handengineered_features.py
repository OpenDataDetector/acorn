import sys

sys.path.append("../../acorn")

import numpy as np
import pandas as pd
import pytest

from acorn.stages.data_reading.data_reading_stage import EventReader


def _make_reader(hit_features):
    return EventReader({"feature_sets": {"hit_features": hit_features}})


def _make_hits():
    return pd.DataFrame(
        {
            "hit_x": [1.0, 2.0],
            "hit_y": [3.0, -4.0],
            "hit_hardware": ["STRIP", "STRIP"],
            "hit_top_x": [1.5, 2.5],
            "hit_top_y": [3.5, -3.5],
            "hit_bottom_x": [0.5, 1.5],
            "hit_bottom_y": [2.5, -4.5],
        }
    )


@pytest.mark.parametrize("endpoint", ["top", "bottom"])
def test_endpoint_r_phi_computed(endpoint):
    reader = _make_reader([f"hit_{endpoint}_r", f"hit_{endpoint}_phi"])
    hits = reader._add_handengineered_features(_make_hits())

    x, y = hits[f"hit_{endpoint}_x"], hits[f"hit_{endpoint}_y"]
    np.testing.assert_allclose(hits[f"hit_{endpoint}_r"], np.sqrt(x**2 + y**2))
    np.testing.assert_allclose(hits[f"hit_{endpoint}_phi"], np.arctan2(y, x))


@pytest.mark.parametrize("endpoint", ["top", "bottom"])
@pytest.mark.parametrize("feature", ["r", "phi"])
def test_endpoint_r_phi_missing_coords_raises(endpoint, feature):
    reader = _make_reader([f"hit_{endpoint}_{feature}"])
    hits = _make_hits().drop(columns=[f"hit_{endpoint}_x"])

    with pytest.raises(ValueError, match=f"hit_{endpoint}_{feature}"):
        reader._add_handengineered_features(hits)


def test_endpoint_r_phi_not_requested_not_added():
    reader = _make_reader(["hit_x", "hit_y"])
    hits = reader._add_handengineered_features(_make_hits())

    assert "hit_top_r" not in hits.columns
    assert "hit_top_phi" not in hits.columns
    assert "hit_bottom_r" not in hits.columns
    assert "hit_bottom_phi" not in hits.columns
