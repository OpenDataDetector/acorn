import sys

sys.path.append("../../acorn")

import numpy as np
import pandas as pd
import pytest

from acorn.stages.data_reading.models.colliderml_geometry import (
    STRIP_HALF_LENGTH_MM,
    build_strip_endpoint_table,
)


def _rot_z(theta):
    """Rotation matrix (columns = u,v,w axes in global frame) for a rotation about z."""
    c, s = np.cos(theta), np.sin(theta)
    # u = (c, s, 0), v = (-s, c, 0), w = (0, 0, 1)
    return {
        "rot_xu": c,
        "rot_yu": s,
        "rot_zu": 0.0,
        "rot_xv": -s,
        "rot_yv": c,
        "rot_zv": 0.0,
        "rot_xw": 0.0,
        "rot_yw": 0.0,
        "rot_zw": 1.0,
    }


def _make_detector_csv(tmp_path):
    """One pixel, one short-strip, and one long-strip module, with a non-trivial rotation."""
    rows = []

    # Pixel (volume 17), identity rotation, rectangle bounds, half-v = 5mm (module bound,
    # irrelevant since pixel half-length is hardcoded to 0).
    rows.append(
        dict(
            volume_id=17,
            layer_id=2,
            module_id=5,
            cx=10.0,
            cy=0.0,
            cz=0.0,
            **_rot_z(0.0),
            bounds_type=6,
            bound_param0=-3.0,
            bound_param1=-5.0,
            bound_param2=3.0,
            bound_param3=5.0,
            bound_param4=0,
            bound_param5=0,
            bound_param6=0,
        )
    )

    # Short strip (volume 24), rotated 30 degrees about z, rectangle bounds with a large
    # module half-v (54mm) but a small hardcoded segmentation half-length (0.25mm).
    rows.append(
        dict(
            volume_id=24,
            layer_id=4,
            module_id=7,
            cx=0.0,
            cy=20.0,
            cz=0.0,
            **_rot_z(np.pi / 6),
            bounds_type=6,
            bound_param0=-4.0,
            bound_param1=-54.0,
            bound_param2=4.0,
            bound_param3=54.0,
            bound_param4=0,
            bound_param5=0,
            bound_param6=0,
        )
    )

    # Long strip barrel (volume 29), rotated 90 degrees about z, rectangle bounds with
    # module half-v == the hardcoded strip half-length (54mm), single-bin segmentation.
    rows.append(
        dict(
            volume_id=29,
            layer_id=3,
            module_id=2,
            cx=0.0,
            cy=0.0,
            cz=30.0,
            **_rot_z(np.pi / 2),
            bounds_type=6,
            bound_param0=-5.0,
            bound_param1=-54.0,
            bound_param2=5.0,
            bound_param3=54.0,
            bound_param4=0,
            bound_param5=0,
            bound_param6=0,
        )
    )

    df = pd.DataFrame(rows)
    csv_path = tmp_path / "detectors.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def _module_id(volume_id, layer_id, surface_id):
    return (int(volume_id) << 48) | (int(layer_id) << 32) | int(surface_id)


def test_pixel_endpoints_are_zero_vector(tmp_path):
    csv_path = _make_detector_csv(tmp_path)
    table = build_strip_endpoint_table(csv_path)

    mid = _module_id(17, 2, 5)
    row = table.set_index("module_id").loc[mid]
    assert row[["half_dx", "half_dy", "half_dz"]].abs().max() == 0.0


def test_short_strip_half_length_and_direction(tmp_path):
    csv_path = _make_detector_csv(tmp_path)
    table = build_strip_endpoint_table(csv_path)

    mid = _module_id(24, 4, 7)
    row = table.set_index("module_id").loc[mid]
    half_vec = row[["half_dx", "half_dy", "half_dz"]].to_numpy(dtype=float)

    expected_half_len = STRIP_HALF_LENGTH_MM[24]
    assert np.isclose(np.linalg.norm(half_vec), expected_half_len)

    theta = np.pi / 6
    expected_v_axis = np.array([-np.sin(theta), np.cos(theta), 0.0])
    assert np.allclose(half_vec / expected_half_len, expected_v_axis, atol=1e-9)


def test_long_strip_spans_full_module(tmp_path):
    csv_path = _make_detector_csv(tmp_path)
    table = build_strip_endpoint_table(csv_path)

    mid = _module_id(29, 3, 2)
    row = table.set_index("module_id").loc[mid]
    half_vec = row[["half_dx", "half_dy", "half_dz"]].to_numpy(dtype=float)

    expected_half_len = STRIP_HALF_LENGTH_MM[29]
    assert np.isclose(np.linalg.norm(half_vec), expected_half_len)

    theta = np.pi / 2
    expected_v_axis = np.array([-np.sin(theta), np.cos(theta), 0.0])
    assert np.allclose(half_vec / expected_half_len, expected_v_axis, atol=1e-9)


def test_endpoints_bracket_hit_and_average_to_hit(tmp_path):
    csv_path = _make_detector_csv(tmp_path)
    table = build_strip_endpoint_table(csv_path)

    mid = _module_id(29, 3, 2)
    half_vec = (
        table.set_index("module_id")
        .loc[mid, ["half_dx", "half_dy", "half_dz"]]
        .to_numpy(dtype=float)
    )

    hit_xyz = np.array([1.0, 2.0, 30.0])
    top = hit_xyz + half_vec
    bottom = hit_xyz - half_vec

    assert np.allclose((top + bottom) / 2, hit_xyz)
    assert np.isclose(np.linalg.norm(top - bottom), 2 * STRIP_HALF_LENGTH_MM[29])


def test_inconsistent_long_strip_half_length_raises(tmp_path):
    """A long-strip module whose CSV module bound doesn't match the hardcoded half-length
    must raise, since the hardcoded constants are only valid if they agree with the geometry
    actually being processed."""
    rows = [
        dict(
            volume_id=29,
            layer_id=3,
            module_id=2,
            cx=0.0,
            cy=0.0,
            cz=30.0,
            **_rot_z(0.0),
            bounds_type=6,
            bound_param0=-5.0,
            bound_param1=-10.0,  # module half-v = 10mm, inconsistent with hardcoded 54mm
            bound_param2=5.0,
            bound_param3=10.0,
            bound_param4=0,
            bound_param5=0,
            bound_param6=0,
        )
    ]
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "bad_detectors.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        build_strip_endpoint_table(csv_path)


def test_short_strip_half_length_exceeding_module_raises(tmp_path):
    """A non-long-strip module whose hardcoded half-length exceeds the module's own extent
    is geometrically impossible and must raise."""
    rows = [
        dict(
            volume_id=24,
            layer_id=4,
            module_id=7,
            cx=0.0,
            cy=20.0,
            cz=0.0,
            **_rot_z(0.0),
            bounds_type=6,
            bound_param0=-4.0,
            bound_param1=-0.1,  # module half-v = 0.1mm, smaller than hardcoded 0.25mm
            bound_param2=4.0,
            bound_param3=0.1,
            bound_param4=0,
            bound_param5=0,
            bound_param6=0,
        )
    ]
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "bad_detectors2.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        build_strip_endpoint_table(csv_path)
