"""
Strip-endpoint geometry helper for the ColliderML reader.

ColliderML gives a single 3D point per hit. For pixels that point is a genuine cluster
centroid; for strips it is the centre of the readout cell, and the cell's extent/orientation
along the local v (strip) axis is lost. This module reconstructs that extent from the ODD
gen1 detector geometry CSV plus a hardcoded readout-segmentation table, so the reader can add
top_{x,y,z}/bottom_{x,y,z} = hit_{x,y,z} +/- half-extent-vector.

The segmentation half-lengths below are derived from
/shared/actsdev/main/Examples/Configs/odd-digi-geometric-config.json and independently
verified against real hit data (see agent_doc/odd_strip_features/PROGRESS.md). They are
hardcoded rather than read from that file at runtime so the reader does not depend on
/shared/actsdev paths.
"""

import numpy as np
import pandas as pd

# Half-length of the readout cell along the local v (strip) axis, in mm, per ODD volume_id.
STRIP_HALF_LENGTH_MM = {
    16: 0.0,
    17: 0.0,
    18: 0.0,  # pixel: point-like, top == bottom == hit
    23: 0.25,
    24: 0.25,
    25: 0.25,  # short strip: 0.5 mm macro-pixel cell
    28: 78.0,
    29: 54.0,
    30: 78.0,  # long strip: single bin spans the whole module
}

# Volumes whose hardcoded half-length is expected to equal the full module half-extent
# (single-bin segmentation along v).
_LONG_STRIP_VOLUMES = {28, 29, 30}

_RECTANGLE_BOUNDS_TYPE = 6
_TRAPEZOID_BOUNDS_TYPE = 7


def _module_half_v_extent(detector: pd.DataFrame) -> pd.Series:
    """Half-extent of the module along local v, from the ACTS bounds parameters."""
    half_v = pd.Series(np.nan, index=detector.index, dtype=float)

    is_rect = detector["bounds_type"] == _RECTANGLE_BOUNDS_TYPE
    half_v.loc[is_rect] = (
        detector.loc[is_rect, "bound_param3"] - detector.loc[is_rect, "bound_param1"]
    ) / 2.0

    is_trap = detector["bounds_type"] == _TRAPEZOID_BOUNDS_TYPE
    half_v.loc[is_trap] = detector.loc[is_trap, "bound_param2"]

    return half_v


def build_strip_endpoint_table(
    detector_csv, half_lengths=STRIP_HALF_LENGTH_MM
) -> pd.DataFrame:
    """
    Build a per-module table of half-extent vectors along the local v (strip) axis.

    Returns a DataFrame with columns [module_id, half_dx, half_dy, half_dz], where
    module_id == (volume_id << 48) | (layer_id << 32) | surface_id, matching the composite
    id already computed by ColliderMLReader. top = hit + half_d*, bottom = hit - half_d*.
    """
    detector = pd.read_csv(detector_csv)

    sensitive = detector[
        detector["bounds_type"].isin([_RECTANGLE_BOUNDS_TYPE, _TRAPEZOID_BOUNDS_TYPE])
    ].copy()

    sensitive["module_half_v"] = _module_half_v_extent(sensitive)

    half_len = sensitive["volume_id"].map(half_lengths)
    if half_len.isna().any():
        missing = sorted(sensitive.loc[half_len.isna(), "volume_id"].unique().tolist())
        raise ValueError(
            f"No hardcoded STRIP_HALF_LENGTH_MM entry for sensitive volume_id(s): {missing}"
        )
    sensitive["half_len"] = half_len

    is_long_strip = sensitive["volume_id"].isin(_LONG_STRIP_VOLUMES)

    long_strip_mismatch = is_long_strip & ~np.isclose(
        sensitive["half_len"], sensitive["module_half_v"], atol=1e-3
    )
    if long_strip_mismatch.any():
        bad = sensitive.loc[
            long_strip_mismatch, ["volume_id", "layer_id", "module_id", "module_half_v"]
        ]
        raise ValueError(
            "Long-strip hardcoded half-length does not match the module's half-extent "
            f"in the detector CSV (must be equal, single-bin segmentation): \n{bad}"
        )

    exceeds_module = (~is_long_strip) & (
        sensitive["half_len"] > sensitive["module_half_v"] + 1e-6
    )
    if exceeds_module.any():
        bad = sensitive.loc[
            exceeds_module, ["volume_id", "layer_id", "module_id", "module_half_v"]
        ]
        raise ValueError(
            "Hardcoded half-length exceeds the module's own half-extent in the detector "
            f"CSV (geometrically impossible): \n{bad}"
        )

    v_axis = sensitive[["rot_xv", "rot_yv", "rot_zv"]].to_numpy(dtype=float)
    half_vec = v_axis * sensitive["half_len"].to_numpy(dtype=float)[:, None]

    vol_arr = sensitive["volume_id"].to_numpy(dtype=np.int64)
    lay_arr = sensitive["layer_id"].to_numpy(dtype=np.int64)
    surf_arr = sensitive["module_id"].to_numpy(dtype=np.int64)
    module_id = (vol_arr << 48) | (lay_arr << 32) | surf_arr

    return pd.DataFrame(
        {
            "module_id": module_id,
            "half_dx": half_vec[:, 0],
            "half_dy": half_vec[:, 1],
            "half_dz": half_vec[:, 2],
        }
    )
