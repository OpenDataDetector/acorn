"""ODD gen1 digital centroid parity, not an exact cluster-size measurement."""

import numpy as np
import pandas as pd


PARITY_FEATURES = (
    "hit_long_strip_u_parity",
    "hit_short_strip_u_parity",
    "hit_short_strip_v_parity",
)


class StripParity:
    """Recover centre (1) versus midpoint (0) bits; inactive components are zero."""

    def __init__(self, detector_path):
        geometry = pd.read_csv(detector_path)
        geometry = geometry[geometry.bounds_type.isin([6, 7])].copy()
        ids = geometry[["volume_id", "layer_id", "module_id"]].to_numpy(np.int64)
        geometry.index = (ids[:, 0] << 48) | (ids[:, 1] << 32) | ids[:, 2]
        if not geometry.index.is_unique:
            raise ValueError("Duplicate sensitive module IDs in detector geometry")
        self.geometry = geometry

    def __call__(self, module_id, xyz):
        module_id = np.asarray(module_id, dtype=np.int64)
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.shape != (len(module_id), 3):
            raise ValueError("Expected one XYZ position per module ID")
        volume = module_id >> 48
        if not np.isin(volume, [16, 17, 18, 23, 24, 25, 28, 29, 30]).all():
            raise ValueError("Unsupported ODD gen1 volume")
        short = np.isin(volume, [23, 24, 25])
        long = np.isin(volume, [28, 29, 30])
        strip = short | long
        result = np.zeros((len(module_id), 3), dtype=np.float32)
        indices = self.geometry.index.get_indexer(module_id[strip])
        if (indices < 0).any():
            raise ValueError("Strip module IDs missing from detector geometry")
        geometry = self.geometry.iloc[indices]
        displacement = xyz[strip] - geometry[["cx", "cy", "cz"]].to_numpy()
        if not np.isfinite(displacement).all():
            raise ValueError("Strip positions must be finite")
        local = np.column_stack(
            [
                np.sum(
                    displacement
                    * geometry[[f"rot_{c}{axis}" for c in "xyz"]].to_numpy(),
                    axis=1,
                )
                for axis in "uv"
            ]
        )
        volume, short, long = volume[strip], short[strip], long[strip]
        pitch_u = np.where(short, 0.08, np.where(volume == 29, 0.1, 0.125))
        origin_u = np.where(
            short,
            np.where(volume == 24, -24.0, -56.4),
            np.where(volume == 29, -48.0, -70.0),
        )
        origin_v = np.where(volume == 24, -54.0, -78.0)
        pitch = np.column_stack([pitch_u, np.full(len(volume), 0.5)])
        q = 2 * (local - np.column_stack([origin_u, origin_v])) / pitch
        active = np.column_stack([np.ones(len(volume), dtype=bool), short])
        if not np.isfinite(q[active]).all():
            raise ValueError("Strip positions must be finite")
        residual = np.abs(q - np.rint(q)) * pitch / 2
        if (residual[active] > 0.0002).any():
            raise ValueError("Strip position is off the half-pitch grid (>0.0002 mm)")
        q[~active] = 0
        bits = np.rint(q).astype(np.int64) % 2
        result[strip] = np.column_stack(
            [bits[:, 0] * long, bits[:, 0] * short, bits[:, 1] * short]
        )
        return result
