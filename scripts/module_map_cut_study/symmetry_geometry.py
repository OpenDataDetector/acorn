"""Validate common rigid transformations of complete ODD sensor footprints."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .manifest import sha256


def transform_matrix(angle, reflection):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, reflection]])


@dataclass
class SensorGeometry:
    ids: np.ndarray
    centres: np.ndarray
    corners: np.ndarray
    axes: np.ndarray
    kind: np.ndarray

    def match(self, matrix, position_tolerance=0.001, angle_tolerance=1e-5):
        transformed = self.centres @ matrix.T
        distance, indices = cKDTree(self.centres).query(transformed)
        good = (distance <= position_tolerance) & (self.kind == self.kind[indices])
        corners = self.corners @ matrix.T
        delta = corners[:, :, None] - self.corners[indices, None, :]
        distances = np.linalg.norm(delta, axis=-1)
        footprint = np.maximum(
            distances.min(axis=1).max(axis=1), distances.min(axis=2).max(axis=1)
        )
        good &= footprint <= position_tolerance
        rotated = np.einsum("ij,njk->nik", matrix, self.axes)
        # Axes are unoriented lines; their signs depend on the local convention.
        angular = np.linalg.norm(
            np.cross(rotated, self.axes[indices], axisa=1, axisb=1), axis=-1
        ).max(axis=1)
        good &= angular <= angle_tolerance
        if len(np.unique(indices[good])) != int(good.sum()):
            raise ValueError("Ambiguous, non-injective sensor mapping")
        return np.where(good, indices, -1), dict(
            centres=int((distance <= position_tolerance).sum()),
            sensors=int(good.sum()),
            max_position=float(distance[good].max(initial=0)),
            max_corner=float(footprint[good].max(initial=0)),
            max_axis=float(angular[good].max(initial=0)),
        )


def read_geometry(path):
    d = pd.read_csv(path)
    d = d[d.module_id > 0].reset_index(drop=True)
    if not d.bounds_type.isin([6, 7]).all():
        raise ValueError("Unsupported sensor bounds")
    centre = d[["cx", "cy", "cz"]].to_numpy()
    axes = d[[f"rot_{a}{b}" for a in "xyz" for b in "uvw"]].to_numpy().reshape(-1, 3, 3)
    local = np.zeros((len(d), 4, 3))
    for i, row in d.iterrows():
        if row.bounds_type == 6:
            x0, y0, x1, y1 = (row[f"bound_param{j}"] for j in range(4))
            local[i, :, :2] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        else:
            a, b, h = (row[f"bound_param{j}"] for j in range(3))
            local[i, :, :2] = [[-a, -h], [a, -h], [b, h], [-b, h]]
    corners = centre[:, None] + np.einsum("nij,nkj->nki", axes, local)
    volumes = d.volume_id.to_numpy(dtype=np.int64)
    ids = (
        (volumes << 48)
        | (d.layer_id.to_numpy(dtype=np.int64) << 32)
        | d.module_id.to_numpy(dtype=np.int64)
    )
    technology = d.volume_id.map(
        {16: 0, 17: 0, 18: 0, 23: 1, 24: 1, 25: 1, 28: 2, 29: 3, 30: 2}
    )
    if technology.isna().any():
        raise ValueError("Unknown readout technology")
    properties = np.column_stack(
        (technology, d.module_t, d.pitch_u, d.pitch_v, d.bounds_type)
    )
    _, kind = np.unique(properties, axis=0, return_inverse=True)
    return SensorGeometry(ids, centre, corners, axes, kind), d


def candidate_angles(geometry):
    p = geometry.centres
    phi = np.arctan2(p[:, 1], p[:, 0])
    radial = np.column_stack((np.hypot(p[:, 0], p[:, 1]), abs(p[:, 2])))
    neighbours = cKDTree(radial).query_ball_point(radial, 0.001)
    differences = np.concatenate(
        [phi[g] - phi[i] for i, g in enumerate(neighbours)]
    ) / (2 * np.pi)
    # ODD uses regular azimuthal segmentation; every proposal is checked in 3D.
    fractions = {Fraction(float(x % 1)).limit_denominator(10000) for x in differences}
    return np.array(sorted({float(x % 1) * 2 * np.pi for x in fractions}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path("/eos/user/b/bhuth/odd-json/odd-gen1-detectors.csv"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    geometry, frame = read_geometry(args.geometry)
    angles = candidate_angles(geometry)
    mappings, records = [], []
    seen = set()
    for reflection in (1, -1):
        for angle in angles:
            matrix = transform_matrix(angle, reflection)
            mapping, audit = geometry.match(matrix)
            if not audit["sensors"] or (reflection == 1 and abs(angle) < 1e-12):
                continue
            key = (reflection, mapping.tobytes())
            if key in seen:
                continue
            seen.add(key)
            inverse, _ = geometry.match(matrix.T)
            good = mapping >= 0
            np.testing.assert_array_equal(inverse[mapping[good]], np.flatnonzero(good))
            sensitivity = {}
            for scale in (0.1, 10):
                _, probe = geometry.match(matrix, 0.001 * scale, 1e-5 * scale)
                sensitivity[str(scale)] = probe["sensors"]
            records.append(
                dict(
                    angle=float(angle),
                    reflection=reflection,
                    slope_exact=bool(abs(np.sin(angle)) < 1e-10),
                    sensitivity=sensitivity,
                    **audit,
                )
            )
            mappings.append(mapping.astype(np.int32))
    np.savez_compressed(
        args.output / "geometry.npz",
        ids=geometry.ids,
        centres=geometry.centres,
        volume=frame.volume_id,
        layer=frame.layer_id,
        mappings=np.stack(mappings),
    )
    result = dict(
        geometry=str(args.geometry),
        sha256=sha256(args.geometry),
        sensors=len(geometry.ids),
        candidate_angles=len(angles),
        transforms=records,
    )
    (args.output / "geometry.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            dict(
                sensors=len(geometry.ids),
                transforms=len(records),
                slope_exact=[x for x in records if x["slope_exact"]],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
