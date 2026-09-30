"""Independent geometry, population and distribution audits for symmetry maps."""

import argparse
import json
from pathlib import Path

import numpy as np
import uproot

from .symmetry_geometry import read_geometry
from .symmetry_maps import FEATURES, ODD, canonical_sign, columns, statistics


def audit_classes(run):
    description = json.loads((run / "geometry.json").read_text())
    sensors, _ = read_geometry(description["geometry"])
    geometry = np.load(run / "geometry.npz")
    topology = np.load(run / "topology.npz")
    ids = geometry["ids"]
    lookup = {int(key): i for i, key in enumerate(ids)}
    compact = np.array(
        [[lookup[int(key)] for key in row] for row in topology["modules"]]
    )
    p = geometry["centres"][compact]
    phi = np.arctan2(p[:, 0, 1], p[:, 0, 0])
    source = topology["source_index"]
    signs = canonical_sign(p[:, :, 2])
    signs = np.where(signs == 0, 1, signs)
    result = {}
    for mode in (
        "rotation",
        "reflection",
        "combined",
        "rotation_xy",
        "reflection_xy",
        "combined_xy",
    ):
        group = topology[mode]
        representative = np.full(int(group.max()) + 1, len(group), dtype=int)
        np.minimum.at(representative, group, np.arange(len(group)))
        other = representative[group]
        maximum = 0.0
        max_corner, max_axis = 0.0, 0.0
        for start in range(0, len(group), 10000):
            selected = slice(start, start + 10000)
            target = other[selected]
            angle = phi[target] - phi[selected]
            c, s = np.cos(angle), np.sin(angle)
            mapped = p[selected].copy()
            mapped[:, :, 0] = (
                c[:, None] * p[selected, :, 0] - s[:, None] * p[selected, :, 1]
            )
            mapped[:, :, 1] = (
                s[:, None] * p[selected, :, 0] + c[:, None] * p[selected, :, 1]
            )
            mapped[:, :, 2] *= (signs[selected] * signs[target])[:, None]
            residual = np.linalg.norm(mapped - p[target], axis=2).max()
            maximum = max(maximum, float(residual))
            assert residual < 0.001, (mode, residual)
            if mode.endswith("_xy"):
                assert np.max(np.abs(np.sin(angle))) < 1e-5
            matrix = np.zeros((len(target), 3, 3))
            matrix[:, 0, 0], matrix[:, 1, 1] = c, c
            matrix[:, 1, 0], matrix[:, 0, 1] = s, -s
            matrix[:, 2, 2] = signs[selected] * signs[target]
            a, b = compact[selected], compact[target]
            corners = np.einsum("nij,nmkj->nmki", matrix, sensors.corners[a])
            distance = np.linalg.norm(
                corners[:, :, :, None] - sensors.corners[b][:, :, None, :], axis=-1
            )
            corner_residual = float(
                max(distance.min(axis=-1).max(), distance.min(axis=-2).max())
            )
            assert corner_residual <= 0.001, (mode, corner_residual)
            axes = np.einsum("nij,nmjk->nmik", matrix, sensors.axes[a])
            axis_residual = np.linalg.norm(
                np.cross(axes, sensors.axes[b], axisa=2, axisb=2), axis=-1
            ).max()
            assert axis_residual <= 1e-5, (mode, axis_residual)
            max_corner = max(max_corner, corner_residual)
            max_axis = max(max_axis, float(axis_residual))
        original_groups, counts = np.unique(group[source], return_counts=True)
        result[mode] = dict(
            classes=len(original_groups),
            singleton_classes=int((counts == 1).sum()),
            member_quantiles=np.quantile(
                counts, [0, 0.25, 0.5, 0.75, 0.95, 1]
            ).tolist(),
            max_composed_centre_residual_mm=maximum,
            max_composed_corner_residual_mm=max_corner,
            max_composed_axis_residual=max_axis,
        )
        print(mode, "class audit passed", flush=True)
    print(json.dumps(result, indent=2))
    (run / "class_audit.json").write_text(json.dumps(result, indent=2))


def audit_statistics(run):
    config = json.loads((run / "maps.json").read_text())
    topology = np.load(run / "topology.npz")
    modules, source_index = topology["modules"], topology["source_index"]
    geometry = np.load(run / "geometry.npz")
    coordinates = dict(zip(geometry["ids"], geometry["centres"][:, 2]))
    sign = canonical_sign(np.array([[coordinates[x] for x in row] for row in modules]))
    sign = np.where(sign == 0, 1, sign)
    with uproot.open(
        Path(config["original"]) / "merged/through_1000.triplets.root"
    ) as file:
        raw = file["TreeModuleTriplet"].arrays(library="np")
    raw_modules = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    lookup = {tuple(row): i for i, row in enumerate(raw_modules)}
    order = np.array([lookup[tuple(row)] for row in modules[source_index]])
    raw = {k: v[order] for k, v in raw.items()}
    rng = np.random.default_rng(42)
    records = {}
    for mode in ("rotation", "reflection", "combined"):
        saved = np.load(run / "statistics" / f"{mode}.npz")
        record = {}
        for name in FEATURES:
            groups = topology[mode + "_xy"] if name == "diff_dydx" else topology[mode]
            original = statistics(raw, name)
            expected_sign = sign if name in ODD else np.ones(len(sign))
            pooled = saved[name]
            selected = rng.choice(source_index, size=40, replace=False)
            for row in selected:
                members = groups[source_index] == groups[row]
                observations = original[members]
                valid = observations[:, 0] > 0
                observations = observations[valid]
                relative = (
                    expected_sign[source_index[members]][valid] * expected_sign[row]
                )
                if len(observations):
                    minimum = np.where(
                        relative > 0, observations[:, 1], -observations[:, 2]
                    ).min()
                    maximum = np.where(
                        relative > 0, observations[:, 2], -observations[:, 1]
                    ).max()
                    expected = [
                        observations[:, 0].sum(),
                        minimum,
                        maximum,
                        (relative * observations[:, 3]).sum(),
                        observations[:, 4].sum(),
                    ]
                else:
                    expected = [0, np.inf, -np.inf, 0, 0]
                np.testing.assert_allclose(pooled[row], expected, rtol=1e-10, atol=1e-9)
            ratio = pooled[source_index, 0] / np.maximum(original[:, 0], 1)
            region = modules[source_index] >> 48
            categories = {
                "pixel": np.isin(region, [16, 17, 18]).all(axis=1),
                "short_strip": np.isin(region, [23, 24, 25]).all(axis=1),
                "long_strip": np.isin(region, [28, 29, 30]).all(axis=1),
                "barrel": np.isin(region, [17, 24, 29]).all(axis=1),
                "endcap": np.isin(region, [16, 18, 23, 25, 28, 30]).all(axis=1),
            }
            categories["transition"] = ~categories["barrel"] & ~categories["endcap"]
            record[name] = {
                label: dict(
                    rows=int(mask.sum()),
                    pooled=int((ratio[mask] > 1).sum()),
                    median_gain=float(np.median(ratio[mask])),
                )
                for label, mask in categories.items()
                if mask.any()
            }
        arrays = np.load(run / "maps" / f"{mode}_expanded.npz")
        selected = arrays["present"]
        with uproot.open(run / "maps" / f"{mode}_expanded.triplets.root") as file:
            exported = file["TreeModuleTriplet"].arrays(library="np")
        np.testing.assert_array_equal(
            np.column_stack([exported[f"Module{i}"] for i in (1, 2, 3)]),
            modules[selected],
        )
        for j, name in enumerate(FEATURES):
            np.testing.assert_array_equal(
                exported[columns(name)[0]], arrays["low"][selected, j]
            )
            np.testing.assert_array_equal(
                exported[columns(name)[1]], arrays["high"][selected, j]
            )
        records[mode] = record
        print("Audited", mode, flush=True)
    (run / "pooling_audit.json").write_text(
        json.dumps(
            dict(
                sampled_groups_per_feature=40,
                features=FEATURES,
                regional=records,
                export_parity=True,
            ),
            indent=2,
        )
    )


def describe_pooling(run):
    config = json.loads((run / "maps.json").read_text())
    topology = np.load(run / "topology.npz")
    source = topology["source_index"]
    modules = topology["modules"][source]
    with uproot.open(
        Path(config["original"]) / "merged/through_1000.triplets.root"
    ) as file:
        raw = file["TreeModuleTriplet"].arrays(library="np")
    lookup = {
        tuple(row): i
        for i, row in enumerate(np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)]))
    }
    order = np.array([lookup[tuple(row)] for row in modules])
    raw = {k: v[order] for k, v in raw.items()}

    def moments(stats):
        mean = np.divide(
            stats[:, 3], stats[:, 0], out=np.zeros(len(stats)), where=stats[:, 0] > 0
        )
        second = np.divide(
            stats[:, 4], stats[:, 0], out=np.zeros(len(stats)), where=stats[:, 0] > 0
        )
        return mean, np.sqrt(np.maximum(0, second - mean * mean))

    baseline = np.load(run / "maps/baseline.npz")
    records = {}
    for mode in ("rotation", "reflection", "combined"):
        records[mode] = {}
        pooled = np.load(run / "statistics" / f"{mode}.npz")
        bounds = np.load(run / "maps" / f"{mode}.npz")
        for j, name in enumerate(FEATURES):
            original = statistics(raw, name)
            values = pooled[name][source]
            mean0, rms0 = moments(original)
            mean, rms = moments(values)
            mask = (original[:, 0] > 0) & (rms > 0)
            shift = np.abs(mean[mask] - mean0[mask]) / rms[mask]
            lo, hi = bounds["low"][source, j], bounds["high"][source, j]
            old_lo, old_hi = baseline["low"][source, j], baseline["high"][source, j]
            finite = (
                np.isfinite(lo)
                & np.isfinite(hi)
                & np.isfinite(old_lo)
                & np.isfinite(old_hi)
            )
            record = dict(
                mean_shift_in_pooled_rms_quantiles=np.quantile(
                    shift, [0, 0.5, 0.9, 0.95, 0.99, 1]
                ).tolist(),
                windows_expanded=int(
                    (
                        finite
                        & (lo <= old_lo)
                        & (hi >= old_hi)
                        & ((lo < old_lo) | (hi > old_hi))
                    ).sum()
                ),
                windows_narrowed=int(
                    (
                        finite
                        & (lo >= old_lo)
                        & (hi <= old_hi)
                        & ((lo > old_lo) | (hi < old_hi))
                    ).sum()
                ),
                windows_shifted=int(
                    (
                        finite
                        & (
                            ((lo > old_lo) & (hi > old_hi))
                            | ((lo < old_lo) & (hi < old_hi))
                        )
                    ).sum()
                ),
                zero_width_original=int((original[:, 2] == original[:, 1]).sum()),
            )
            large = mask & (original[:, 0] >= 100)
            if large.any():
                record["mean_shift_in_pooled_rms_n_ge_100"] = np.quantile(
                    np.abs(mean[large] - mean0[large]) / rms[large], [0.5, 0.9, 0.99]
                ).tolist()
            records[mode][name] = record
        print(mode, "described", flush=True)
    (run / "distribution_diagnostics.json").write_text(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    audit_classes(args.run)
    audit_statistics(args.run)
    describe_pooling(args.run)


if __name__ == "__main__":
    main()
