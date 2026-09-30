"""Identify RMS versus training-extrema bounds using saved symmetry statistics."""

import argparse
import json
from pathlib import Path

import numpy as np
import uproot

from .symmetry_maps import FEATURES, statistics


def bound_activity(stats, n):
    count, minimum, maximum, total, squares = np.asarray(stats, dtype=float).T
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = (
        np.divide(squares, count, out=np.zeros_like(total), where=count > 0) - mean**2
    )
    rms = np.sqrt(np.maximum(0, variance))
    rms_low, rms_high = mean - n * rms, mean + n * rms
    difference = np.column_stack((rms_low - minimum, maximum - rms_high))
    scale = np.maximum.reduce((np.abs(mean), np.abs(minimum), np.abs(maximum), n * rms))
    tolerance = 32 * np.finfo(float).eps * scale[:, None]
    state = np.where(difference > tolerance, 1, 0)
    state[np.abs(difference) <= tolerance] = 2
    state[count <= 0] = -1
    return state, rms


def counts(state, weight):
    return {
        label: [float(np.sum((state[:, side] == code) * weight)) for side in (0, 1)]
        for label, code in (("minmax", 0), ("rms", 1), ("tie", 2))
    }


def fraction(record, kind, field):
    totals = record[kind]
    denominator = sum(sum(x) for x in totals.values())
    return 100 * sum(totals[field]) / denominator if denominator else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / "maps.json").read_text())
    topology = np.load(args.run / "topology.npz")
    source = topology["source_index"]
    modules = topology["modules"][source]
    with uproot.open(
        Path(config["original"]) / "merged/through_1000.triplets.root"
    ) as file:
        raw = file["TreeModuleTriplet"].arrays(library="np")
    raw_modules = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    order = np.lexsort(raw_modules.T[::-1])
    expected_order = np.lexsort(modules.T[::-1])
    np.testing.assert_array_equal(raw_modules[order], modules[expected_order])
    aligned = np.empty_like(order)
    aligned[expected_order] = order
    saved = {
        mode: np.load(args.run / "statistics" / f"{mode}.npz")
        for mode in ("rotation", "reflection", "combined")
    }
    result = {}
    for feature in FEATURES:
        original = statistics(raw, feature)[aligned]
        weight = original[:, 0]
        feature_result = {}
        for mode in ("unpooled", *saved):
            current = original if mode == "unpooled" else saved[mode][feature][source]
            entries = {}
            for n in (3, 4):
                state, rms = bound_activity(current, n)
                old_state, old_rms = bound_activity(original, n)
                valid = weight > 0
                populated = valid & (weight >= 100)
                ratio_valid = populated & (old_rms > 0)
                entries[str(n)] = dict(
                    endpoints=counts(state[valid], np.ones(valid.sum())),
                    occurrence_weighted=counts(state[valid], weight[valid]),
                    original_count_ge_100=counts(
                        state[populated], np.ones(populated.sum())
                    ),
                    rms_ratio_quantiles_n_ge_100=np.quantile(
                        rms[ratio_valid] / old_rms[ratio_valid], [0.1, 0.5, 0.9]
                    ).tolist(),
                    transitions=[
                        [
                            int(
                                np.sum((old_state == a) & (state == b) & valid[:, None])
                            )
                            for b in range(3)
                        ]
                        for a in range(3)
                    ],
                    rows=int(valid.sum()),
                )
            feature_result[mode] = entries
        result[feature] = feature_result
        print("Audited", feature, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "activity.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# Active module-map bounds",
        "",
        f"All {len(source):,} original module-triplet connections, before/after symmetry pooling; no topology additions or event evaluation. Each lower and upper bound is counted separately.",
        "",
        "RMS sets a lower bound when mean - N*RMS > min and an upper bound when mean + N*RMS < max. Otherwise the corresponding training extremum sets it. Equality within 32 floating-point epsilons of the coordinate scale is reported separately as a tie, including constant distributions.",
        "",
        "Occurrence weights are the original, unpooled per-feature training counts for every comparison. They are not candidate-edge weights or independent-event counts. A bound being active does not measure its rejection power, establish Gaussianity, or attribute the graph-size change.",
        "",
        "| Pooling | N | RMS endpoints [%] | Min/max endpoints [%] | Ties [%] | RMS endpoints, occurrence weighted [%] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("unpooled", *saved):
        for n in (3, 4):
            combined = {
                kind: {
                    label: np.sum(
                        [result[f][mode][str(n)][kind][label] for f in FEATURES], axis=0
                    ).tolist()
                    for label in ("minmax", "rms", "tie")
                }
                for kind in ("endpoints", "occurrence_weighted")
            }
            lines.append(
                f"| {mode} | {n} | {fraction(combined, 'endpoints', 'rms'):.2f} | {fraction(combined, 'endpoints', 'minmax'):.2f} | {fraction(combined, 'endpoints', 'tie'):.2f} | {fraction(combined, 'occurrence_weighted', 'rms'):.2f} |"
            )
    for n in (3, 4):
        lines += [
            "",
            f"## Per-cut comparison, {n}RMS",
            "",
            "RMS-active endpoint percentages; remaining endpoints are min/max or ties. Original-count weighting keeps the comparison population fixed.",
            "",
            "| Cut | Unpooled [%] | Combined [%] | Unpooled, weighted [%] | Combined, weighted [%] | Unpooled, count >=100 [%] | Combined, count >=100 [%] | Median RMS ratio, count >=100 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for feature in FEATURES:
            a, b = [result[feature][mode][str(n)] for mode in ("unpooled", "combined")]
            numbers = [
                fraction(row, kind, "rms")
                for kind in (
                    "endpoints",
                    "occurrence_weighted",
                    "original_count_ge_100",
                )
                for row in (a, b)
            ]
            lines.append(
                "| "
                + feature
                + " | "
                + " | ".join(f"{x:.2f}" for x in numbers)
                + f" | {b['rms_ratio_quantiles_n_ge_100'][1]:.4f} |"
            )
    lines += [
        "",
        "activity.json includes separate lower/upper counts, all pooling families, and endpoint transitions. Transition rows/columns are ordered min/max, RMS, tie.",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
