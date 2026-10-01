"""Compare saved inference bounds on fixed original module-triplet connections."""

import argparse
import json
from pathlib import Path

import numpy as np
import uproot

from .manifest import sha256
from .symmetry import rms_bounds
from .symmetry_bound_activity import bound_activity
from .symmetry_maps import FEATURES, statistics

MODES = ("rotation", "reflection", "combined")
CATEGORIES = (
    "minmax_to_minmax",
    "minmax_to_rms",
    "rms_to_minmax",
    "rms_to_rms",
    "tie_involved",
)
QUANTILES = [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]


def compare_endpoints(old, new, original, pooled, n):
    """Outward displacement; exact equality and roundoff equality stay distinct."""
    old_state, old_rms = bound_activity(original, n)
    new_state, _ = bound_activity(pooled, n)
    valid = np.isfinite(old) & np.isfinite(new) & (old_state >= 0) & (new_state >= 0)
    with np.errstate(invalid="ignore"):
        delta = (new - old) * np.array([-1, 1])
    scale = np.maximum.reduce(
        (np.abs(old), np.abs(new), np.broadcast_to(n * old_rms[:, None], old.shape))
    )
    tolerance = 32 * np.finfo(float).eps * scale
    unchanged = valid & (np.abs(delta) <= tolerance)
    category = np.where(
        (old_state == 2) | (new_state == 2), 4, 2 * old_state + new_state
    )
    return dict(
        delta=delta,
        valid=valid,
        unchanged=unchanged,
        exact=valid & (old == new),
        category=category,
        old_state=old_state,
        new_state=new_state,
        rms=old_rms,
    )


def histogram_record(
    delta,
    category,
    weight,
    selected,
    valid,
    unchanged,
    exact,
    rms,
    old_state,
    new_state,
    edges,
    normalized,
):
    """All exclusions and tails accounted for against the fixed selected weight."""

    def measure(mask):
        return float(weight[mask & selected].sum())

    eligible = valid & ((rms > 0) if normalized else True)
    changed = eligible & ~unchanged & selected
    value = delta.copy()
    if normalized:
        value = np.divide(value, rms, out=np.zeros_like(value), where=rms > 0)
    hist = np.array(
        [
            np.histogram(
                value[changed & (category == k)],
                bins=edges,
                weights=weight[changed & (category == k)],
            )[0]
            for k in range(5)
        ]
    )
    total = measure(np.ones(len(delta), dtype=bool))
    below = measure(changed & (value < edges[0]))
    above = measure(changed & (value > edges[-1]))
    invalid = measure(~valid)
    zero_rms = measure(valid & (rms <= 0)) if normalized else 0.0
    stable = measure(eligible & unchanged)
    np.testing.assert_allclose(
        hist.sum() + below + above + invalid + zero_rms + stable, total, rtol=1e-12
    )
    transition = [
        [measure(valid & (old_state == a) & (new_state == b)) for b in range(3)]
        for a in range(3)
    ]
    quantile_mask = selected & eligible & (weight > 0)
    if quantile_mask.any():
        order = np.argsort(value[quantile_mask])
        x, w = value[quantile_mask][order], weight[quantile_mask][order]
        cumulative = np.cumsum(w)
        q = x[
            np.minimum(
                np.searchsorted(cumulative, np.array(QUANTILES) * cumulative[-1]),
                len(x) - 1,
            )
        ].tolist()
    else:
        q = None
    movement = {}
    for key, mask in (
        ("widened", eligible & ~unchanged & (delta > 0)),
        ("tightened", eligible & ~unchanged & (delta < 0)),
        ("unchanged", eligible & unchanged),
    ):
        mask = mask & selected
        movement[key] = np.bincount(
            category[mask], weights=weight[mask], minlength=5
        ).tolist()
    return dict(
        total=total,
        invalid=invalid,
        zero_rms=zero_rms,
        unchanged=stable,
        exact_unchanged=measure(eligible & exact),
        widened=measure(eligible & ~unchanged & (delta > 0)),
        tightened=measure(eligible & ~unchanged & (delta < 0)),
        below=below,
        above=above,
        hist=hist.tolist(),
        transitions=transition,
        quantiles=q,
        category_movement=movement,
    )


def run(args):
    config = json.loads((args.run / "maps.json").read_text())
    topology = np.load(args.run / "topology.npz")
    source = topology["source_index"]
    modules = topology["modules"][source]
    raw_path = Path(config["original"]) / "merged/through_1000.triplets.root"
    with uproot.open(raw_path) as file:
        raw = file["TreeModuleTriplet"].arrays(library="np")
    raw_modules = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    order, expected = np.lexsort(raw_modules.T[::-1]), np.lexsort(modules.T[::-1])
    np.testing.assert_array_equal(raw_modules[order], modules[expected])
    aligned = np.empty_like(order)
    aligned[expected] = order
    runs = {3: args.rms3_run, 4: args.run}
    bounds, provenance = {}, {}
    for n, folder in runs.items():
        np.testing.assert_array_equal(
            np.load(folder / "topology.npz")["modules"], topology["modules"]
        )
        bounds[n] = {}
        for mode in ("baseline", *MODES):
            path = folder / "maps" / f"{mode}.npz"
            with np.load(path) as data:
                assert data["present"][source].all()
                bounds[n][mode] = (
                    np.column_stack((data["low"][source], data["high"][source]))
                    .reshape(len(source), 2, len(FEATURES))
                    .transpose(0, 2, 1)
                )
            provenance[str(path)] = sha256(path)
    saved = {mode: np.load(args.run / "statistics" / f"{mode}.npz") for mode in MODES}
    for mode in MODES:
        provenance[str(args.run / "statistics" / f"{mode}.npz")] = sha256(
            args.run / "statistics" / f"{mode}.npz"
        )
    provenance[str(raw_path)] = sha256(raw_path)
    result = dict(
        rows=len(source),
        categories=CATEGORIES,
        quantile_probabilities=QUANTILES,
        transition_order=["minmax", "rms", "tie"],
        results={},
    )
    for j, feature in enumerate(FEATURES):
        original = statistics(raw, feature)[aligned]
        weight = original[:, 0]
        feature_result = {}
        for n in (3, 4):
            original_bounds = bounds[n]["baseline"][:, j]
            comparisons = {}
            for mode in MODES:
                pooled = saved[mode][feature][source]
                current_bounds = bounds[n][mode][:, j]
                for stats, actual in (
                    (original, original_bounds),
                    (pooled, current_bounds),
                ):
                    derived = np.column_stack(rms_bounds(stats, n))
                    np.testing.assert_allclose(actual, derived, rtol=1e-11, atol=1e-12)
                comparisons[mode] = compare_endpoints(
                    original_bounds, current_bounds, original, pooled, n
                )
            ranges, thresholds = {}, {}
            for norm in (False, True):
                values = []
                for data in comparisons.values():
                    mask = data["valid"] & ~data["unchanged"]
                    if norm:
                        mask &= data["rms"][:, None] > 0
                    delta = data["delta"]
                    if norm:
                        delta = np.divide(
                            delta,
                            data["rms"][:, None],
                            out=np.zeros_like(delta),
                            where=data["rms"][:, None] > 0,
                        )
                    values.append(np.abs(delta[mask]))
                values = np.concatenate(values)
                limit = float(np.quantile(values, 0.995)) if len(values) else 1.0
                if limit <= 0:
                    limit = 1.0
                scale = "normalized" if norm else "physical"
                threshold = (
                    min(0.1, limit / 5)
                    if norm
                    else (float(np.median(values)) / 5 if len(values) else 0.1)
                )
                positive = np.r_[
                    np.linspace(0, threshold, 6), np.geomspace(threshold, limit, 36)[1:]
                ]
                ranges[scale] = np.r_[-positive[:0:-1], positive]
                thresholds[scale] = threshold
            modes = {}
            for mode, data in comparisons.items():
                views = {}
                for population in ("all", "count_ge_100"):
                    selected = (
                        np.ones(len(source), dtype=bool)
                        if population == "all"
                        else weight >= 100
                    )
                    for weighting in ("rows", "occurrences"):
                        w = np.ones(len(source)) if weighting == "rows" else weight
                        views[f"{population}_{weighting}"] = {
                            scale: [
                                histogram_record(
                                    data["delta"][:, side],
                                    data["category"][:, side],
                                    w,
                                    selected,
                                    data["valid"][:, side],
                                    data["unchanged"][:, side],
                                    data["exact"][:, side],
                                    data["rms"],
                                    data["old_state"][:, side],
                                    data["new_state"][:, side],
                                    edges,
                                    scale == "normalized",
                                )
                                for side in (0, 1)
                            ]
                            for scale, edges in ranges.items()
                        }
                modes[mode] = views
            feature_result[str(n)] = dict(
                edges={k: v.tolist() for k, v in ranges.items()},
                linthresh=thresholds,
                modes=modes,
            )
        result["results"][feature] = feature_result
        print("Compared", feature, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "changes.json").write_text(json.dumps(result, allow_nan=False))
    provenance["code_sha256"] = sha256(Path(__file__))
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--rms3-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
