"""Build auditable 4RMS symmetry variants from the original 80k raw statistics."""

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
import uproot

from .geometry import EXISTING_NAMES
from .manifest import sha256
from .native_scalar import ROOT_NAMES
from .symmetry import pool_statistics, rms_bounds

FEATURES = [*EXISTING_NAMES, *ROOT_NAMES]
ODD = {"z0_12", "z0_23", "deta_12", "deta_23", "diff_dzdr", "z_residual"}


def encode(modules, base):
    return (modules[:, 0].astype(np.int64) * base + modules[:, 1]) * base + modules[
        :, 2
    ]


def decode(keys, base):
    return np.column_stack((keys // base**2, keys // base % base, keys % base))


def locate(keys, query):
    indices = np.searchsorted(keys, query)
    present = indices < len(keys)
    present &= keys[np.minimum(indices, len(keys) - 1)] == query
    return indices, present


def canonical_sign(z):
    z = np.asarray(z)
    nonzero = np.abs(z) > 0.001
    first = np.argmax(nonzero, axis=1)
    return np.where(nonzero.any(axis=1), np.sign(z[np.arange(len(z)), first]), 0)


@njit
def root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit
def merge_links(parent, left, right):
    for a, b in zip(left, right):
        ra, rb = root(parent, a), root(parent, b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)


@njit
def roots(parent):
    return np.array([root(parent, i) for i in range(len(parent))])


def labels(parent):
    return np.unique(roots(parent), return_inverse=True)[1]


def columns(name):
    if name in ROOT_NAMES or name.startswith("diff_"):
        return [name + "_" + s for s in ("min", "max", "sum", "sumSq")]
    variable, leg = name.rsplit("_", 1)
    return [variable + s + "_" + leg for s in ("min", "max", "sum", "sumSq")]


def statistics(data, name):
    count = data[name + "_count"] if name in ROOT_NAMES else data["Occurence"]
    return np.column_stack([count, *[data[c] for c in columns(name)]])


def write_maps(prefix, modules, low, high, version):
    data = {f"Module{i+1}": modules[:, i].astype(np.uint64) for i in range(3)}
    data["MMG_min_version"] = np.full(len(modules), version, dtype=np.float32)
    for j, name in enumerate(FEATURES):
        a, b, *_ = columns(name)
        data[a], data[b] = low[:, j], high[:, j]
    with uproot.recreate(str(prefix) + ".triplets.root") as file:
        file.mktree("TreeModuleTriplet", {k: v.dtype for k, v in data.items()})
        file["TreeModuleTriplet"].extend(data)
    pairs, inverse = np.unique(
        np.concatenate((modules[:, :2], modules[:, 1:])), axis=0, return_inverse=True
    )
    doublets = {
        "Module1": pairs[:, 0].astype(np.uint64),
        "Module2": pairs[:, 1].astype(np.uint64),
        "MMG_min_version": np.full(len(pairs), version, dtype=np.float32),
    }
    for j, variable in enumerate(("z0", "dphi", "phiSlope", "deta")):
        lower, upper = np.full(len(pairs), np.inf), np.full(len(pairs), -np.inf)
        np.minimum.at(lower, inverse, np.r_[low[:, j], low[:, j + 4]])
        np.maximum.at(upper, inverse, np.r_[high[:, j], high[:, j + 4]])
        doublets[variable + "min_12"], doublets[variable + "max_12"] = lower, upper
    with uproot.recreate(str(prefix) + ".doublets.root") as file:
        file.mktree("TreeModuleDoublet", {k: v.dtype for k, v in doublets.items()})
        file["TreeModuleDoublet"].extend(doublets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--original",
        type=Path,
        default=Path(
            "agent_doc/module_map_extra_cuts/study_20260928/native_80k_20260929"
        ),
    )
    args = parser.parse_args()
    run, original = args.run.resolve(), args.original.resolve()
    (run / "maps").mkdir(exist_ok=True)
    (run / "statistics").mkdir(exist_ok=True)
    geometry = np.load(run / "geometry.npz")
    info = json.loads((run / "geometry.json").read_text())
    raw_path = original / "merged/through_1000.triplets.root"
    with uproot.open(raw_path) as file:
        data = file["TreeModuleTriplet"].arrays(library="np")
    ids = geometry["ids"]
    lookup = {int(k): i for i, k in enumerate(ids)}
    modules = np.column_stack([data[f"Module{i}"] for i in (1, 2, 3)])
    compact = np.array(
        [[lookup[int(x)] for x in row] for row in modules], dtype=np.int32
    )
    base = len(ids)
    original_keys = encode(compact, base)
    order = np.argsort(original_keys)
    keys = original_keys[order]
    compact = compact[order]
    source_sign = canonical_sign(geometry["centres"][compact, 2])
    data = {k: v[order] for k, v in data.items()}
    assert len(np.unique(keys)) == len(keys)
    missing = {"rotation": [], "reflection": []}
    eligible = {"rotation": [], "reflection": []}
    records = []
    for mapping, transform in zip(geometry["mappings"], info["transforms"]):
        transformed = mapping[compact]
        good = (transformed >= 0).all(axis=1)
        if transform["reflection"] == -1:
            good &= source_sign != 0
        target_keys = encode(transformed[good], base)
        _, present = locate(keys, target_keys)
        absent = np.unique(target_keys[~present])
        mode = "rotation" if transform["reflection"] == 1 else "reflection"
        missing[mode].append(absent)
        if transform["slope_exact"]:
            eligible[mode].append(absent)
        records.append(
            dict(
                **transform,
                mapped_triplets=int(good.sum()),
                present=int(present.sum()),
                missing=len(absent),
            )
        )
    missing = {k: np.unique(np.concatenate(v)) for k, v in missing.items()}
    eligible = {k: np.unique(np.concatenate(v)) for k, v in eligible.items()}
    universe = np.unique(np.concatenate([keys, *eligible.values()]))
    compact = decode(universe, base)
    sign = canonical_sign(geometry["centres"][compact, 2])
    source_index = np.searchsorted(universe, keys)
    count = len(universe)
    parents = {
        k: np.arange(count)
        for k in (
            "rotation",
            "reflection",
            "combined",
            "rotation_xy",
            "reflection_xy",
            "combined_xy",
        )
    }
    for step, (mapping, transform) in enumerate(
        zip(geometry["mappings"], info["transforms"])
    ):
        mapped = mapping[compact]
        valid = (mapped >= 0).all(axis=1)
        if transform["reflection"] == -1:
            valid &= sign != 0
        good = np.flatnonzero(valid)
        target, present = locate(universe, encode(mapped[good], base))
        left, right = good[present], target[present]
        np.testing.assert_array_equal(sign[right], sign[left] * transform["reflection"])
        mode = "rotation" if transform["reflection"] == 1 else "reflection"
        for key in (mode, "combined"):
            merge_links(parents[key], left, right)
            if transform["slope_exact"]:
                merge_links(parents[key + "_xy"], left, right)
        if step % 50 == 0:
            print("connections", step, len(left), flush=True)
    groups = {k: labels(v) for k, v in parents.items()}
    del parents
    sign = np.where(sign == 0, 1, sign)
    with uproot.open(original / "variants/rms4.triplets.root") as file:
        reference = file["TreeModuleTriplet"].arrays(library="np")
    reference_keys = encode(
        np.array(
            [
                [lookup[int(x)] for x in row]
                for row in np.column_stack([reference[f"Module{i}"] for i in (1, 2, 3)])
            ]
        ),
        base,
    )
    reference_order = np.argsort(reference_keys)
    np.testing.assert_array_equal(reference_keys[reference_order], keys)
    reference_low = np.column_stack(
        [reference[columns(n)[0]][reference_order] for n in FEATURES]
    )
    reference_high = np.column_stack(
        [reference[columns(n)[1]][reference_order] for n in FEATURES]
    )
    baseline_low, baseline_high = np.full((count, 14), np.inf), np.full(
        (count, 14), -np.inf
    )
    baseline_low[source_index], baseline_high[source_index] = (
        reference_low,
        reference_high,
    )
    np.savez(
        run / "maps/baseline.npz",
        low=baseline_low,
        high=baseline_high,
        present=np.isin(universe, keys),
    )
    variants, diagnostics = ["baseline"], {}
    for mode in ("rotation", "reflection", "combined"):
        low, high = np.empty((count, 14)), np.empty((count, 14))
        stats_out = {}
        diag = {}
        for j, name in enumerate(FEATURES):
            group = groups[mode + "_xy"] if name == "diff_dydx" else groups[mode]
            raw = np.zeros((count, 5))
            raw[:, 1], raw[:, 2] = np.inf, -np.inf
            raw[source_index] = statistics(data, name)
            signs = sign if name in ODD else np.ones(count)
            pooled = pool_statistics(raw, group, signs)
            low[:, j], high[:, j] = rms_bounds(pooled)
            # Preserve bit-exact original conversion for unchanged statistics.
            unchanged = (pooled[source_index] == raw[source_index]).all(axis=1)
            low[source_index[unchanged], j] = reference_low[unchanged, j]
            high[source_index[unchanged], j] = reference_high[unchanged, j]
            stats_out[name] = pooled
            gains = pooled[source_index, 0] / np.maximum(raw[source_index, 0], 1)
            widths = high[source_index, j] - low[source_index, j]
            original_width = reference_high[:, j] - reference_low[:, j]
            finite = (
                np.isfinite(widths) & (original_width > 0) & np.isfinite(original_width)
            )
            diag[name] = dict(
                pooled_rows=int((gains > 1).sum()),
                count_gain_quantiles=np.quantile(
                    gains, [0, 0.25, 0.5, 0.75, 0.95, 1]
                ).tolist(),
                width_ratio_quantiles=np.quantile(
                    widths[finite] / original_width[finite],
                    [0, 0.25, 0.5, 0.75, 0.95, 1],
                ).tolist(),
            )
        np.savez_compressed(run / "statistics" / f"{mode}.npz", **stats_out)
        eligible_keys = (
            np.unique(np.concatenate(list(eligible.values())))
            if mode == "combined"
            else eligible[mode]
        )
        for expanded in (False, True):
            variant = mode + ("_expanded" if expanded else "")
            present = np.isin(
                universe, np.r_[keys, eligible_keys] if expanded else keys
            )
            # Every feature on an added row must have real source observations.
            for name in FEATURES:
                if np.any(stats_out[name][present, 0] == 0):
                    if name == "diff_dydx":
                        raise ValueError(
                            "Added connection has no exact slope statistics"
                        )
            np.savez(
                run / "maps" / f"{variant}.npz", low=low, high=high, present=present
            )
            write_maps(
                run / "maps" / variant,
                ids[compact[present]],
                low[present],
                high[present],
                data["MMG_min_version"][0],
            )
            variants.append(variant)
        diagnostics[mode] = diag
        print("pooled", mode, flush=True)
    np.savez_compressed(
        run / "topology.npz",
        modules=ids[compact],
        source_index=source_index,
        **groups,
        **{f"missing_{k}": v for k, v in missing.items()},
        **{f"eligible_{k}": v for k, v in eligible.items()},
    )
    union_low, union_high = baseline_low.copy(), baseline_high.copy()
    for variant in variants[1:]:
        arrays = np.load(run / "maps" / f"{variant}.npz")
        active = arrays["present"]
        union_low[active] = np.minimum(union_low[active], arrays["low"][active])
        union_high[active] = np.maximum(union_high[active], arrays["high"][active])
    write_maps(
        run / "maps/candidate",
        ids[compact],
        union_low,
        union_high,
        data["MMG_min_version"][0],
    )
    np.savez(run / "maps/candidate.npz", low=union_low, high=union_high)
    result = dict(
        original=str(original),
        raw_sha256=sha256(raw_path),
        geometry_sha256=sha256(run / "geometry.npz"),
        variants=variants,
        original_triplets=len(keys),
        reflection_plane_excluded=int((source_sign == 0).sum()),
        candidate_triplets=count,
        missing={k: len(v) for k, v in missing.items()},
        eligible={k: len(v) for k, v in eligible.items()},
        diagnostics=diagnostics,
        transforms=records,
    )
    (run / "maps.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("diagnostics", "transforms")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
