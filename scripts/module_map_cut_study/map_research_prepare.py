"""Freeze a broad, interpretable module-map ablation and window-estimator sweep."""
import argparse
import json
from pathlib import Path
import numpy as np
import uproot
from .symmetry import rms_bounds
from .symmetry_maps import FEATURES, statistics, write_maps
from .manifest import sha256


def make_methods(names):
    methods = {}

    def add(name, groups):
        assignment = [-1] * 14
        for option, indices in groups:
            for j in indices:
                assignment[j] = names.index(option)
        methods[name] = assignment

    allcuts = list(range(14))
    old = list(range(10))
    shape = [10, 12]
    gentle = [11, 13]
    for option in names:
        add(option, [(option, allcuts)])
    for oldn in ("u4", "u5", "u6", "uminmax"):
        for dn in ("u4", "u5", "u6", "u8", "uminmax", "off"):
            for gn in ("u4", "u6", "off"):
                groups = [(oldn, old)]
                if dn != "off":
                    groups.append((dn, shape))
                if gn != "off":
                    groups.append((gn, gentle))
                add(f"grid_{oldn}_d{dn}_g{gn}", groups)
    for base in ("u4", "r4", "c4"):
        for bits in range(16):
            add(
                f"{base}_newmask{bits}",
                [(base, old), (base, [10 + j for j in range(4) if bits & (1 << j)])],
            )
    for pooled in (
        "r4",
        "f4",
        "c4",
        "local_moments_pooled_extrema",
        "pooled_moments_local_extrema",
        "u4_unclipped",
    ):
        for group, indices in [
            ("old", old),
            ("new", list(range(10, 14))),
            ("doublets", list(range(8))),
            ("consistency", [8, 9]),
        ]:
            add(f"u4_swap_{pooled}_{group}", [("u4", allcuts), (pooled, indices)])
    for j, feature in enumerate(FEATURES):
        add(f"u4_swap_c4_{feature}", [("u4", allcuts), ("c4", [j])])
        add(f"c4_restore_u4_{feature}", [("c4", allcuts), ("u4", [j])])
        add(f"u4_unclip_{feature}", [("u4", allcuts), ("u4_unclipped", [j])])
    # Global growth caps retain all pooled tightening while limiting outward motion.
    for option in ("c4_cap025", "c4_cap05", "c4_cap1"):
        add(f"{option}_gentle", [(option, old), ("u6", shape), ("u4", gentle)])
    return methods


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    run = args.run.resolve()
    source = args.source.resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "maps.json").read_text())
    original = Path(cfg["original"])
    topo = np.load(source / "topology.npz")
    idx = topo["source_index"]
    modules = topo["modules"][idx]
    rawpath = original / "merged/through_1000.triplets.root"
    with uproot.open(rawpath) as f:
        raw = f["TreeModuleTriplet"].arrays(library="np")
    rawmods = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    a, b = np.lexsort(rawmods.T[::-1]), np.lexsort(modules.T[::-1])
    np.testing.assert_array_equal(rawmods[a], modules[b])
    align = np.empty_like(a)
    align[b] = a
    stats = np.stack([statistics(raw, f)[align] for f in FEATURES], axis=1)
    bounds = {}
    for name, n in [("u5", 5), ("u6", 6), ("u8", 8)]:
        bounds[name] = np.stack(
            [np.column_stack(rms_bounds(stats[:, j], n)) for j in range(14)], axis=1
        )
    bounds["uminmax"] = stats[:, :, 1:3].copy()
    bounds["uminmax"][stats[:, :, 0] <= 0] = [-np.inf, np.inf]
    for name, mode in [
        ("u4", "baseline"),
        ("r4", "rotation"),
        ("f4", "reflection"),
        ("c4", "combined"),
    ]:
        with np.load(source / "maps" / f"{mode}.npz") as f:
            bounds[name] = np.stack([f["low"][idx], f["high"][idx]], axis=-1)
    mean = np.divide(
        stats[:, :, 3],
        stats[:, :, 0],
        out=np.zeros(stats.shape[:2]),
        where=stats[:, :, 0] > 0,
    )
    rms = np.sqrt(
        np.maximum(
            0,
            np.divide(
                stats[:, :, 4],
                stats[:, :, 0],
                out=np.zeros_like(mean),
                where=stats[:, :, 0] > 0,
            )
            - mean**2,
        )
    )
    local = np.stack([mean - 4 * rms, mean + 4 * rms], axis=-1)
    local[stats[:, :, 0] <= 0] = [-np.inf, np.inf]
    bounds["u4_unclipped"] = local
    with np.load(source / "statistics/combined.npz") as f:
        pooled = np.stack([f[k][idx] for k in FEATURES], axis=1)
    bounds["local_moments_pooled_extrema"] = np.stack(
        [
            np.maximum(pooled[:, :, 1], local[:, :, 0]),
            np.minimum(pooled[:, :, 2], local[:, :, 1]),
        ],
        axis=-1,
    )
    bounds["local_moments_pooled_extrema"][stats[:, :, 0] <= 0] = [-np.inf, np.inf]
    bounds["pooled_moments_local_extrema"] = np.stack(
        [
            np.maximum(stats[:, :, 1], bounds["c4"][:, :, 0]),
            np.minimum(stats[:, :, 2], bounds["c4"][:, :, 1]),
        ],
        axis=-1,
    )
    bounds["pooled_moments_local_extrema"][stats[:, :, 0] <= 0] = [-np.inf, np.inf]
    for name, c in [("c4_cap025", 0.25), ("c4_cap05", 0.5), ("c4_cap1", 1.0)]:
        bounds[name] = np.stack(
            [
                np.maximum(bounds["c4"][:, :, 0], bounds["u4"][:, :, 0] - c * rms),
                np.minimum(bounds["c4"][:, :, 1], bounds["u4"][:, :, 1] + c * rms),
            ],
            axis=-1,
        )
    names = list(bounds)
    methods = make_methods(names)
    # Only original topology. GPU candidate cuts are the first ten variables.
    low = np.minimum.reduce([v[:, :, 0] for v in bounds.values()])
    high = np.maximum.reduce([v[:, :, 1] for v in bounds.values()])
    (run / "maps").mkdir(exist_ok=True)
    write_maps(run / "maps/candidate", modules, low, high, raw["MMG_min_version"][0])
    np.savez_compressed(
        run / "bounds.npz",
        modules=modules,
        names=np.array(names),
        bounds=np.stack(list(bounds.values())),
    )
    compare = json.loads((original / "comparison.json").read_text())
    info = dict(
        source=str(source),
        original=str(original),
        option_names=names,
        methods=methods,
        ids=compare["ids"][:100],
        graphs=compare["graphs"],
        topology="original only",
        raw_sha256=sha256(rawpath),
        source_manifest_sha256=sha256(source / "maps.json"),
        bounds_sha256=sha256(run / "bounds.npz"),
    )
    (run / "study.json").write_text(json.dumps(info, indent=2))
    print(
        "Prepared",
        len(names),
        "bound estimators and",
        len(methods),
        "methods",
        flush=True,
    )


if __name__ == "__main__":
    main()
