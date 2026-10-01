"""Refine widening caps, shape-cut RMS multipliers and original-support filtering."""
import argparse
import json
from pathlib import Path
import numpy as np
import uproot
from .symmetry_maps import FEATURES, statistics, write_maps
from .symmetry import rms_bounds
from .manifest import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    source = a.source.resolve()
    run = a.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "maps.json").read_text())
    original = Path(cfg["original"])
    topo = np.load(source / "topology.npz")
    idx = topo["source_index"]
    mods = topo["modules"][idx]
    order = np.lexsort(mods.T[::-1])
    mods = mods[order]
    idx = idx[order]
    rawpath = original / "merged/through_1000.triplets.root"
    with uproot.open(rawpath) as f:
        raw = f["TreeModuleTriplet"].arrays(library="np")
    rawmods = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    alignment = np.lexsort(rawmods.T[::-1])
    np.testing.assert_array_equal(rawmods[alignment], mods)
    stats = np.stack([statistics(raw, k)[alignment] for k in FEATURES], axis=1)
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
    saved = {}
    for name, mode in [
        ("u4", "baseline"),
        ("r4", "rotation"),
        ("f4", "reflection"),
        ("c4", "combined"),
    ]:
        with np.load(source / "maps" / f"{mode}.npz") as z:
            saved[name] = np.stack([z["low"][idx], z["high"][idx]], axis=-1)
    ns = {
        "u2": 2,
        "u25": 2.5,
        "u3": 3,
        "u35": 3.5,
        "u425": 4.25,
        "u45": 4.5,
        "u5": 5,
        "u6": 6,
        "u7": 7,
        "u8": 8,
        "u9": 9,
        "u10": 10,
        "u12": 12,
    }
    caps = {"cap05": 0.5, "cap1": 1.0, "cap15": 1.5, "cap2": 2.0, "cap4": 4.0}
    pooled_options = {
        f"{prefix}{tag}": (mode, n)
        for prefix, mode in [("r", "rotation"), ("f", "reflection"), ("c", "combined")]
        for tag, n in [("2", 2), ("25", 2.5), ("3", 3), ("35", 3.5)]
    }
    filtered = {
        "c4_n2": ("c4", 2),
        "c4_n5": ("c4", 5),
        "c4_n10": ("c4", 10),
        "cap1_n2": ("cap1", 2),
        "cap2_n2": ("cap2", 2),
    }
    names = [
        *saved,
        *ns,
        *pooled_options,
        "uminmax",
        *caps,
        "pmle",
        "unclip_exact",
        "lmpe_exact",
        *filtered,
    ]
    methods = {}

    def add(name, parts):
        choice = [-1] * 14
        for option, cols in parts:
            for j in cols:
                choice[j] = names.index(option)
        methods[name] = choice

    old = list(range(10))
    shape = [10, 12]
    gentle = [11, 13]
    for name in ("u4", "r4", "f4", "c4", "uminmax"):
        add(name, [(name, list(range(14)))])
    for bits in range(16):
        add(
            f"u4_newmask{bits}",
            [("u4", old), ("u4", [10 + j for j in range(4) if bits & (1 << j)])],
        )
    # Bracket 99% efficiency and resolve the lower-efficiency Pareto frontier.
    for option in (*ns, *pooled_options):
        add(option, [(option, list(range(14)))])
    for o in ("u3", "u35", "u4"):
        for n in ("u3", "u35", "u4", "u5", "u6", None):
            for g in ("u3", "u4", None):
                add(
                    f"lowgrid_{o}_d{n or 'off'}_g{g or 'off'}",
                    [(o, old)]
                    + ([(n, shape)] if n else [])
                    + ([(g, gentle)] if g else []),
                )
    for o in ("r3", "r35", "c3", "c35"):
        for n in ("u3", "u4", "u5", "u6"):
            add(f"lowpool_{o}_d{n}", [(o, old), (n, shape), ("u4", gentle)])
    for o in ("cap05", "cap1", "cap2"):
        for n in ("u3", "u35", "u4", "u5"):
            add(f"lowcap_{o}_d{n}", [(o, old), (n, shape), ("u4", gentle)])
    for n in ("u35", "u4", "u45", "u5", "u6"):
        add(f"gentle_reference_{n}", [("u4", old), (n, gentle)])
    # Refine the promising min/max-old plus loose shape-cut frontier.
    for o in ("u4", "u425", "u45", "u5", "uminmax"):
        for n in ("u8", "u9", "u10", "uminmax"):
            for g in ("u4", "u425", "u45", "u5", None):
                add(
                    f"grid_{o}_d{n}_g{g or 'off'}",
                    [(o, old), (n, shape)] + ([(g, gentle)] if g else []),
                )
    # Delta-phi is expensive to relax: retain its local bounds while loosening
    # other old cuts, then evaluate the complete edge union.
    for o in ("uminmax", "u5", "c4"):
        for n in ("u6", "u8", "u10", "uminmax"):
            for replacement in ("u4", "pmle"):
                add(
                    f"selective_{o}_d{n}_dphi{replacement}",
                    [(o, old), (n, shape), ("u4", gentle), (replacement, [1, 5])],
                )
    for option in ("unclip_exact", "lmpe_exact"):
        add(f"u4_swap_{option}_old", [("u4", list(range(14))), (option, old)])
    for j, feature in enumerate(FEATURES):
        add(
            f"u4_unclip_exact_{feature}",
            [("u4", list(range(14))), ("unclip_exact", [j])],
        )
    for cap in (*caps, "c4"):
        for n in ("u6", "u7", "u8", "u10", "u12", "uminmax"):
            for g in ("u4", "u5"):
                add(f"{cap}_shape{n}_gentle{g}", [(cap, old), (n, shape), (g, gentle)])
    for cap in ("cap1", "cap2", "c4"):
        for n in ("u6", "u8"):
            for replacement in ("u4", "pmle"):
                add(
                    f"{cap}_shape{n}_dphi{replacement}",
                    [(cap, old), (n, shape), ("u4", gentle), (replacement, [1, 5])],
                )
    for filtered_name in filtered:
        for n in ("u6", "u8"):
            add(
                f"{filtered_name}_shape{n}",
                [(filtered_name, old), (n, shape), ("u4", gentle)],
            )
    for cap in ("cap1", "cap2"):
        for n in ("u6", "u8"):
            for j in shape:
                add(f"{cap}_onlyshape{j}_{n}", [(cap, old), (n, [j]), ("u4", gentle)])
    out = np.lib.format.open_memmap(
        run / "bounds_sorted.npy",
        mode="w+",
        dtype=np.float64,
        shape=(len(names), len(mods), 14, 2),
    )
    low = np.full((len(mods), 14), np.inf)
    high = np.full_like(low, -np.inf)

    def derive(name):
        if name in saved:
            return saved[name].copy()
        if name in ns:
            b = saved["u4"].copy()
            for j in range(14):
                b[:, j] = np.column_stack(rms_bounds(stats[:, j], ns[name]))
            return b
        if name in pooled_options:
            mode, n = pooled_options[name]
            b = np.empty_like(saved["u4"])
            with np.load(source / "statistics" / f"{mode}.npz") as pooled:
                for j, feature in enumerate(FEATURES):
                    b[:, j] = np.column_stack(rms_bounds(pooled[feature][idx], n))
            return b
        if name == "uminmax":
            b = stats[:, :, 1:3].copy()
            b[stats[:, :, 0] <= 0] = [-np.inf, np.inf]
            return b
        if name in caps:
            return np.stack(
                [
                    np.maximum(
                        saved["c4"][:, :, 0], saved["u4"][:, :, 0] - caps[name] * rms
                    ),
                    np.minimum(
                        saved["c4"][:, :, 1], saved["u4"][:, :, 1] + caps[name] * rms
                    ),
                ],
                axis=-1,
            )
        if name == "pmle":
            b = np.stack(
                [
                    np.maximum(stats[:, :, 1], saved["c4"][:, :, 0]),
                    np.minimum(stats[:, :, 2], saved["c4"][:, :, 1]),
                ],
                axis=-1,
            )
            b[stats[:, :, 0] <= 0] = [-np.inf, np.inf]
            return b
        if name in ("unclip_exact", "lmpe_exact"):
            b = np.stack([mean - 4 * rms, mean + 4 * rms], axis=-1)
            if name == "lmpe_exact":
                with np.load(source / "statistics/combined.npz") as pooled:
                    for j, feature in enumerate(FEATURES):
                        s = pooled[feature][idx]
                        b[:, j, 0] = np.maximum(b[:, j, 0], s[:, 1])
                        b[:, j, 1] = np.minimum(b[:, j, 1], s[:, 2])
            # RMS arithmetic ordering differs between native old-cut ROOT
            # conversion and NumPy. Pure unclipping must never tighten a bound.
            b[:, :, 0] = np.minimum(b[:, :, 0], saved["u4"][:, :, 0])
            b[:, :, 1] = np.maximum(b[:, :, 1], saved["u4"][:, :, 1])
            b[stats[:, :, 0] <= 0] = [-np.inf, np.inf]
            return b
        base, minimum = filtered[name]
        b = derive(base)
        b[stats[:, 0, 0] < minimum, 0] = [np.inf, -np.inf]
        return b

    for i, name in enumerate(names):
        b = derive(name)
        out[i] = b
        used = [
            j for j in range(14) if any(choice[j] == i for choice in methods.values())
        ]
        low[:, used] = np.minimum(low[:, used], b[:, used, 0])
        high[:, used] = np.maximum(high[:, used], b[:, used, 1])
        print("Prepared", name, flush=True)
    out.flush()
    del out
    np.save(run / "modules.npy", mods)
    np.save(run / "original_counts.npy", stats[:, 0, 0])
    (run / "maps").mkdir(exist_ok=True)
    write_maps(run / "maps/candidate", mods, low, high, raw["MMG_min_version"][0])
    comparison = json.loads((original / "comparison.json").read_text())
    metadata = dict(
        source=str(source),
        original=str(original),
        option_names=names,
        methods=methods,
        ids=comparison["ids"][:100],
        graphs=comparison["graphs"],
        topology="original; explicit local-count filtered variants",
        raw_sha256=sha256(rawpath),
        bounds_sha256=sha256(run / "bounds_sorted.npy"),
        code_sha256=sha256(Path(__file__)),
        caps=caps,
        rms_multipliers=ns,
        pooled_multipliers=pooled_options,
        original_count_filters=filtered,
    )
    (run / "study.json").write_text(json.dumps(metadata, indent=2))
    print("Methods", len(methods), flush=True)


if __name__ == "__main__":
    main()
