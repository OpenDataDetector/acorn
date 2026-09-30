"""Derive narrower symmetry windows from saved pooled sufficient statistics."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import uproot

from .manifest import sha256
from .symmetry import rms_bounds
from .symmetry_maps import FEATURES, columns, encode, write_maps


def narrower_bounds(stats, n, source_low, source_high):
    low, high = rms_bounds(stats, n)
    tolerance = 1e-12 * np.maximum(1, np.maximum(np.abs(low), np.abs(high)))
    if np.any(low < source_low - tolerance) or np.any(high > source_high + tolerance):
        raise ValueError("New bounds are not contained in source windows")
    return np.clip(low, source_low, source_high), np.clip(high, source_low, source_high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--rms", type=int, default=3)
    args = parser.parse_args()
    source, run = args.source.resolve(), args.run.resolve()
    specification = json.loads((source / "maps.json").read_text())
    if not 0 < args.rms < specification.get("rms_n", 4):
        raise ValueError("Require a positive RMS multiplier smaller than the source")
    (run / "maps").mkdir(parents=True, exist_ok=False)
    original = Path(specification["original"])
    modules = np.load(source / "topology.npz")["modules"]
    ids = np.unique(modules)
    keys = encode(np.searchsorted(ids, modules), len(ids))
    reference_path = original / f"variants/rms{args.rms}.triplets.root"
    with uproot.open(reference_path) as file:
        reference = file["TreeModuleTriplet"].arrays(library="np")
    reference_modules = np.column_stack([reference[f"Module{i}"] for i in (1, 2, 3)])
    reference_keys = encode(np.searchsorted(ids, reference_modules), len(ids))
    source_index = np.searchsorted(keys, reference_keys)
    np.testing.assert_array_equal(keys[source_index], reference_keys)
    baseline = np.load(source / "maps/baseline.npz")
    low, high = np.full_like(baseline["low"], np.inf), np.full_like(
        baseline["high"], -np.inf
    )
    low[source_index] = np.column_stack([reference[columns(n)[0]] for n in FEATURES])
    high[source_index] = np.column_stack([reference[columns(n)[1]] for n in FEATURES])
    np.testing.assert_array_equal(
        np.flatnonzero(baseline["present"]), np.sort(source_index)
    )
    np.savez_compressed(
        run / "maps/baseline.npz", low=low, high=high, present=baseline["present"]
    )
    version = reference["MMG_min_version"][0]
    provenance = {"baseline": sha256(reference_path)}
    for mode in ("rotation", "reflection", "combined"):
        saved_path = source / "statistics" / f"{mode}.npz"
        provenance[mode] = sha256(saved_path)
        bounds = np.load(source / "maps" / f"{mode}_expanded.npz")
        with np.load(saved_path) as saved:
            low, high = np.empty_like(bounds["low"]), np.empty_like(bounds["high"])
            for j, name in enumerate(FEATURES):
                low[:, j], high[:, j] = narrower_bounds(
                    saved[name], args.rms, bounds["low"][:, j], bounds["high"][:, j]
                )
        for suffix in ("", "_expanded"):
            variant = mode + suffix
            present = np.load(source / "maps" / f"{variant}.npz")["present"]
            np.savez_compressed(
                run / "maps" / f"{variant}.npz", low=low, high=high, present=present
            )
            write_maps(
                run / "maps" / variant,
                modules[present],
                low[present],
                high[present],
                version,
            )
        print("Rewindowed", mode, flush=True)
    # The validated 4RMS union encloses every narrower variant.
    for kind in ("doublets", "triplets"):
        shutil.copy2(
            source / f"maps/candidate.{kind}.root", run / f"maps/candidate.{kind}.root"
        )
    shutil.copy2(source / "topology.npz", run / "topology.npz")
    specification.update(
        rms_n=args.rms,
        baseline_variant=f"rms{args.rms}",
        wider_run=str(source),
        statistics_sha256=provenance,
        source_manifest_sha256=sha256(source / "maps.json"),
    )
    # Window diagnostics in the source describe 4RMS, not these new bounds.
    specification.pop("diagnostics", None)
    (run / "maps.json").write_text(json.dumps(specification, indent=2))


if __name__ == "__main__":
    main()
