"""Evaluate fixed native scalar bounds on the frozen baseline triplet union."""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .extract import MapIndex, load_event, reconstruct, classify_triplets
from .features import EventFeatures
from .geometry import PHYSICS_NAMES
from .graph_evaluation import metrics
from .manifest import sha256
from .native_physics import NativePhysics

VARIANTS = ("minmax", "rms2", "rms3", "rms4")
METHODS = (*PHYSICS_NAMES, "joint")
ROOT_NAMES = ("circle_d0", "curvature", "delta_curvature", "z_residual")


def fixed_bounds(count, low, high, total, squares):
    valid = count > 0
    mean = np.divide(total, count, out=np.zeros_like(total), where=valid)
    variance = np.divide(squares, count, out=np.zeros_like(total), where=valid)
    rms = np.sqrt(np.maximum(0, variance - mean * mean))
    result = []
    for n in (0, 2, 3, 4):
        lo = low if n == 0 else np.maximum(low, mean - n * rms)
        hi = high if n == 0 else np.minimum(high, mean + n * rms)
        result.append(
            np.stack(
                (np.where(valid, lo, -np.inf), np.where(valid, hi, np.inf)), axis=-1
            )
        )
    return np.stack(result)


def keep_triplets(values, indices, bounds):
    windows = bounds[:, indices]
    individual = (
        (values[None] >= windows[..., 0]) & (values[None] <= windows[..., 1])
    ) | ~np.isfinite(values)[None]
    combined = individual.all(axis=2, keepdims=True)
    return np.concatenate((individual, combined), axis=2).transpose(1, 0, 2)


def add_support(graph, supports, kept):
    for variant in range(kept.shape[1]):
        for method in range(kept.shape[2]):
            graph[supports[kept[:, variant, method]].ravel(), variant, method] = True


def training_count_diagnostics(kept, indices, counts, target):
    samples = counts[indices[target]].min(axis=1)
    groups = np.searchsorted([0, 1, 4, 15, 31, 99, 999], samples)
    failed = np.zeros((8, 4, 5), dtype=np.int64)
    np.add.at(failed, groups, ~kept[target])
    return np.bincount(groups, minlength=8), failed


def read_bounds(directory, baseline):
    import uproot

    with uproot.open(directory / "native_2000.triplets.root") as source:
        tree = source["TreeModuleTriplet"]
        names = ["Module1", "Module2", "Module3"]
        names += [
            f"{name}_{stat}"
            for name in ROOT_NAMES
            for stat in ("count", "min", "max", "sum", "sumSq")
        ]
        data = tree.arrays(names, library="np")
    modules = np.column_stack([data[f"Module{i}"] for i in (1, 2, 3)])
    compact = np.searchsorted(baseline.modules, modules)
    present = (compact < len(baseline.modules)).all(axis=1)
    present &= (
        baseline.modules[np.minimum(compact, len(baseline.modules) - 1)] == modules
    ).all(axis=1)
    rows = np.flatnonzero(present)
    keys = baseline.encode(compact[rows])
    indices = np.searchsorted(baseline.keys, keys)
    matched = indices < len(baseline.keys)
    matched &= baseline.keys[np.minimum(indices, len(baseline.keys) - 1)] == keys
    rows, indices = rows[matched], indices[matched]
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate native module triplets")
    arrays = [
        np.column_stack([data[f"{name}_{stat}"] for name in ROOT_NAMES])
        for stat in ("count", "min", "max", "sum", "sumSq")
    ]
    expected = fixed_bounds(*arrays)
    bounds = np.empty((4, len(baseline.keys), 4, 2))
    bounds[..., 0], bounds[..., 1] = -np.inf, np.inf
    for v, label in enumerate(VARIANTS):
        with uproot.open(directory / "variants" / f"{label}.triplets.root") as source:
            actual = source["TreeModuleTriplet"].arrays(
                ["Module1", "Module2", "Module3"]
                + [f"{name}_{side}" for name in ROOT_NAMES for side in ("min", "max")],
                library="np",
            )
        for i in (1, 2, 3):
            np.testing.assert_array_equal(actual[f"Module{i}"], modules[:, i - 1])
        stored = np.stack(
            [
                np.column_stack([actual[f"{name}_{side}"] for name in ROOT_NAMES])
                for side in ("min", "max")
            ],
            axis=-1,
        )
        np.testing.assert_allclose(stored, expected[v], rtol=1e-12, atol=1e-12)
        bounds[v, indices] = stored[rows]
    count = np.zeros((len(baseline.keys), 4), dtype=np.uint64)
    count[indices] = arrays[0][rows]
    coverage = dict(
        native_module_triplets=len(modules),
        baseline_module_triplets=len(baseline.keys),
        matched_module_triplets=len(indices),
        valid_training_rows_per_coordinate=arrays[0].sum(axis=0).tolist(),
        baseline_triplets_with_statistics=(count > 0).sum(axis=0).tolist(),
    )
    return bounds, count, coverage


def initialize(map_path, bounds_path, kernel, physics_library):
    global BASELINE, BOUNDS, COUNTS, GEOMETRY, PHYSICS
    import torch
    from .cuda_geometry import InstalledGeometry

    torch.set_num_threads(1)
    BASELINE = MapIndex.read(map_path)
    with np.load(bounds_path) as data:
        BOUNDS, COUNTS = data["bounds"], data["counts"]
    GEOMETRY = InstalledGeometry(kernel)
    PHYSICS = NativePhysics(physics_library)


def evaluate(task):
    event_id, path, output = task
    output = Path(output)
    if output.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    features = EventFeatures(load_event(path), BASELINE)
    graphs = np.zeros((features.edges.shape[1], 4, 5), dtype=bool)
    supported = np.zeros(len(graphs), dtype=bool)
    triplet_counts = np.zeros((4, 5), dtype=np.int64)
    count_diagnostic = np.zeros(8, dtype=np.int64)
    failed_diagnostic = np.zeros((8, 4, 5), dtype=np.int64)
    total = invalid = uncovered = 0
    for batch in reconstruct(
        features.edges, features.modules, features.xyz, BASELINE, geometry=GEOMETRY
    ):
        supports, indices = batch["supports"], batch["map_index"]
        supported[supports.ravel()] = True
        values = PHYSICS(features.xyz[batch["hits"]])
        kept = keep_triplets(values, indices, BOUNDS)
        target = (
            classify_triplets(supports, features.edge_pid, features.edge_target) == 1
        )
        count_bins, failed_bins = training_count_diagnostics(
            kept, indices, COUNTS, target
        )
        count_diagnostic += count_bins
        failed_diagnostic += failed_bins
        add_support(graphs, supports, kept)
        triplet_counts += kept.sum(axis=0)
        total += len(indices)
        invalid += int((~np.isfinite(values).all(axis=1)).sum())
        uncovered += int((COUNTS[indices] == 0).any(axis=1).sum())
    if not supported.all():
        raise ValueError(
            f"Baseline mismatch in event {event_id}: {(~supported).sum()} edges"
        )
    result = dict(
        event=event_id,
        total_triplets=total,
        invalid_triplets=invalid,
        uncovered_triplets=uncovered,
        missing_baseline_edges=0,
        target_triplets_by_training_count=count_diagnostic.tolist(),
        target_triplet_failures_by_training_count=failed_diagnostic.tolist(),
        methods={},
    )
    for v, variant in enumerate(VARIANTS):
        for m, method in enumerate(METHODS):
            row = metrics(features, graphs[:, v, m], False)
            row["triplets_kept"] = int(triplet_counts[v, m])
            result["methods"][f"{variant}/{method}"] = row
    result["seconds"] = time.monotonic() - start
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result) + "\n")
    temporary.replace(output)
    return dict(event=event_id, seconds=result["seconds"], baseline_edges=len(graphs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    manifest = json.loads((args.study / "manifest.json").read_text())
    training = json.loads((args.study / "full_models/training.json").read_text())
    kernel = training["geometry_kernel"]["path"]
    assert sha256(kernel) == training["geometry_kernel"]["sha256"]
    assert sha256(manifest["map"]) == manifest["map_sha256"]
    complete = json.loads((args.native / "training_complete.json").read_text())
    for path, checksum in complete["outputs"].items():
        if sha256(path) != checksum:
            raise ValueError(f"Changed training output: {path}")
    staging = json.loads((args.graphs / "complete.json").read_text())
    assert staging["manifest_sha256"] == sha256(args.study / "manifest.json")
    output = args.native / "evaluation"
    physics_library = args.native.resolve() / "libtriplet_physics.so"
    output.mkdir(exist_ok=True)
    config = dict(
        manifest_sha256=sha256(args.study / "manifest.json"),
        outputs=complete["outputs"],
        sources={
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "native_scalar.py",
                "native_physics.py",
                "extract.py",
                "features.py",
                "geometry.py",
                "graph_evaluation.py",
                "core.py",
                "cuda_geometry.py",
            )
        },
        kernel=training["geometry_kernel"],
        physics_library=dict(path=str(physics_library), sha256=sha256(physics_library)),
        test_ids=sorted(manifest["splits"]["test"]),
        policy="fixed native module bounds; unknown and invalid uncut; no hierarchical fallback; no calibration",
    )
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Evaluation configuration changed")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    bounds_path = output / "bounds.npz"
    if not bounds_path.exists():
        baseline = MapIndex.read(manifest["map"])
        bounds, count, coverage = read_bounds(args.native, baseline)
        np.savez(bounds_path, bounds=bounds, counts=count)
        (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
        del baseline, bounds, count
    ids = config["test_ids"][: args.limit or None]
    tasks = [
        (
            event,
            args.graphs / "testset" / f"event{event}.pyg.gz",
            output / "events" / f"{event}.json",
        )
        for event in ids
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(manifest["map"], bounds_path, kernel, physics_library),
    ) as pool:
        for result in pool.map(evaluate, tasks):
            print(json.dumps(result), flush=True)
    (output / ("pilot_complete.json" if args.limit else "complete.json")).write_text(
        json.dumps(dict(events=len(ids), ids=ids)) + "\n"
    )


if __name__ == "__main__":
    main()
