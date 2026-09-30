"""Evaluate all subsets of the four new cuts with existing 4 RMS cuts fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import time

import numpy as np

from . import native_comparison as comparison
from .core import target_mask
from .extract import load_event, reconstruct
from .features import EventFeatures
from .manifest import sha256
from .native_scalar import ROOT_NAMES


def subset_masks(existing, physics, indices, old_bounds, new_bounds):
    old, new = old_bounds[indices], new_bounds[indices]
    base = ((existing >= old[..., 0]) & (existing <= old[..., 1])).all(axis=1)
    passed = ((physics >= new[..., 0]) & (physics <= new[..., 1])) | ~np.isfinite(
        physics
    )
    failed_bits = ((~passed).astype(np.uint8) * (1 << np.arange(4))).sum(axis=1)
    return base[:, None] & ((failed_bits[:, None] & np.arange(16)) == 0)


def add_support(graphs, supports, keep):
    for subset in range(16):
        graphs[subset, supports[keep[:, subset]].ravel()] = True


def verify_nested(graphs):
    for subset in range(1, 16):
        for bit in range(4):
            if subset & (1 << bit):
                parent = subset ^ (1 << bit)
                if np.any(graphs[subset] & ~graphs[parent]):
                    raise ValueError(f"Subset graphs not nested: {subset} vs {parent}")


def initialize(run_path):
    comparison.initialize(run_path)
    # Only 4 RMS bounds are used; retain the broad candidate graph for exact parity.
    comparison.OLD_BOUNDS = comparison.OLD_BOUNDS[-1:]
    comparison.NEW_BOUNDS = comparison.NEW_BOUNDS[-1:]


def evaluate(task):
    import torch

    event_id, cache_dir = task
    run = comparison.RUN
    output = run / "combinations_rms4/events" / f"{event_id}.json"
    if output.exists():
        return dict(event=event_id, cached=True)
    started = time.monotonic()
    event = load_event(Path(cache_dir) / f"event{event_id}.pyg.gz")
    previous = json.loads((run / "evaluation/events" / f"{event_id}.json").read_text())
    edges = comparison.build_edges(comparison.BUILDER, comparison.CANDIDATE, event)
    labels, mapping = comparison.truth_mapping(
        edges, event.track_edges.numpy(), len(event.hit_id)
    )
    event.edge_index = torch.from_numpy(edges)
    event.edge_y = torch.from_numpy(labels)
    event.track_to_edge_map = torch.from_numpy(mapping)
    features = EventFeatures(event, comparison.CANDIDATE)
    graphs = np.zeros((16, edges.shape[1]), dtype=bool)
    supported = np.zeros(edges.shape[1], dtype=bool)
    triplets = np.zeros(16, dtype=np.int64)
    total = invalid = 0
    for batch in reconstruct(
        edges,
        features.modules,
        features.xyz,
        comparison.CANDIDATE,
        geometry=comparison.GEOMETRY,
    ):
        supports = batch["supports"]
        supported[supports.ravel()] = True
        values = comparison.PHYSICS(features.xyz[batch["hits"]])
        keep = subset_masks(
            batch["features"],
            values,
            batch["map_index"],
            comparison.OLD_BOUNDS[0],
            comparison.NEW_BOUNDS[0],
        )
        full = comparison.joint_masks(
            batch["features"],
            values,
            batch["map_index"],
            comparison.OLD_BOUNDS,
            comparison.NEW_BOUNDS,
        )
        np.testing.assert_array_equal(keep[:, 15], full[:, 0])
        add_support(graphs, supports, keep)
        triplets += keep.sum(axis=0)
        total += len(values)
        invalid += int((~np.isfinite(values).all(axis=1)).sum())
    if not supported.all():
        raise ValueError(f"Missing candidate support: event {event_id}")
    verify_nested(graphs)
    target = target_mask(event)
    found = mapping >= 0
    methods = {}
    for subset in range(16):
        truth_kept = np.zeros(len(mapping), dtype=bool)
        truth_kept[found] = graphs[subset, mapping[found]]
        methods[str(subset)] = dict(
            edges=int(graphs[subset].sum()),
            target_total=int(target.sum()),
            target_kept=int((target & truth_kept).sum()),
            triplets_kept=int(triplets[subset]),
            efficiency_profiles=comparison.efficiency_profiles(event, graphs[subset]),
        )
    for key in (
        "edges",
        "target_total",
        "target_kept",
        "triplets_kept",
        "efficiency_profiles",
    ):
        if methods["15"][key] != previous["methods"]["rms4"][key]:
            raise ValueError(f"Published 4 RMS mismatch: event {event_id}, {key}")
    if (
        total != previous["total_triplets"]
        or edges.shape[1] != previous["candidate_edges"]
    ):
        raise ValueError(f"Candidate population changed: event {event_id}")
    result = dict(
        event=event_id,
        candidate_edges=edges.shape[1],
        total_triplets=total,
        invalid_triplets=invalid,
        candidate_support_verified=True,
        all_four_parity=True,
        nested_graphs=True,
        methods=methods,
        seconds=time.monotonic() - started,
        worker_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result) + "\n")
    temporary.replace(output)
    return {key: value for key, value in result.items() if key != "methods"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / "comparison.json").read_text())
    original = json.loads((run / "evaluation/config.json").read_text())
    for path, expected in original["maps"].items():
        if sha256(path) != expected:
            raise ValueError(f"Map changed: {path}")
    for name, expected in original["sources"].items():
        if sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Original evaluation source changed: {name}")
    training = json.loads((run.parent / "full_models/training.json").read_text())
    library = run.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
    if sha256(library) != original["physics_sha256"]:
        raise ValueError("Native physics library changed")
    if (
        sha256(training["geometry_kernel"]["path"])
        != training["geometry_kernel"]["sha256"]
    ):
        raise ValueError("CUDA geometry kernel changed")
    if sha256(run / "comparison.json") != original["comparison_sha256"]:
        raise ValueError("Validation manifest changed")
    output = run / "combinations_rms4"
    (output / "events").mkdir(parents=True, exist_ok=True)
    provenance = dict(
        original_evaluation_sha256=sha256(run / "evaluation/config.json"),
        comparison_sha256=sha256(run / "comparison.json"),
        source_sha256=sha256(__file__),
        cut_order=list(ROOT_NAMES),
        existing_bounds="new 4 RMS",
        new_bounds="new 4 RMS",
        reference="subset 0: new existing cuts only",
        subsets=list(range(16)),
        ids=config["ids"],
        kernel=training["geometry_kernel"],
    )
    saved = output / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != provenance:
        raise ValueError("Combination evaluation configuration changed")
    saved.write_text(json.dumps(provenance, indent=2) + "\n")
    ids = config["ids"][: args.limit or None]
    tasks = [
        (event, str(args.cache.resolve()))
        for event in ids
        if not (output / "events" / f"{event}.json").exists()
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(run),),
    ) as pool:
        futures = [pool.submit(evaluate, task) for task in tasks]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    (output / ("pilot_complete.json" if args.limit else "complete.json")).write_text(
        json.dumps(dict(events=len(ids), ids=ids)) + "\n"
    )


if __name__ == "__main__":
    main()
