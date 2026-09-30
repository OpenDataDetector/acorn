"""Spatial edge counts for fixed 4 RMS cut subsets on the frozen validation set."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import time

import numpy as np

from . import native_comparison as comparison
from . import cut_combinations as combinations
from .core import target_mask
from .extract import load_event, reconstruct
from .features import EventFeatures
from .manifest import sha256

R_EDGES = np.arange(0.0, 1200.1, 20.0)
Z_EDGES = np.arange(-3200.0, 3200.1, 50.0)
METHODS = ["old_rms4"] + list(map(str, range(16)))


def edge_bins(xyz, edges, r_edges=R_EDGES, z_edges=Z_EDGES):
    xyz = np.asarray(xyz, dtype=np.float64)
    r_edges, z_edges = np.asarray(r_edges), np.asarray(z_edges)
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    midpoint_r = (r[edges[0]] + r[edges[1]]) / 2
    midpoint_z = (xyz[edges[0], 2] + xyz[edges[1], 2]) / 2
    ir = np.searchsorted(r_edges, midpoint_r, side="right") - 1
    iz = np.searchsorted(z_edges, midpoint_z, side="right") - 1
    ir[midpoint_r == r_edges[-1]] = len(r_edges) - 2
    iz[midpoint_z == z_edges[-1]] = len(z_edges) - 2
    valid = np.isfinite(midpoint_r) & np.isfinite(midpoint_z)
    valid &= (ir >= 0) & (ir < len(r_edges) - 1) & (iz >= 0) & (iz < len(z_edges) - 1)
    if not valid.all():
        raise ValueError(
            f"{int((~valid).sum())} edge midpoints outside spatial histogram"
        )
    return ir * (len(z_edges) - 1) + iz


def histogram(indices, size, accepted=None):
    selected = indices if accepted is None else indices[accepted]
    return np.bincount(selected, minlength=size)


def retention_ratio(numerator, denominator, minimum=100):
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )
    return np.ma.array(values, mask=(denominator <= 0) | (denominator < minimum))


def initialize(run_path):
    combinations.initialize(run_path)


def evaluate(task):
    import torch

    event_id, cache_dir = task
    run = comparison.RUN
    output = run / "spatial_rms4/events" / f"{event_id}.npz"
    if output.exists():
        return dict(event=event_id, cached=True)
    started = time.monotonic()
    event = load_event(Path(cache_dir) / f"event{event_id}.pyg.gz")
    xyz = np.column_stack(
        [getattr(event, "hit_" + coord).numpy() for coord in "xyz"]
    ).astype(np.float64)
    previous = json.loads(
        (run / "combinations_rms4/events" / f"{event_id}.json").read_text()
    )
    original = json.loads((run / "evaluation/events" / f"{event_id}.json").read_text())[
        "methods"
    ]["old_rms4"]
    shape = (len(R_EDGES) - 1, len(Z_EDGES) - 1)
    size = int(np.prod(shape))
    graph_counts = np.zeros((17, size), dtype=np.int64)
    target_counts = np.zeros_like(graph_counts)
    target = target_mask(event)
    truth_bins = edge_bins(xyz, event.track_edges.numpy())
    target_total = histogram(truth_bins, size, target)
    original_mapping = event.track_to_edge_map.numpy()
    graph_counts[0] = histogram(edge_bins(xyz, event.edge_index.numpy()), size)
    target_counts[0] = histogram(truth_bins, size, target & (original_mapping >= 0))
    assert graph_counts[0].sum() == original["edges"]
    assert target_counts[0].sum() == original["target_kept"]
    edges = comparison.build_edges(comparison.BUILDER, comparison.CANDIDATE, event)
    labels, mapping = comparison.truth_mapping(
        edges, event.track_edges.numpy(), len(xyz)
    )
    event.edge_index = torch.from_numpy(edges)
    event.edge_y = torch.from_numpy(labels)
    event.track_to_edge_map = torch.from_numpy(mapping)
    features = EventFeatures(event, comparison.CANDIDATE)
    graphs = np.zeros((16, edges.shape[1]), dtype=bool)
    supported = np.zeros(edges.shape[1], dtype=bool)
    triplets = np.zeros(16, dtype=np.int64)
    total = 0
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
        keep = combinations.subset_masks(
            batch["features"],
            values,
            batch["map_index"],
            comparison.OLD_BOUNDS[0],
            comparison.NEW_BOUNDS[0],
        )
        combinations.add_support(graphs, supports, keep)
        triplets += keep.sum(axis=0)
        total += len(values)
    assert supported.all() and total == previous["total_triplets"]
    combinations.verify_nested(graphs)
    indices = edge_bins(xyz, edges)
    found = mapping >= 0
    for subset in range(16):
        row = previous["methods"][str(subset)]
        truth_kept = np.zeros(len(mapping), dtype=bool)
        truth_kept[found] = graphs[subset, mapping[found]]
        graph_counts[subset + 1] = histogram(indices, size, graphs[subset])
        target_counts[subset + 1] = histogram(truth_bins, size, target & truth_kept)
        assert graph_counts[subset + 1].sum() == row["edges"]
        assert target_counts[subset + 1].sum() == row["target_kept"]
        assert target_total.sum() == row["target_total"]
        assert triplets[subset] == row["triplets_kept"]
    temporary = output.with_suffix(".partial.npz")
    np.savez_compressed(
        temporary,
        event=event_id,
        graph=graph_counts.reshape(17, *shape),
        target=target_counts.reshape(17, *shape),
        target_total=target_total.reshape(shape),
        seconds=time.monotonic() - started,
        parity=True,
    )
    temporary.replace(output)
    return dict(
        event=event_id,
        seconds=time.monotonic() - started,
        worker_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        all_subset_count_parity=True,
    )


def provenance(run):
    config = json.loads((run / "combinations_rms4/config.json").read_text())
    if sha256(run / "comparison.json") != config["comparison_sha256"]:
        raise ValueError("Validation manifest changed")
    if sha256(run / "evaluation/config.json") != config["original_evaluation_sha256"]:
        raise ValueError("Original evaluation configuration changed")
    if (
        sha256(Path(__file__).with_name("cut_combinations.py"))
        != config["source_sha256"]
    ):
        raise ValueError("Combination evaluator changed")
    original = json.loads((run / "evaluation/config.json").read_text())
    for path, expected in original["maps"].items():
        if sha256(path) != expected:
            raise ValueError(f"Map changed: {path}")
    for name, expected in original["sources"].items():
        if sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Source changed: {name}")
    if sha256(config["kernel"]["path"]) != config["kernel"]["sha256"]:
        raise ValueError("Geometry kernel changed")
    if (
        sha256(run.parent / "native_scalar_measured_20260929/libtriplet_physics.so")
        != original["physics_sha256"]
    ):
        raise ValueError("Native feature library changed")
    return dict(
        source_sha256=sha256(__file__),
        combination_config_sha256=sha256(run / "combinations_rms4/config.json"),
        r_edges=R_EDGES.tolist(),
        z_edges=Z_EDGES.tolist(),
        methods=METHODS,
        ids=config["ids"],
        location="Arithmetic midpoint of endpoint r and z; one entry per directed graph edge",
    )


def summarize(run):
    output = run / "spatial_rms4"
    config = json.loads((output / "config.json").read_text())
    assert provenance(run) == config
    assert json.loads((output / "complete.json").read_text())["ids"] == config["ids"]
    graph = np.zeros((17, len(R_EDGES) - 1, len(Z_EDGES) - 1), dtype=np.int64)
    target = np.zeros_like(graph)
    total = np.zeros_like(graph[0])
    hashes = {}
    for event in config["ids"]:
        path = output / "events" / f"{event}.npz"
        with np.load(path) as data:
            assert data["event"] == event and data["parity"]
            graph += data["graph"]
            target += data["target"]
            total += data["target_total"]
        hashes[str(event)] = sha256(path)
    summary = json.loads((run / "combinations_rms4/summary.json").read_text())
    original = json.loads((run / "comparison_summary.json").read_text())["models"][
        "old_rms4"
    ]["counts"]
    assert (
        graph[0].sum() == original["edges"]
        and target[0].sum() == original["target_kept"]
    )
    for subset in range(16):
        counts = summary["subsets"][str(subset)]["counts"]
        assert graph[subset + 1].sum() == counts["edges"]
        assert target[subset + 1].sum() == counts["target_kept"]
        assert total.sum() == counts["target_total"]
        assert np.all(graph[subset + 1] <= graph[1])
    np.savez_compressed(
        output / "histograms.npz",
        graph=graph,
        target=target,
        target_total=total,
        r_edges=R_EDGES,
        z_edges=Z_EDGES,
        methods=METHODS,
    )
    audit = dict(
        events=len(config["ids"]),
        all_subset_parity=True,
        no_spatial_overflow=True,
        global_sums_verified=True,
        event_sha256=hashes,
        histograms_sha256=sha256(output / "histograms.npz"),
    )
    temporary = output / "audit.partial.json"
    temporary.write_text(json.dumps(audit, indent=2) + "\n")
    temporary.replace(output / "audit.json")
    print("Spatial counts audited and ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.summarize:
        summarize(run)
        return
    if args.cache is None:
        parser.error("--cache is required for evaluation")
    output = run / "spatial_rms4"
    (output / "events").mkdir(parents=True, exist_ok=True)
    config = provenance(run)
    saved = output / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != config:
        raise ValueError("Spatial configuration changed")
    saved.write_text(json.dumps(config, indent=2) + "\n")
    ids = config["ids"][: args.limit or None]
    tasks = [
        (event, str(args.cache.resolve()))
        for event in ids
        if not (output / "events" / f"{event}.npz").exists()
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
