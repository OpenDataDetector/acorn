"""Evaluate symmetry maps on complete candidate graphs with saved truth denominators."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import time

import numpy as np

from .core import target_mask
from .cuda_geometry import InstalledGeometry
from .extract import MapIndex, load_event, reconstruct
from .features import EventFeatures
from .graph_evaluation import metrics
from .manifest import sha256
from .native_comparison import build_edges, truth_mapping, efficiency_profiles
from .native_physics import NativePhysics
from .spatial_cuts import edge_bins, histogram, R_EDGES, Z_EDGES
from .symmetry_root_export import validate_native_schema


def variant_masks(values, indices, low, high, present):
    result = np.empty((len(indices), len(low)), dtype=bool)
    for i in range(len(low)):
        accepted = (values >= low[i, indices]) & (values <= high[i, indices])
        accepted[:, 10:] |= ~np.isfinite(values[:, 10:])
        result[:, i] = accepted.all(axis=1) & present[i, indices]
    return result


def initialize(run_path):
    import torch
    from pymmg import GraphBuilder

    global RUN, ORIGINAL, CONFIG, METHODS, INDEX, BUILDER, LOW, HIGH, PRESENT, PHYSICS, GEOMETRY, BASELINE, WIDER
    torch.set_num_threads(1)
    RUN = Path(run_path)
    specification = json.loads((RUN / "maps.json").read_text())
    ORIGINAL = Path(specification["original"])
    BASELINE = specification.get("baseline_variant", "rms4")
    WIDER = specification.get("wider_run")
    CONFIG = json.loads((ORIGINAL / "comparison.json").read_text())
    METHODS = specification["variants"]
    INDEX = MapIndex.read(RUN / "maps/candidate.triplets.root")
    BUILDER = GraphBuilder(str(RUN / "maps/candidate"))
    topology = np.load(RUN / "topology.npz")["modules"]
    order = np.argsort(INDEX.encode(np.searchsorted(INDEX.modules, topology)))
    low, high, present = [], [], []
    for method in METHODS:
        data = np.load(RUN / "maps" / f"{method}.npz")
        low.append(data["low"][order])
        high.append(data["high"][order])
        present.append(data["present"][order])
    LOW, HIGH, PRESENT = np.stack(low), np.stack(high), np.stack(present)
    training = json.loads((ORIGINAL.parent / "full_models/training.json").read_text())
    GEOMETRY = InstalledGeometry(training["geometry_kernel"]["path"])
    PHYSICS = NativePhysics(
        ORIGINAL.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
    )


def direct_graph(event, method_index):
    from pymmg import GraphBuilder

    name = METHODS[method_index]
    prefix = (
        ORIGINAL / "variants" / BASELINE if name == "baseline" else RUN / "maps" / name
    )
    index = MapIndex.read(str(prefix) + ".triplets.root")
    builder = GraphBuilder(str(prefix))
    edges = build_edges(builder, index, event)
    xyz = np.column_stack([getattr(event, "hit_" + c).numpy() for c in "xyz"])
    kept = np.zeros(edges.shape[1], dtype=bool)
    for batch in reconstruct(
        edges, event.hit_module_id.numpy(), xyz, index, geometry=GEOMETRY
    ):
        modules = event.hit_module_id.numpy()[batch["hits"]]
        keys = INDEX.encode(np.searchsorted(INDEX.modules, modules))
        indices = np.searchsorted(INDEX.keys, keys)
        np.testing.assert_array_equal(INDEX.keys[indices], keys)
        values = np.column_stack((batch["features"], PHYSICS(xyz[batch["hits"]])))
        selected = variant_masks(
            values,
            indices,
            LOW[method_index : method_index + 1],
            HIGH[method_index : method_index + 1],
            PRESENT[method_index : method_index + 1],
        )[:, 0]
        kept[batch["supports"][selected].ravel()] = True
    return edges[:, kept]


def evaluate(task):
    import torch

    event_id, cache = task
    output = RUN / "evaluation/events" / f"{event_id}.json"
    if output.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    event = load_event(Path(cache) / f"event{event_id}.pyg.gz")
    previous = json.loads(
        (ORIGINAL / "evaluation/events" / f"{event_id}.json").read_text()
    )
    xyz = np.column_stack([getattr(event, "hit_" + c).numpy() for c in "xyz"]).astype(
        float
    )
    target = target_mask(event)
    truth_bins = edge_bins(xyz, event.track_edges.numpy())
    size = (len(R_EDGES) - 1) * (len(Z_EDGES) - 1)
    target_total = histogram(truth_bins, size, target)
    graph_counts = [histogram(edge_bins(xyz, event.edge_index.numpy()), size)]
    target_counts = [
        histogram(truth_bins, size, target & (event.track_to_edge_map.numpy() >= 0))
    ]
    edges = build_edges(BUILDER, INDEX, event)
    edge_labels, mapping = truth_mapping(edges, event.track_edges.numpy(), len(xyz))
    event.edge_index = torch.from_numpy(edges)
    event.edge_y = torch.from_numpy(edge_labels)
    event.track_to_edge_map = torch.from_numpy(mapping)
    features = EventFeatures(event, INDEX)
    graphs = np.zeros((edges.shape[1], len(METHODS)), dtype=bool)
    supported = np.zeros(edges.shape[1], dtype=bool)
    triplets = np.zeros(len(METHODS), dtype=np.int64)
    for batch in reconstruct(edges, features.modules, xyz, INDEX, geometry=GEOMETRY):
        supports = batch["supports"]
        supported[supports.ravel()] = True
        values = np.column_stack((batch["features"], PHYSICS(xyz[batch["hits"]])))
        accepted = variant_masks(values, batch["map_index"], LOW, HIGH, PRESENT)
        for i in range(len(METHODS)):
            graphs[supports[accepted[:, i]].ravel(), i] = True
        triplets += accepted.sum(axis=0)
    if not supported.all():
        raise ValueError("Candidate-builder/reconstruction support mismatch")
    for mode in ("rotation", "reflection", "combined"):
        a, b = METHODS.index(mode), METHODS.index(mode + "_expanded")
        if (graphs[:, a] & ~graphs[:, b]).any():
            raise ValueError("Topology expansion lost existing accepted edges")
    direct_checked = event_id == CONFIG["ids"][0]
    if direct_checked:
        for i, name in enumerate(METHODS):
            direct = direct_graph(event, i)
            np.testing.assert_array_equal(
                np.sort(direct[0] * len(xyz) + direct[1]),
                np.sort(edges[0, graphs[:, i]] * len(xyz) + edges[1, graphs[:, i]]),
                err_msg=name,
            )
    result = dict(
        event=event_id,
        candidate_edges=edges.shape[1],
        direct_checked=direct_checked,
        methods={"old_rms4": previous["methods"]["old_rms4"]},
    )
    bins = edge_bins(xyz, edges)
    for i, name in enumerate(METHODS):
        row = metrics(features, graphs[:, i], False)
        row["efficiency_profiles"] = efficiency_profiles(event, graphs[:, i])
        row["triplets_kept"] = int(triplets[i])
        result["methods"][name] = row
        kept = np.zeros(len(mapping), dtype=bool)
        found = mapping >= 0
        kept[found] = graphs[mapping[found], i]
        graph_counts.append(histogram(bins, size, graphs[:, i]))
        target_counts.append(histogram(truth_bins, size, target & kept))
    for name in ("edges", "target_kept", "target_total", "triplets_kept"):
        if result["methods"]["baseline"][name] != previous["methods"][BASELINE][name]:
            raise ValueError(f"Unpooled baseline parity failed: {name}")
    if WIDER:
        wider = json.loads(
            (Path(WIDER) / "evaluation/events" / f"{event_id}.json").read_text()
        )
        for method in METHODS:
            for name in ("edges", "target_kept", "triplets_kept"):
                if result["methods"][method][name] > wider["methods"][method][name]:
                    raise ValueError(f"Narrower windows increased {method}: {name}")
    result["seconds"] = time.monotonic() - start
    result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    spatial_path = output.with_suffix(".npz")
    np.savez_compressed(
        spatial_path,
        graph=np.array(graph_counts).reshape(-1, len(R_EDGES) - 1, len(Z_EDGES) - 1),
        target=np.array(target_counts).reshape(-1, len(R_EDGES) - 1, len(Z_EDGES) - 1),
        target_total=target_total.reshape(len(R_EDGES) - 1, len(Z_EDGES) - 1),
    )
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result))
    temporary.replace(output)
    return {k: v for k, v in result.items() if k != "methods"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("/scratch/bhuth-native80k-validation-20260930"),
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run = args.run.resolve()
    output = run / "evaluation"
    (output / "events").mkdir(parents=True, exist_ok=True)
    original = Path(json.loads((run / "maps.json").read_text())["original"])
    config = json.loads((original / "comparison.json").read_text())
    for path in (run / "maps").glob("*.root"):
        validate_native_schema(path)
    provenance = dict(
        maps={p.name: sha256(p) for p in sorted((run / "maps").glob("*"))},
        sources={
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "symmetry_evaluation.py",
                "symmetry_root_export.py",
                "extract.py",
                "geometry.py",
                "core.py",
                "cuda_geometry.py",
                "features.py",
                "graph_evaluation.py",
                "native_comparison.py",
                "native_physics.py",
                "spatial_cuts.py",
            )
        },
        comparison_sha256=sha256(original / "comparison.json"),
        topology_sha256=sha256(run / "topology.npz"),
        maps_manifest_sha256=sha256(run / "maps.json"),
        physics_sha256=sha256(
            original.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
        ),
    )
    saved = output / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != provenance:
        raise ValueError("Evaluation inputs or sources changed")
    saved.write_text(json.dumps(provenance, indent=2))
    ids = config["ids"][: args.limit or None]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(run),),
    ) as pool:
        futures = [pool.submit(evaluate, (i, str(args.cache))) for i in ids]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    (output / ("pilot_complete.json" if args.limit else "complete.json")).write_text(
        json.dumps(dict(events=len(ids)))
    )


if __name__ == "__main__":
    main()
