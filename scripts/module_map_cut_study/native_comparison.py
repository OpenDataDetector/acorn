"""Compare complete jointly trained native maps on a frozen validation sample."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np

from .cuda_geometry import InstalledGeometry
from .extract import MapIndex, load_event, reconstruct
from .features import EventFeatures
from .graph_evaluation import metrics
from .manifest import sha256
from .native_physics import NativePhysics
from .native_scalar import ROOT_NAMES, VARIANTS
from .core import target_mask


def efficiency_profiles(event, accepted):
    target = target_mask(event)
    mapping = event.track_to_edge_map.numpy()
    found = mapping >= 0
    kept = np.zeros(len(mapping), dtype=bool)
    kept[found] = accepted[mapping[found]]
    result = {}
    for name, edges in (
        ("eta", np.linspace(-3, 3, 31)),
        ("pt", np.geomspace(1, 100, 21)),
    ):
        values = getattr(event, "track_particle_" + name).numpy()
        result[name] = dict(
            edges=edges.tolist(),
            total=np.histogram(values[target], edges)[0].tolist(),
            kept=np.histogram(values[target & kept], edges)[0].tolist(),
        )
    return result


def joint_masks(existing, physics, indices, old_bounds, new_bounds):
    old = old_bounds[:, indices]
    new = new_bounds[:, indices]
    accepted = ((existing[None] >= old[..., 0]) & (existing[None] <= old[..., 1])).all(
        axis=2
    )
    accepted &= (
        ((physics[None] >= new[..., 0]) & (physics[None] <= new[..., 1]))
        | ~np.isfinite(physics)[None]
    ).all(axis=2)
    return accepted.T


def truth_mapping(edges, truth, n_hits):
    edge_keys = edges[0].astype(np.int64) * n_hits + edges[1]
    truth_keys = truth[0].astype(np.int64) * n_hits + truth[1]
    order = np.argsort(edge_keys)
    sorted_keys = edge_keys[order]
    if len(sorted_keys) and np.any(np.diff(sorted_keys) == 0):
        raise ValueError("Duplicate candidate edges")
    mapping = np.full(len(truth_keys), -1, dtype=np.int64)
    labels = np.zeros(len(edge_keys), dtype=bool)
    if len(edge_keys):
        indices = np.searchsorted(sorted_keys, truth_keys)
        present = indices < len(sorted_keys)
        present &= sorted_keys[np.minimum(indices, len(sorted_keys) - 1)] == truth_keys
        mapping[present] = order[indices[present]]
        labels[mapping[present]] = True
    return labels, mapping


def initialize(run_path):
    import torch
    import uproot
    from pymmg import GraphBuilder

    global RUN, CONFIG, CANDIDATE, OLD, BUILDER, OLD_BUILDER, OLD_BOUNDS, NEW_BOUNDS, PHYSICS, GEOMETRY
    torch.set_num_threads(1)
    RUN = Path(run_path)
    CONFIG = json.loads((RUN / "comparison.json").read_text())
    CANDIDATE = MapIndex.read(RUN / "variants/minmax.triplets.root")
    OLD = MapIndex.read(CONFIG["old_map"])
    BUILDER = GraphBuilder(str(RUN / "variants/minmax"))
    OLD_BUILDER = GraphBuilder(CONFIG["old_map"].removesuffix(".triplets.root"))
    existing, physics = [], []
    for variant in VARIANTS:
        path = RUN / "variants" / f"{variant}.triplets.root"
        index = MapIndex.read(path)
        np.testing.assert_array_equal(index.modules, CANDIDATE.modules)
        np.testing.assert_array_equal(index.keys, CANDIDATE.keys)
        existing.append(np.stack((index.lower, index.upper), axis=-1))
        with uproot.open(path) as root:
            names = ["Module1", "Module2", "Module3"] + [
                f"{n}_{s}" for n in ROOT_NAMES for s in ("min", "max")
            ]
            arrays = root["TreeModuleTriplet"].arrays(names, library="np")
        modules = np.column_stack([arrays[f"Module{i}"] for i in (1, 2, 3)])
        order = np.argsort(
            CANDIDATE.encode(np.searchsorted(CANDIDATE.modules, modules))
        )
        physics.append(
            np.stack(
                [
                    np.column_stack([arrays[f"{n}_{s}"] for n in ROOT_NAMES])
                    for s in ("min", "max")
                ],
                axis=-1,
            )[order]
        )
    OLD_BOUNDS, NEW_BOUNDS = np.stack(existing), np.stack(physics)
    training = json.loads((RUN.parent / "full_models/training.json").read_text())
    GEOMETRY = InstalledGeometry(training["geometry_kernel"]["path"])
    PHYSICS = NativePhysics(
        RUN.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
    )


def build_edges(builder, index, event):
    import torch

    covered = np.isin(event.hit_module_id.numpy(), index.modules)
    original = torch.from_numpy(np.flatnonzero(covered))
    mask = torch.from_numpy(covered)
    edges = builder.build_edge_index(
        hit_id=event.hit_id[mask],
        hit_module_id=event.hit_module_id[mask],
        hit_x=event.hit_x[mask],
        hit_y=event.hit_y[mask],
        hit_z=event.hit_z[mask],
        nb_hits=int(covered.sum()),
    )
    return original[edges.cpu()].numpy()


def evaluate(task):
    import torch

    event_id, cache_dir = task
    output = RUN / "evaluation/events" / f"{event_id}.json"
    if output.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    cache = Path(cache_dir) / f"event{event_id}.pyg.gz"
    if not cache.exists():
        temporary = cache.with_suffix(".partial.gz")
        shutil.copyfile(Path(CONFIG["graphs"]) / "valset" / cache.name, temporary)
        temporary.replace(cache)
    event = load_event(cache)
    original_features = EventFeatures(event, OLD)
    old_metrics = metrics(
        original_features, np.ones(event.edge_index.shape[1], dtype=bool), False
    )
    old_metrics["efficiency_profiles"] = efficiency_profiles(
        event, np.ones(event.edge_index.shape[1], dtype=bool)
    )
    baseline_rebuilt = event_id in CONFIG["ids"][:3]
    if baseline_rebuilt:
        rebuilt = build_edges(OLD_BUILDER, OLD, event)
        base = len(event.hit_id)
        np.testing.assert_array_equal(
            np.sort(rebuilt[0] * base + rebuilt[1]),
            np.sort(event.edge_index[0].numpy() * base + event.edge_index[1].numpy()),
        )
    edges = build_edges(BUILDER, CANDIDATE, event)
    labels, mapping = truth_mapping(edges, event.track_edges.numpy(), len(event.hit_id))
    event.edge_index = torch.from_numpy(edges)
    event.edge_y = torch.from_numpy(labels)
    event.track_to_edge_map = torch.from_numpy(mapping)
    features = EventFeatures(event, CANDIDATE)
    supported = np.zeros(edges.shape[1], dtype=bool)
    graphs = np.zeros((edges.shape[1], len(VARIANTS)), dtype=bool)
    total = invalid = 0
    triplets = np.zeros(len(VARIANTS), dtype=np.int64)
    for batch in reconstruct(
        edges, features.modules, features.xyz, CANDIDATE, geometry=GEOMETRY
    ):
        supports = batch["supports"]
        supported[supports.ravel()] = True
        values = PHYSICS(features.xyz[batch["hits"]])
        keep = joint_masks(
            batch["features"], values, batch["map_index"], OLD_BOUNDS, NEW_BOUNDS
        )
        for v in range(len(VARIANTS)):
            graphs[supports[keep[:, v]].ravel(), v] = True
        triplets += keep.sum(axis=0)
        total += len(values)
        invalid += int((~np.isfinite(values).all(axis=1)).sum())
    if not supported.all():
        raise ValueError(
            f"New minmax candidate support mismatch: event {event_id}, missing {(~supported).sum()}"
        )
    if (
        (graphs[:, 1] & ~graphs[:, 2]).any()
        or (graphs[:, 2] & ~graphs[:, 3]).any()
        or (graphs[:, 3] & ~graphs[:, 0]).any()
    ):
        raise ValueError("Graph masks are not nested")
    result = dict(
        event=event_id,
        old_baseline_rebuilt=baseline_rebuilt,
        candidate_edges=edges.shape[1],
        candidate_support_missing=0,
        total_triplets=total,
        invalid_triplets=invalid,
        methods={"old_rms4": old_metrics},
    )
    for v, variant in enumerate(VARIANTS):
        row = metrics(features, graphs[:, v], False)
        row["efficiency_profiles"] = efficiency_profiles(event, graphs[:, v])
        row["triplets_kept"] = int(triplets[v])
        result["methods"][variant] = row
    result["seconds"] = time.monotonic() - start
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result) + "\n")
    temporary.replace(output)
    return dict(
        event=event_id,
        seconds=result["seconds"],
        candidate_edges=edges.shape[1],
        old_edges=old_metrics["edges"],
        new_rms4_edges=result["methods"]["rms4"]["edges"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / "comparison.json").read_text())
    output = run / "evaluation"
    (output / "events").mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    files = list((run / "variants").glob("*.root")) + [
        Path(config["old_map"]),
        Path(config["old_map"].replace(".triplets.root", ".doublets.root")),
    ]
    source_names = (
        "native_comparison.py",
        "extract.py",
        "geometry.py",
        "cuda_geometry.py",
        "native_physics.py",
        "graph_evaluation.py",
        "features.py",
        "core.py",
    )
    provenance = dict(
        comparison_sha256=sha256(run / "comparison.json"),
        maps={str(p): sha256(p) for p in files},
        sources={n: sha256(Path(__file__).with_name(n)) for n in source_names},
        physics_sha256=sha256(
            run.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
        ),
    )
    saved = output / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != provenance:
        raise ValueError("Evaluation configuration changed")
    saved.write_text(json.dumps(provenance, indent=2) + "\n")
    ids = config["ids"][: args.limit or None]
    tasks = [(i, str(args.cache.resolve())) for i in ids]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(run),),
    ) as pool:
        for result in pool.map(evaluate, tasks):
            print(json.dumps(result), flush=True)
    (output / ("pilot_complete.json" if args.limit else "complete.json")).write_text(
        json.dumps(dict(events=len(ids), ids=ids)) + "\n"
    )


if __name__ == "__main__":
    main()
