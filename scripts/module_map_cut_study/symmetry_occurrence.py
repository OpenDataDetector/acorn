"""Measure an occurrence-only topology cut on existing symmetry-map windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import uproot

from . import symmetry_evaluation as evaluation
from .manifest import sha256


def add_supports(graph, supports, accepted, occurrences, minimum):
    keep = accepted & (occurrences >= minimum)
    graph[supports[keep].ravel()] = True
    return int(keep.sum())


def prepare_counts(source, output):
    config = json.loads((source / "maps.json").read_text())
    topology = np.load(source / "topology.npz")
    modules, index = topology["modules"], topology["source_index"]
    path = Path(config["original"]) / "merged/through_1000.triplets.root"
    with uproot.open(path) as file:
        raw = file["TreeModuleTriplet"].arrays(
            ["Module1", "Module2", "Module3", "Occurence"], library="np"
        )
    raw_modules = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    a, b = np.lexsort(raw_modules.T[::-1]), np.lexsort(modules[index].T[::-1])
    np.testing.assert_array_equal(raw_modules[a], modules[index[b]])
    counts = {"baseline": np.zeros(len(modules))}
    counts["baseline"][index[b]] = raw["Occurence"][a]
    for mode in ("rotation", "reflection", "combined"):
        with np.load(source / "statistics" / f"{mode}.npz") as saved:
            counts[mode] = saved["z0_12"][:, 0]
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "counts.npz", **counts)
    (output / "counts_provenance.json").write_text(
        json.dumps(
            dict(
                source=str(source),
                raw_sha256=sha256(path),
                topology_sha256=sha256(source / "topology.npz"),
                definition="Unpooled Occurence; after pooling, sum of Occurence over the geometric symmetry class (same count as z0_12). This is not an extra per-feature valid-count or zero-width cut. diff_dydx keeps its separately pooled exact-transform statistics.",
            ),
            indent=2,
        )
    )


def initialize(source, output, count_path):
    evaluation.initialize(source)
    global OUTPUT, COUNTS
    OUTPUT = Path(output)
    topology = np.load(Path(source) / "topology.npz")["modules"]
    order = np.argsort(
        evaluation.INDEX.encode(np.searchsorted(evaluation.INDEX.modules, topology))
    )
    with np.load(count_path) as saved:
        COUNTS = np.stack(
            [
                saved[method.removesuffix("_expanded")][order]
                for method in evaluation.METHODS
            ]
        )


def evaluate(task):
    import torch

    event_id, cache = task
    output = OUTPUT / "events" / f"{event_id}.json"
    if output.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    event = evaluation.load_event(Path(cache) / f"event{event_id}.pyg.gz")
    target = evaluation.target_mask(event)
    xyz = np.column_stack([getattr(event, "hit_" + c).numpy() for c in "xyz"]).astype(
        float
    )
    edges = evaluation.build_edges(evaluation.BUILDER, evaluation.INDEX, event)
    labels, mapping = evaluation.truth_mapping(
        edges, event.track_edges.numpy(), len(xyz)
    )
    event.edge_index = torch.from_numpy(edges)
    event.edge_y = torch.from_numpy(labels)
    event.track_to_edge_map = torch.from_numpy(mapping)
    features = evaluation.EventFeatures(event, evaluation.INDEX)
    graphs = np.zeros((len(evaluation.METHODS), 2, edges.shape[1]), dtype=bool)
    triplets = np.zeros((len(evaluation.METHODS), 2), dtype=np.int64)
    supported = np.zeros(edges.shape[1], dtype=bool)
    for batch in evaluation.reconstruct(
        edges, features.modules, xyz, evaluation.INDEX, geometry=evaluation.GEOMETRY
    ):
        supports = batch["supports"]
        supported[supports.ravel()] = True
        values = np.column_stack(
            (batch["features"], evaluation.PHYSICS(xyz[batch["hits"]]))
        )
        accepted = evaluation.variant_masks(
            values,
            batch["map_index"],
            evaluation.LOW,
            evaluation.HIGH,
            evaluation.PRESENT,
        )
        for i in range(len(evaluation.METHODS)):
            occurrences = COUNTS[i, batch["map_index"]]
            for j, minimum in enumerate((1, 2)):
                triplets[i, j] += add_supports(
                    graphs[i, j], supports, accepted[:, i], occurrences, minimum
                )
    assert supported.all()
    assert not np.any(graphs[:, 1] & ~graphs[:, 0])
    prior = json.loads(
        (evaluation.RUN / "evaluation/events" / f"{event_id}.json").read_text()
    )
    found = mapping >= 0
    target_mapping = mapping[target & found]
    methods = {}
    for i, method in enumerate(evaluation.METHODS):
        data = []
        for j in (0, 1):
            data.append(
                dict(
                    edges=int(graphs[i, j].sum()),
                    target_kept=int(graphs[i, j, target_mapping].sum()),
                    target_total=int(target.sum()),
                    triplets_kept=int(triplets[i, j]),
                )
            )
        for field, value in data[0].items():
            assert value == prior["methods"][method][field], (event_id, method, field)
        methods[method] = dict(before=data[0], after=data[1])
    row = dict(event=event_id, methods=methods, seconds=time.monotonic() - start)
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(row))
    temporary.replace(output)
    return dict(event=event_id, seconds=row["seconds"])


def summarize(output, ids):
    rows = [json.loads((output / "events" / f"{i}.json").read_text()) for i in ids]
    draws = np.random.default_rng(42).integers(len(rows), size=(1000, len(rows)))
    summary = dict(events=len(rows), methods={})
    lines = [
        "# Occurrence > 1: 100-event comparison",
        "",
        "Same fixed 100-event validation sample as the earlier pilot. Cut applied after pooling, using geometric-class occurrence counts. All numerical windows unchanged; no zero-width cleaning or additional per-feature count cuts. Edge unions rebuilt from surviving triplets.",
        "",
        "| Map | Efficiency before [%] | After [%] | Loss [pp] | Mean edges before | After | Reduction [%] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in rows[0]["methods"]:
        before, after = [
            [r["methods"][method][key] for r in rows] for key in ("before", "after")
        ]
        total = np.array([r["target_total"] for r in before])
        truth = np.array([[r["target_kept"] for r in data] for data in (before, after)])
        edge = np.array([[r["edges"] for r in data] for data in (before, after)])
        delta = (
            100 * (truth[0] - truth[1])[draws].sum(axis=1) / total[draws].sum(axis=1)
        )
        item = dict(
            efficiency_before=100 * float(truth[0].sum() / total.sum()),
            efficiency_after=100 * float(truth[1].sum() / total.sum()),
            mean_edges_before=float(edge[0].mean()),
            mean_edges_after=float(edge[1].mean()),
            efficiency_loss_pp=100 * float((truth[0] - truth[1]).sum() / total.sum()),
            efficiency_loss_ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
            edge_reduction_percent=100 * float(1 - edge[1].sum() / edge[0].sum()),
            removed_edges=int((edge[0] - edge[1]).sum()),
            removed_target_edges=int((truth[0] - truth[1]).sum()),
        )
        summary["methods"][method] = item
        lines.append(
            f"| {method} | {item['efficiency_before']:.6f} | {item['efficiency_after']:.6f} | {item['efficiency_loss_pp']:.6f} | {item['mean_edges_before']:,.2f} | {item['mean_edges_after']:,.2f} | {item['edge_reduction_percent']:.6f} |"
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.prepare:
        prepare_counts(source, output)
        return
    config = json.loads((source / "maps.json").read_text())
    ids = json.loads((Path(config["original"]) / "comparison.json").read_text())["ids"][
        :100
    ]
    (output / "events").mkdir(parents=True, exist_ok=True)
    provenance = dict(
        source=str(source),
        ids=ids,
        counts_sha256=sha256(args.counts),
        source_maps_sha256=sha256(source / "maps.json"),
        source_evaluation_sha256=sha256(source / "evaluation/config.json"),
        code_sha256=sha256(Path(__file__)),
        evaluator_sha256=sha256(Path(evaluation.__file__)),
    )
    saved = output / "config.json"
    if saved.exists():
        assert json.loads(saved.read_text()) == provenance
    saved.write_text(json.dumps(provenance, indent=2))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(source), str(output), str(args.counts)),
    ) as pool:
        futures = [
            pool.submit(evaluate, (i, "/scratch/bhuth-native80k-validation-20260930"))
            for i in ids
        ]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    summarize(output, ids)
    (output / "complete.json").write_text(
        json.dumps(dict(events=100, baseline_parity=True))
    )


if __name__ == "__main__":
    main()
