"""Attribute unique graph-edge support to min/max, RMS, tied or inactive bounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
import uproot
from .extract import MapIndex, load_event, reconstruct
from .native_comparison import build_edges, truth_mapping
from .cuda_geometry import InstalledGeometry
from .native_physics import NativePhysics
from .core import target_mask
from .symmetry_maps import FEATURES, columns, statistics
from .symmetry_bound_activity import bound_activity
from .manifest import sha256


def initialize(original, pooling=None, reference_folder=None):
    import torch
    from pymmg import GraphBuilder

    global ORIGINAL, INDEX, BUILDER, BOUNDS, STATES, GEOMETRY, PHYSICS, HISTORY, REFERENCES
    torch.set_num_threads(1)
    ORIGINAL = Path(original)
    prefix = Path(pooling) / "maps/combined" if pooling else ORIGINAL / "variants/rms4"
    HISTORY = Path(reference_folder) if pooling else ORIGINAL / "combinations_rms4"
    REFERENCES = ("c4_newmask0", "c4_newmask15") if pooling else ("0", "15")
    INDEX = MapIndex.read(str(prefix) + ".triplets.root")
    BUILDER = GraphBuilder(str(prefix))
    with uproot.open(str(prefix) + ".triplets.root") as f:
        data = f["TreeModuleTriplet"].arrays(library="np")
    mods = np.column_stack([data[f"Module{i}"] for i in (1, 2, 3)])
    order = np.lexsort(mods.T[::-1])
    mods = mods[order]
    np.testing.assert_array_equal(
        INDEX.keys, INDEX.encode(np.searchsorted(INDEX.modules, mods))
    )
    BOUNDS = np.stack(
        [
            np.column_stack([data[c][order] for c in columns(name)[:2]])
            for name in FEATURES
        ],
        axis=1,
    )
    del data
    if pooling:
        with np.load(Path(pooling) / "topology.npz") as topology:
            index = topology["source_index"]
            rawmods = topology["modules"][index]
        order = np.lexsort(rawmods.T[::-1])
        np.testing.assert_array_equal(rawmods[order], mods)
        with np.load(Path(pooling) / "statistics/combined.npz") as raw:
            STATES = np.stack(
                [bound_activity(raw[n][index[order]], 4)[0] for n in FEATURES], axis=1
            ).astype(np.int8)
    else:
        with uproot.open(ORIGINAL / "merged/through_1000.triplets.root") as f:
            raw = f["TreeModuleTriplet"].arrays(library="np")
        rawmods = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
        order = np.lexsort(rawmods.T[::-1])
        np.testing.assert_array_equal(rawmods[order], mods)
        STATES = np.stack(
            [bound_activity(statistics(raw, n)[order], 4)[0] for n in FEATURES], axis=1
        ).astype(np.int8)
    STATES[STATES < 0] = 3
    del raw
    training = json.loads((ORIGINAL.parent / "full_models/training.json").read_text())
    kernel = training["geometry_kernel"]
    assert sha256(kernel["path"]) == kernel["sha256"]
    GEOMETRY = InstalledGeometry(kernel["path"])
    PHYSICS = NativePhysics(
        ORIGINAL.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
    )


def evaluate(task):
    event_id, folder, cache = task
    path = Path(folder) / "events" / f"{event_id}.json"
    if path.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    event = load_event(Path(cache) / f"event{event_id}.pyg.gz")
    xyz = np.column_stack([getattr(event, "hit_" + c).numpy() for c in "xyz"]).astype(
        float
    )
    edges = build_edges(BUILDER, INDEX, event)
    _, mapping = truth_mapping(edges, event.track_edges.numpy(), len(xyz))
    target = target_mask(event)
    truth = mapping[target & (mapping >= 0)]
    buckets = {
        name: np.zeros((features, 2, 4, edges.shape[1]), dtype=bool)
        for name, features in [("old_only", 10), ("all_new", 14)]
    }
    triplet_counts = {
        name: np.zeros(b.shape[:3], dtype=np.int64) for name, b in buckets.items()
    }
    graphs = {name: np.zeros(edges.shape[1], dtype=bool) for name in buckets}
    totals = {name: 0 for name in buckets}
    for batch in reconstruct(
        edges, event.hit_module_id.numpy(), xyz, INDEX, geometry=GEOMETRY
    ):
        values = PHYSICS(xyz[batch["hits"]])
        b = BOUNDS[batch["map_index"], 10:]
        passed = (
            ((values >= b[:, :, 0]) & (values <= b[:, :, 1])) | ~np.isfinite(values)
        ).all(axis=1)
        states = STATES[batch["map_index"]].copy()
        states[:, 10:][~np.isfinite(values)] = 3
        for name, keep in [
            ("old_only", np.ones(len(passed), dtype=bool)),
            ("all_new", passed),
        ]:
            support = batch["supports"][keep]
            graphs[name][support.ravel()] = True
            totals[name] += len(support)
            for j in range(buckets[name].shape[0]):
                for side in range(2):
                    current = states[keep, j, side]
                    for code in range(4):
                        mask = current == code
                        triplet_counts[name][j, side, code] += int(mask.sum())
                        buckets[name][j, side, code, support[mask].ravel()] = True
    assert graphs["old_only"].all()
    historical = json.loads((HISTORY / "events" / f"{event_id}.json").read_text())[
        "methods"
    ]
    result = {}
    for name, reference in zip(("old_only", "all_new"), REFERENCES):
        graph = graphs[name]
        b = buckets[name]
        counts = dict(
            edges=int(graph.sum()),
            target_kept=int(graph[truth].sum()),
            target_total=int(target.sum()),
            triplets_kept=int(totals[name]),
        )
        for k, v in counts.items():
            assert v == historical[reference][k], (
                event_id,
                name,
                k,
                v,
                historical[reference][k],
            )
        kinds = b.sum(axis=2, dtype=np.uint8)
        for j in range(len(b)):
            for side in range(2):
                np.testing.assert_array_equal(kinds[j, side] > 0, graph)
        only = b & (kinds[:, :, None, :] == 1)
        result[name] = dict(
            **counts,
            any_support=b.sum(axis=-1).tolist(),
            exclusive_support=only.sum(axis=-1).tolist(),
            mixed_support=(kinds > 1).sum(axis=-1).tolist(),
            target_any_support=b[:, :, :, truth].sum(axis=-1).tolist(),
            target_exclusive_support=only[:, :, :, truth].sum(axis=-1).tolist(),
            target_mixed_support=(kinds[:, :, truth] > 1).sum(axis=-1).tolist(),
            triplet_source_counts=triplet_counts[name].tolist(),
        )
    result = dict(
        event=event_id, methods=result, seconds=time.monotonic() - start, parity=True
    )
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)
    return {k: v for k, v in result.items() if k != "methods"}


def summarize(folder, ids, pooled=False):
    rows = [json.loads((folder / "events" / f"{i}.json").read_text()) for i in ids]
    result = {}
    for name in rows[0]["methods"]:
        result[name] = {
            k: np.sum([r["methods"][name][k] for r in rows], axis=0).tolist()
            for k in rows[0]["methods"][name]
        }
        r = result[name]
        for field, total in [
            ("exclusive_support", "edges"),
            ("target_exclusive_support", "target_kept"),
        ]:
            mixed = "mixed_support" if total == "edges" else "target_mixed_support"
            np.testing.assert_array_equal(
                np.array(r[field]).sum(axis=-1) + np.array(r[mixed]),
                np.full(np.array(r[mixed]).shape, r[total]),
            )
    (folder / "summary.json").write_text(
        json.dumps(
            dict(
                events=len(ids),
                ids=ids,
                features=FEATURES,
                source_order=["minmax", "rms", "tie", "inactive_or_invalid_physics"],
                methods=result,
            ),
            indent=2,
        )
    )
    lines = [
        "# Unique edge support by active bound type",
        "",
        f"{len(ids)} fixed validation events. Separate lower and upper endpoints. Unpooled 4RMS bounds from the new 80k training statistics; ties use the audited 32-epsilon tolerance. Invalid new physics is classified as inactive for that triplet.",
        "",
        "old_only means the ten old cuts rebuilt from the new training statistics (u4_newmask0), not the original production map. all_new additionally applies all four new 4RMS cuts.",
        "",
        "An edge may have many accepted supporting triplets. Exclusive means every supporting triplet has the same bound source for that endpoint; mixed means multiple source categories occur. These describe support, not the causal effect of changing the bound.",
        "",
    ]
    for name, r in result.items():
        lines += [
            f"## {name}",
            "",
            "| Cut endpoint | Accepted triplets min/max [%] | Edges with any min/max support [%] | Edges exclusively min/max [%] | Edges exclusively RMS [%] | Edges exclusively tied/inactive [%] | Mixed-source edges [%] | Kept target edges exclusively min/max [%] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for j, feature in enumerate(FEATURES[: len(r["any_support"])]):
            for side, label in enumerate(("lower", "upper")):
                t = np.array(r["triplet_source_counts"][j][side])
                any_source = r["any_support"][j][side]
                only = r["exclusive_support"][j][side]
                values = [
                    100 * t[0] / t.sum(),
                    100 * any_source[0] / r["edges"],
                    100 * only[0] / r["edges"],
                    100 * only[1] / r["edges"],
                    100 * (only[2] + only[3]) / r["edges"],
                    100 * r["mixed_support"][j][side] / r["edges"],
                    100 * r["target_exclusive_support"][j][side][0] / r["target_kept"],
                ]
                lines.append(
                    "| "
                    + feature
                    + " "
                    + label
                    + " | "
                    + " | ".join(f"{x:.2f}" for x in values)
                    + " |"
                )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")
    if pooled:
        text = (
            (folder / "REPORT.md")
            .read_text()
            .replace("Unpooled 4RMS bounds", "Combined-symmetry-pooled 4RMS bounds")
            .replace("(u4_newmask0)", "and then pooled (c4_newmask0)")
        )
        (folder / "REPORT.md").write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--pooling", type=Path, help="Saved combined 4RMS symmetry-map run")
    p.add_argument(
        "--reference-folder",
        type=Path,
        default=Path("agent_doc/module_map_research_20261001/sweep100"),
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=Path("/scratch/bhuth-native80k-validation-20260930"),
    )
    a = p.parse_args()
    ids = json.loads((a.original / "comparison.json").read_text())["ids"][: a.limit]
    (a.output / "events").mkdir(parents=True, exist_ok=True)
    config = dict(
        ids=ids,
        code_sha256=sha256(Path(__file__)),
        map_sha256=sha256(
            a.pooling / "maps/combined.triplets.root"
            if a.pooling
            else a.original / "variants/rms4.triplets.root"
        ),
        stats_sha256=sha256(
            a.pooling / "statistics/combined.npz"
            if a.pooling
            else a.original / "merged/through_1000.triplets.root"
        ),
        pooling=str(a.pooling) if a.pooling else None,
        reference_folder=str(a.reference_folder) if a.pooling else None,
    )
    path = a.output / "config.json"
    if path.exists():
        assert json.loads(path.read_text()) == config
    path.write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(
        max_workers=a.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(
            str(a.original.resolve()),
            str(a.pooling.resolve()) if a.pooling else None,
            str(a.reference_folder.resolve()),
        ),
    ) as pool:
        for future in as_completed(
            [pool.submit(evaluate, (i, str(a.output), str(a.cache))) for i in ids]
        ):
            print(json.dumps(future.result()), flush=True)
    summarize(a.output, ids, pooled=bool(a.pooling))
    (a.output / "complete.json").write_text(json.dumps(dict(events=len(ids))))


if __name__ == "__main__":
    main()
