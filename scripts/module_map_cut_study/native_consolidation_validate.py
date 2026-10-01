"""Compare native MMG edge sets with the frozen study's reference acceptance."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
from . import map_research_evaluate as e
from .map_research_mapped import initialize as reference_initialize

RUN = Path("agent_doc/module_map_research_20261001/confirmation")
NAMES = [
    "cap1_shapeu6_dphiu4",
    "lowgrid_u4_du5_gu3",
    "lowgrid_u3_du4_gu4",
    "lowgrid_u3_du3_gu3",
    "cap2_shapeu8_dphiu4",
]
CACHE = Path("/scratch/bhuth-native80k-validation-20260930")


def initialize(mode, record_native_differences=False):
    import torch
    import pymmg

    global MODE, BUILDERS, ORIGINAL, REFERENCE_OPTIONS, REFERENCE_GROUPS
    global RECORD_NATIVE_DIFFERENCES
    MODE = mode
    RECORD_NATIVE_DIFFERENCES = record_native_differences
    torch.set_num_threads(1)
    cfg = json.loads((RUN / "study.json").read_text())
    ORIGINAL = Path(cfg["original"])
    if mode == "reference":
        assert not getattr(pymmg, "supported_triplet_cuts", ())
        reference_initialize(str(RUN.resolve()))
        BUILDERS = {}
        reference_names = [*NAMES, "u4"]
        REFERENCE_OPTIONS = sorted(
            {option for n in reference_names for option, _ in e.GROUPS[e.ALIASES[n]]}
        )
        REFERENCE_GROUPS = {
            n: [
                (REFERENCE_OPTIONS.index(option), mask)
                for option, mask in e.GROUPS[e.ALIASES[n]]
            ]
            for n in reference_names
        }
    else:
        assert len(pymmg.supported_triplet_cuts) == 4
        BUILDERS = {}
        for name in NAMES:
            prefix = RUN / "maps" / name
            BUILDERS[name] = (
                pymmg.GraphBuilder(str(prefix)),
                e.MapIndex.read(str(prefix) + ".triplets.root"),
            )
    extra = {"u4": ORIGINAL / "variants/rms4"}
    comparison = json.loads((ORIGINAL / "comparison.json").read_text())
    extra["old_rms4"] = Path(comparison["old_map"].removesuffix(".triplets.root"))
    if not Path(str(extra["old_rms4"]) + ".triplets.root").exists():
        extra["old_rms4"] = Path(
            "/eos/project-i01/n/ngt2-4/gnn_colliderml/full_odd_meanrms4/module_maps/colliderml_full_meanrms4_80000evts"
        )
    for name, prefix in extra.items():
        BUILDERS[name] = (
            pymmg.GraphBuilder(str(prefix)),
            e.MapIndex.read(str(prefix) + ".triplets.root"),
        )


def result(edges, event):
    encoded = np.sort(edges[0].astype(np.int64) * len(event.hit_id) + edges[1])
    _, mapping = e.truth_mapping(edges, event.track_edges.numpy(), len(event.hit_id))
    target = e.target_mask(event)
    return dict(
        edges=edges.shape[1],
        target_kept=int((target & (mapping >= 0)).sum()),
        target_total=int(target.sum()),
        edge_set_sha256=hashlib.sha256(encoded.tobytes()).hexdigest(),
    )


def evaluate(task):
    event_id, output = task
    path = Path(output) / f"{event_id}.json"
    if path.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    event = e.load_event(CACHE / f"event{event_id}.pyg.gz")
    methods = {}
    if MODE == "reference":
        xyz = np.column_stack(
            [getattr(event, "hit_" + c).numpy() for c in "xyz"]
        ).astype(float)
        edges = e.build_edges(e.BUILDER, e.INDEX, event)
        names = [*NAMES, "u4"]
        graphs = np.zeros((len(names), edges.shape[1]), dtype=bool)
        supported = np.zeros(edges.shape[1], dtype=bool)
        for batch in e.reconstruct(
            edges, event.hit_module_id.numpy(), xyz, e.INDEX, geometry=e.GEOMETRY
        ):
            supported[batch["supports"].ravel()] = True
            values = np.column_stack([batch["features"], e.PHYSICS(xyz[batch["hits"]])])
            passes = np.column_stack(
                [
                    e.pack_passes(values, b[batch["map_index"]])
                    for b in (e.BOUNDS[i] for i in REFERENCE_OPTIONS)
                ]
            )
            for j, name in enumerate(names):
                keep = e.accept_groups(passes, REFERENCE_GROUPS[name])
                graphs[j, batch["supports"][keep].ravel()] = True
        assert supported.all()
        methods.update(
            {name: result(edges[:, graphs[j]], event) for j, name in enumerate(names)}
        )
    for name, (builder, index) in BUILDERS.items():
        if name not in methods:
            methods[name] = result(e.build_edges(builder, index, event), event)
    expected_path = RUN / "evaluation/events" / f"{event_id}.json"
    if expected_path.exists():
        expected = json.loads(expected_path.read_text())["methods"]
        for name, m in methods.items():
            for k in ("edges", "target_kept", "target_total"):
                if (
                    MODE == "native"
                    and RECORD_NATIVE_DIFFERENCES
                    and k == "edges"
                    and m[k] != expected[name][k]
                ):
                    print(
                        json.dumps(
                            dict(
                                event=event_id,
                                method=name,
                                metric=k,
                                native=m[k],
                                reference=expected[name][k],
                            )
                        ),
                        flush=True,
                    )
                    continue
                assert m[k] == expected[name][k], (
                    event_id,
                    name,
                    k,
                    m[k],
                    expected[name][k],
                )
    data = dict(
        event=event_id, mode=MODE, methods=methods, seconds=time.monotonic() - start
    )
    path.write_text(json.dumps(data))
    return dict(event=event_id, seconds=data["seconds"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["reference", "native"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--ids", nargs="+", type=int)
    p.add_argument(
        "--record-native-differences",
        action="store_true",
        help="Record edge-count differences; target counts remain strict. Compare full hashes with native_consolidation_report afterwards.",
    )
    a = p.parse_args()
    ids = a.ids or json.loads((RUN / "study.json").read_text())["ids"]
    a.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=a.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(a.mode, a.record_native_differences),
    ) as pool:
        futures = [pool.submit(evaluate, (i, str(a.output))) for i in ids]
        for f in as_completed(futures):
            print(json.dumps(f.result()), flush=True)
    (a.output / "complete.json").write_text(json.dumps(dict(ids=ids, mode=a.mode)))


if __name__ == "__main__":
    main()
