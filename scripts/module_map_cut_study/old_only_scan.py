"""Scan legacy ten-cut maps with the unchanged native backend on fixed100."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

ROOT = Path("agent_doc/module_map_research_20261001")
RUN = ROOT / "old_only"
SOURCE = ROOT / "refinement"


def recipes():
    cfg = json.loads((SOURCE / "study.json").read_text())
    names = cfg["option_names"]
    methods = {}

    def add(name, base, dphi=None):
        assignment = [names.index(base)] * 10 + [-1] * 4
        if dphi:
            assignment[1] = assignment[5] = names.index(dphi)
        methods[name] = assignment

    for option in names:
        if option not in ("unclip_exact", "lmpe_exact") and "_n" not in option:
            add("old_" + option, option)
    for base in [
        "r3",
        "r35",
        "r4",
        "f3",
        "f35",
        "f4",
        "c3",
        "c35",
        "c4",
        "cap05",
        "cap1",
        "cap15",
        "cap2",
        "cap4",
        "pmle",
    ]:
        for dphi in ["u3", "u35", "u4"]:
            add(f"old_{base}_dphi{dphi}", base, dphi)
    cfg.update(methods=methods, topology="original; only legacy ten cuts enabled")
    return cfg


def export_map(task):
    import uproot
    import yaml
    from . import symmetry_maps as sm
    from .symmetry_root_export import convert, validate_native_schema

    name, assignment, cfg = task
    prefix = RUN / "maps" / name
    if prefix.with_suffix(".yaml").exists():
        return name + " cached"
    bounds = np.load(SOURCE / "bounds_sorted.npy", mmap_mode="r")
    modules = np.load(SOURCE / "modules.npy")
    with uproot.open(SOURCE / "maps/candidate.triplets.root") as f:
        version = f["TreeModuleTriplet"]["MMG_min_version"].array(library="np")[0]
    # The legacy writer deliberately emits only the original ten branches.
    sm.FEATURES = sm.FEATURES[:10]
    b = np.stack([bounds[assignment[j], :, j] for j in range(10)], axis=1)
    sm.write_maps(prefix, modules, b[..., 0], b[..., 1], version)
    for suffix in [".triplets.root", ".doublets.root"]:
        path = Path(str(prefix) + suffix)
        convert(path)
        validate_native_schema(path)
        with uproot.open(path) as f:
            assert not any(
                "curvature" in k or "circle_d0" in k or "z_residual" in k
                for k in f[f.keys()[0]].keys()
            )
    prefix.with_suffix(".yaml").write_text(
        yaml.safe_dump(
            dict(
                name=name,
                source=str(SOURCE.resolve()),
                cuts={
                    f: cfg["option_names"][assignment[j]]
                    for j, f in enumerate(sm.FEATURES)
                },
                disabled_new_cuts=True,
                topology=cfg["topology"],
            )
        )
    )
    return "Exported " + name


def prepare(workers):
    RUN.mkdir(exist_ok=True)
    (RUN / "maps").mkdir(exist_ok=True)
    cfg = recipes()
    (RUN / "study.json").write_text(json.dumps(cfg, indent=2))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(export_map, (n, a, cfg)) for n, a in cfg["methods"].items()
        ]
        for future in as_completed(futures):
            print(future.result(), flush=True)


def initialize():
    import torch
    import pymmg
    from .extract import load_event
    from .core import target_mask

    assert not getattr(pymmg, "supported_triplet_cuts", ())
    torch.set_num_threads(1)
    global EVENTS
    cfg = json.loads((RUN / "study.json").read_text())
    EVENTS = []
    for event_id in cfg["ids"]:
        event = load_event(
            Path("/scratch/bhuth-native80k-validation-20260930")
            / f"event{event_id}.pyg.gz"
        )
        target = target_mask(event)
        truth = event.track_edges.numpy()[:, target]
        keys = truth[0].astype(np.int64) * len(event.hit_id) + truth[1]
        EVENTS.append((event_id, event, keys))


def evaluate(name):
    import pymmg
    from .extract import MapIndex
    from .native_comparison import build_edges
    from .manifest import sha256

    out = RUN / "results" / (name + ".json")
    if out.exists():
        return name + " cached"
    start = time.monotonic()
    prefix = RUN / "maps" / name
    while not prefix.with_suffix(".yaml").exists():
        if time.monotonic() - start > 1800:
            raise TimeoutError(f"Map export did not finish: {name}")
        time.sleep(1)
    builder = pymmg.GraphBuilder(str(prefix))
    index = MapIndex.read(str(prefix) + ".triplets.root")
    rows = []
    for event_id, event, truth in EVENTS:
        edges = build_edges(builder, index, event)
        encoded = np.sort(edges[0].astype(np.int64) * len(event.hit_id) + edges[1])
        pos = np.searchsorted(encoded, truth)
        found = pos < len(encoded)
        if len(encoded):
            found &= encoded[np.minimum(pos, len(encoded) - 1)] == truth
        rows.append(
            dict(
                event=event_id,
                edges=edges.shape[1],
                target_kept=int(found.sum()),
                target_total=len(truth),
            )
        )
    data = dict(
        name=name,
        events=rows,
        seconds=time.monotonic() - start,
        map_sha256=sha256(str(prefix) + ".triplets.root"),
        doublets_sha256=sha256(str(prefix) + ".doublets.root"),
        backend=pymmg.__file__,
        code_sha256=sha256(Path(__file__)),
    )
    out.write_text(json.dumps(data, indent=2))
    return dict(
        name=name,
        seconds=data["seconds"],
        edges=np.mean([r["edges"] for r in rows]),
        efficiency=100
        * sum(r["target_kept"] for r in rows)
        / sum(r["target_total"] for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "evaluate"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.workers)
    else:
        (RUN / "results").mkdir(exist_ok=True)
        cfg = json.loads((RUN / "study.json").read_text())
        with ProcessPoolExecutor(
            max_workers=a.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize,
        ) as pool:
            futures = [pool.submit(evaluate, n) for n in cfg["methods"]]
            for f in as_completed(futures):
                print(json.dumps(f.result()), flush=True)
        (RUN / "complete.json").write_text(
            json.dumps(dict(events=100, methods=len(cfg["methods"])))
        )


if __name__ == "__main__":
    main()
