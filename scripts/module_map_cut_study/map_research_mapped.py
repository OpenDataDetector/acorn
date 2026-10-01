"""Run the same validated graph sweep with shared, sorted read-only bounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import numpy as np
from . import map_research_evaluate as engine
from .manifest import sha256
from .symmetry_root_export import validate_native_schema


def initialize(run_path):
    import torch
    from pymmg import GraphBuilder

    torch.set_num_threads(1)
    e = engine
    e.RUN = Path(run_path)
    e.CFG = json.loads((e.RUN / "study.json").read_text())
    e.INDEX = e.MapIndex.read(e.RUN / "maps/candidate.triplets.root")
    e.BUILDER = GraphBuilder(str(e.RUN / "maps/candidate"))
    modules = np.load(e.RUN / "modules.npy", mmap_mode="r")
    np.testing.assert_array_equal(
        e.INDEX.keys, e.INDEX.encode(np.searchsorted(e.INDEX.modules, modules))
    )
    e.BOUNDS = np.load(e.RUN / "bounds_sorted.npy", mmap_mode="r")
    assert e.BOUNDS.shape == (len(e.CFG["option_names"]), len(modules), 14, 2)
    e.ASSIGNMENTS = []
    e.ALIASES = {}
    for name, assignment in e.CFG["methods"].items():
        if assignment not in e.ASSIGNMENTS:
            e.ASSIGNMENTS.append(assignment)
        e.ALIASES[name] = e.ASSIGNMENTS.index(assignment)
    e.GROUPS = [e.group_assignment(a) for a in e.ASSIGNMENTS]
    original = Path(e.CFG["original"])
    training = json.loads((original.parent / "full_models/training.json").read_text())
    kernel = training["geometry_kernel"]
    assert sha256(kernel["path"]) == kernel["sha256"]
    e.GEOMETRY = e.InstalledGeometry(kernel["path"])
    e.PHYSICS = e.NativePhysics(
        original.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--cache",
        type=Path,
        default=Path("/scratch/bhuth-native80k-validation-20260930"),
    )
    a = p.parse_args()
    cfg = json.loads((a.run / "study.json").read_text())
    ids = cfg["ids"][: a.limit or None]
    (a.output / "events").mkdir(parents=True, exist_ok=True)
    for name in ("candidate.doublets.root", "candidate.triplets.root"):
        validate_native_schema(a.run / "maps" / name)
    provenance = dict(
        ids=ids,
        study_sha256=sha256(a.run / "study.json"),
        bounds_sha256=sha256(a.run / "bounds_sorted.npy"),
        candidate_sha256=sha256(a.run / "maps/candidate.triplets.root"),
        doublets_sha256=sha256(a.run / "maps/candidate.doublets.root"),
        code_sha256=sha256(Path(__file__)),
        engine_sha256=sha256(Path(engine.__file__)),
    )
    path = a.output / "config.json"
    if path.exists():
        assert json.loads(path.read_text()) == provenance
    path.write_text(json.dumps(provenance, indent=2))
    with ProcessPoolExecutor(
        max_workers=a.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(a.run.resolve()),),
    ) as pool:
        futures = [
            pool.submit(engine.evaluate, (i, str(a.output), str(a.cache))) for i in ids
        ]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    engine.summarize(a.output, ids)
    (a.output / "complete.json").write_text(json.dumps(dict(events=len(ids))))


if __name__ == "__main__":
    main()
