"""Evaluate exact edge unions for many interpretable map-window configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from .extract import MapIndex, load_event, reconstruct
from .native_comparison import build_edges, truth_mapping
from .cuda_geometry import InstalledGeometry
from .native_physics import NativePhysics
from .core import target_mask
from .manifest import sha256


def pack_passes(values, bounds):
    passed = (values >= bounds[:, :, 0]) & (values <= bounds[:, :, 1])
    passed[:, 10:] |= ~np.isfinite(values[:, 10:])
    return np.packbits(passed, axis=1, bitorder="little").view("<u2").ravel()


def group_assignment(assignment):
    return [
        (option, sum(1 << j for j, x in enumerate(assignment) if x == option))
        for option in sorted(set(assignment))
        if option >= 0
    ]


def accept_groups(passes, groups):
    accepted = np.ones(len(passes), dtype=bool)
    for option, mask in groups:
        accepted &= (passes[:, option] & mask) == mask
    return accepted


def initialize(run_path):
    import torch
    from pymmg import GraphBuilder

    global RUN, CFG, INDEX, BUILDER, BOUNDS, GEOMETRY, PHYSICS, ASSIGNMENTS, GROUPS, ALIASES
    torch.set_num_threads(1)
    RUN = Path(run_path)
    CFG = json.loads((RUN / "study.json").read_text())
    INDEX = MapIndex.read(RUN / "maps/candidate.triplets.root")
    BUILDER = GraphBuilder(str(RUN / "maps/candidate"))
    with np.load(RUN / "bounds.npz") as f:
        modules = f["modules"]
        order = np.argsort(INDEX.encode(np.searchsorted(INDEX.modules, modules)))
        BOUNDS = f["bounds"][:, order]
    ASSIGNMENTS = []
    ALIASES = {}
    for name, assignment in CFG["methods"].items():
        if assignment not in ASSIGNMENTS:
            ASSIGNMENTS.append(assignment)
        ALIASES[name] = ASSIGNMENTS.index(assignment)
    GROUPS = [group_assignment(a) for a in ASSIGNMENTS]
    original = Path(CFG["original"])
    training = json.loads((original.parent / "full_models/training.json").read_text())
    GEOMETRY = InstalledGeometry(training["geometry_kernel"]["path"])
    PHYSICS = NativePhysics(
        original.parent / "native_scalar_measured_20260929/libtriplet_physics.so"
    )


def evaluate(task):
    event_id, output, cache = task
    output = Path(output)
    path = output / "events" / f"{event_id}.json"
    if path.exists():
        return dict(event=event_id, cached=True)
    start = time.monotonic()
    cache = Path(cache)
    cache.mkdir(exist_ok=True, parents=True)
    eventpath = cache / f"event{event_id}.pyg.gz"
    if not eventpath.exists():
        temporary = eventpath.with_suffix(".partial.gz")
        shutil.copyfile(Path(CFG["graphs"]) / "valset" / eventpath.name, temporary)
        temporary.replace(eventpath)
    event = load_event(eventpath)
    target = target_mask(event)
    xyz = np.column_stack([getattr(event, "hit_" + c).numpy() for c in "xyz"]).astype(
        float
    )
    edges = build_edges(BUILDER, INDEX, event)
    _, mapping = truth_mapping(edges, event.track_edges.numpy(), len(xyz))
    graphs = np.zeros((len(GROUPS), edges.shape[1]), dtype=bool)
    supported = np.zeros(edges.shape[1], dtype=bool)
    triplets = np.zeros(len(GROUPS), dtype=np.int64)
    total_triplets = 0
    for batch in reconstruct(
        edges, event.hit_module_id.numpy(), xyz, INDEX, geometry=GEOMETRY
    ):
        supports = batch["supports"]
        supported[supports.ravel()] = True
        values = np.column_stack((batch["features"], PHYSICS(xyz[batch["hits"]])))
        passes = np.column_stack(
            [pack_passes(values, b[batch["map_index"]]) for b in BOUNDS]
        )
        for i, groups in enumerate(GROUPS):
            accepted = accept_groups(passes, groups)
            triplets[i] += accepted.sum()
            graphs[i, supports[accepted].ravel()] = True
        total_triplets += len(supports)
    assert supported.all(), (
        event_id,
        "missing candidate support",
        int((~supported).sum()),
    )
    found = target & (mapping >= 0)
    truth_indices = mapping[found]
    kept = graphs[:, truth_indices]
    counts = graphs.sum(axis=1)
    results = []
    for i in range(len(GROUPS)):
        profiles = {}
        for name, bins in [
            ("eta", np.linspace(-3, 3, 31)),
            ("pt", np.geomspace(1, 100, 21)),
        ]:
            values = getattr(event, "track_particle_" + name).numpy()
            profiles[name] = dict(
                edges=bins.tolist(),
                total=np.histogram(values[target], bins)[0].tolist(),
                kept=np.histogram(values[found][kept[i]], bins)[0].tolist(),
            )
        results.append(
            dict(
                edges=int(counts[i]),
                target_kept=int(kept[i].sum()),
                target_total=int(target.sum()),
                triplets_kept=int(triplets[i]),
                efficiency_profiles=profiles,
            )
        )
    methods = {name: results[i] for name, i in ALIASES.items()}
    original = json.loads(
        (Path(CFG["original"]) / "evaluation/events" / f"{event_id}.json").read_text()
    )
    source = json.loads(
        (Path(CFG["source"]) / "evaluation/events" / f"{event_id}.json").read_text()
    )
    for method, reference in [
        ("u4", original["methods"]["rms4"]),
        ("uminmax", original["methods"]["minmax"]),
        ("r4", source["methods"]["rotation"]),
        ("f4", source["methods"]["reflection"]),
        ("c4", source["methods"]["combined"]),
    ]:
        for key in ("edges", "target_kept", "target_total", "triplets_kept"):
            assert methods[method][key] == reference[key], (
                event_id,
                method,
                key,
                methods[method][key],
                reference[key],
            )
    combinations = (
        Path(CFG["original"]) / "combinations_rms4/events" / f"{event_id}.json"
    )
    previous = json.loads(combinations.read_text())
    for bits in range(16):
        for key in ("edges", "target_kept", "target_total", "triplets_kept"):
            assert (
                methods[f"u4_newmask{bits}"][key] == previous["methods"][str(bits)][key]
            ), (event_id, bits, key)
    # Existing historical combinations are reported alongside, without redefining them.
    methods["old_rms4"] = original["methods"]["old_rms4"]
    result = dict(
        event=event_id,
        methods=methods,
        candidate_edges=len(edges[0]),
        candidate_triplets=total_triplets,
        seconds=time.monotonic() - start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        baseline_parity=True,
    )
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)
    return {k: v for k, v in result.items() if k != "methods"}


def summarize(folder, ids):
    rows = [json.loads((folder / "events" / f"{i}.json").read_text()) for i in ids]
    names = rows[0]["methods"]
    total = sum(r["methods"]["u4"]["target_total"] for r in rows)
    methods = {}
    for name in names:
        edges = sum(r["methods"][name]["edges"] for r in rows)
        truth = sum(r["methods"][name]["target_kept"] for r in rows)
        methods[name] = dict(
            efficiency=100 * truth / total,
            mean_edges=edges / len(rows),
            target_kept=truth,
            target_total=total,
        )
    frontier = []
    for name, a in methods.items():
        if not any(
            b["target_kept"] >= a["target_kept"]
            and b["mean_edges"] <= a["mean_edges"]
            and (
                b["target_kept"] > a["target_kept"] or b["mean_edges"] < a["mean_edges"]
            )
            for b in methods.values()
        ):
            frontier.append(name)
    result = dict(
        events=len(rows),
        ids=ids,
        methods=methods,
        frontier=sorted(frontier, key=lambda n: methods[n]["efficiency"]),
    )
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# Map research sweep",
        "",
        f"{len(rows)} fixed validation events; full triplet-support edge unions.",
        "",
        "| Method | Efficiency [%] | Mean edges |",
        "|---|---:|---:|",
    ]
    for name in result["frontier"]:
        r = methods[name]
        lines.append(f"| {name} | {r['efficiency']:.6f} | {r['mean_edges']:,.0f} |")
    (folder / "FRONTIER.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument(
        "--cache",
        type=Path,
        default=Path("/scratch/bhuth-native80k-validation-20260930"),
    )
    a = p.parse_args()
    cfg = json.loads((a.run / "study.json").read_text())
    ids = cfg["ids"][: a.limit]
    (a.output / "events").mkdir(parents=True, exist_ok=True)
    provenance = dict(
        ids=ids,
        study_sha256=sha256(a.run / "study.json"),
        bounds_sha256=sha256(a.run / "bounds.npz"),
        candidate_sha256=sha256(a.run / "maps/candidate.triplets.root"),
        code_sha256=sha256(Path(__file__)),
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
        futures = [pool.submit(evaluate, (i, str(a.output), str(a.cache))) for i in ids]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    summarize(a.output, ids)
    (a.output / "complete.json").write_text(json.dumps(dict(events=len(ids))))


if __name__ == "__main__":
    main()
