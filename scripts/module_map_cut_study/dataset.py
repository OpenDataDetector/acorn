"""Reproducible sampled training caches; graph evaluation always streams all triplets."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .extract import MapIndex, classify_triplets, load_event, reconstruct
from .features import EventFeatures
from .manifest import sha256, source_hashes

FEATURE_SOURCES = [
    "extract.py",
    "geometry.py",
    "features.py",
    "core.py",
    "dataset.py",
    "cuda_geometry.py",
]

_MAP = None
_GEOMETRY = None


def initialize(path, kernel=None):
    global _MAP, _GEOMETRY
    _MAP = MapIndex.read(path)
    if kernel:
        from .cuda_geometry import InstalledGeometry

        _GEOMETRY = InstalledGeometry(kernel)


def event_path(manifest, role, event_id, graphs=None):
    split = {
        "train": "trainset",
        "validation": "valset",
        "calibration": "valset",
        "test": "testset",
    }[role]
    return Path(graphs or manifest["graphs"]) / split / f"event{event_id}.pyg.gz"


def extract_sample(task):
    path, output, event_id, fake_probability = task
    output = Path(output)
    if output.exists():
        return {"event": event_id, "cached": True}
    start = time.monotonic()
    event = load_event(path)
    features = EventFeatures(event, _MAP)
    supported = np.zeros(features.edges.shape[1], dtype=bool)
    rng = np.random.default_rng(np.random.SeedSequence([42, event_id]))
    accum = {}

    def sample(labels):
        probability = np.where(labels == 0, fake_probability, 1.0)
        keep = rng.random(len(probability)) < probability
        return keep, probability[keep]

    def append(data, prefix, probability):
        data["probability"] = probability.astype(np.float32)
        for key, values in data.items():
            accum.setdefault(prefix + key, []).append(values)

    counts = np.zeros(3, dtype=np.int64)
    for batch in reconstruct(
        features.edges, features.modules, features.xyz, _MAP, geometry=_GEOMETRY
    ):
        supported[batch["supports"].ravel()] = True
        labels = classify_triplets(
            batch["supports"], features.edge_pid, features.edge_target
        )
        counts += np.bincount(labels, minlength=3)
        keep, probability = sample(labels)
        data = features.triplets({name: values[keep] for name, values in batch.items()})
        append(data, "triplet_", probability)
    missing = int((~supported).sum())
    if missing:
        raise ValueError(
            f"event {event_id}: {missing} baseline edges have no reconstructed support"
        )
    labels = np.where(features.edge_target, 1, np.where(features.edge_true, 2, 0))
    keep, probability = sample(labels)
    append(features.doublets(np.flatnonzero(keep)), "doublet_", probability)
    arrays = {name: np.concatenate(parts) for name, parts in accum.items()}
    arrays.update(
        event_id=np.asarray(event_id), fake_probability=np.asarray(fake_probability)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.npz")
    np.savez(temporary, **arrays)
    temporary.replace(output)
    result = dict(
        event=event_id,
        seconds=time.monotonic() - start,
        bytes=output.stat().st_size,
        baseline_edges=len(supported),
        missing_edges=missing,
        triplet_counts=counts.tolist(),
        sampled_triplets=len(arrays["triplet_label"]),
        sampled_doublets=len(arrays["doublet_label"]),
    )
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def read_samples(directory, event_ids, kind="triplet", pixel=False):
    accum = {}
    for event_id in event_ids:
        with np.load(Path(directory) / f"event{event_id}.npz") as data:
            mask = (
                data[kind + "_pixel"]
                if pixel
                else np.ones(len(data[kind + "_label"]), dtype=bool)
            )
            for name in data.files:
                if name.startswith(kind + "_"):
                    accum.setdefault(name.removeprefix(kind + "_"), []).append(
                        data[name][mask]
                    )
            accum.setdefault("event", []).append(
                np.full(mask.sum(), event_id, dtype=np.int64)
            )
    return {name: np.concatenate(parts) for name, parts in accum.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--role", choices=["pilot", "train", "validation"], required=True
    )
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--fake-probability", type=float, default=0.005)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--kernel", type=Path, help="PTX extracted from the installed PyMMG library"
    )
    parser.add_argument(
        "--graphs", type=Path, help="verified staged copy of the frozen graphs"
    )
    args = parser.parse_args()
    if not 0 < args.fake_probability <= 1:
        raise ValueError("invalid sampling probability")
    manifest = json.loads(args.manifest.read_text())
    if args.graphs:
        staging = json.loads((args.graphs / "complete.json").read_text())
        if staging["manifest_sha256"] != sha256(args.manifest):
            raise ValueError("staged graphs belong to a different manifest")
    if sha256(manifest["map"]) != manifest["map_sha256"]:
        raise ValueError("frozen map changed")
    config = dict(
        manifest_sha256=sha256(args.manifest),
        fake_probability=args.fake_probability,
        schema=3,
        geometry_kernel=dict(
            path=str(args.kernel.resolve()), sha256=sha256(args.kernel)
        )
        if args.kernel
        else None,
        sources=source_hashes(FEATURE_SOURCES),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "cache_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("cache configuration mismatch")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    role = "train" if args.role == "pilot" else args.role
    ids = manifest["pilot"] if args.role == "pilot" else manifest["splits"][role]
    if args.limit:
        ids = ids[: args.limit]
    tasks = [
        (
            str(event_path(manifest, role, i, args.graphs)),
            str(args.output / f"event{i}.npz"),
            i,
            args.fake_probability,
        )
        for i in sorted(ids)
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(manifest["map"], args.kernel),
    ) as pool:
        for result in pool.map(extract_sample, tasks):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
