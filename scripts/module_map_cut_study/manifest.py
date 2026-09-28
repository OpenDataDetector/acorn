"""Freeze event selections before fitting or inspecting final test outcomes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import validate_splits


def select_events(pools, sizes, excluded=(), pilot_size=200, seed=42):
    rng = np.random.default_rng(seed)
    excluded = set(excluded)
    shuffled = {
        name: rng.permutation(sorted(set(map(int, ids)) - excluded)).tolist()
        for name, ids in sorted(pools.items())
    }
    sources = {
        "train": "trainset",
        "validation": "valset",
        "calibration": "valset",
        "test": "testset",
    }
    splits = {}
    for role, source in sources.items():
        count = sizes[role]
        if count > len(shuffled[source]):
            raise ValueError(f"not enough events available for {role}")
        splits[role], shuffled[source] = (
            shuffled[source][:count],
            shuffled[source][count:],
        )
    if pilot_size > sizes["train"]:
        raise ValueError("pilot exceeds training size")
    validate_splits(splits, pools["trainset"])
    return {
        "seed": seed,
        "splits": splits,
        "pilot": splits["train"][:pilot_size],
        "excluded": sorted(excluded),
    }


def sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def source_hashes(names):
    directory = Path(__file__).parent
    return {name: sha256(directory / name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--graphs", required=True, type=Path)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pools = {"trainset": [], "valset": [], "testset": []}
    with args.split.open() as stream:
        for row in csv.DictReader(stream):
            pools[row["dataset"]].append(int(row["event_id"]))
    # Historical scripts selected the first lexicographically sorted test files.
    explored = sorted(args.graphs.joinpath("testset").glob("*.pyg.gz"))[:1000]
    excluded = {int(p.name.split(".")[0].removeprefix("event")) for p in explored}
    excluded.add(12177)  # Numerical reconstruction development event, from valset.
    result = select_events(
        pools,
        {"train": 2000, "validation": 200, "calibration": 200, "test": 1000},
        excluded,
    )
    result.update(
        graphs=str(args.graphs.resolve()),
        map=str(args.map.resolve()),
        map_sha256=sha256(args.map),
        split=str(args.split.resolve()),
        split_sha256=sha256(args.split),
        map_training_count=len(pools["trainset"]),
        provenance="Benjamin confirmed original map used this trainset, 2026-09-28",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if json.loads(args.output.read_text()) != result:
            raise ValueError("refusing to overwrite a different frozen manifest")
    else:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({role: len(ids) for role, ids in result["splits"].items()})


if __name__ == "__main__":
    main()
