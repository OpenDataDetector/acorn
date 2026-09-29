"""Checkpointed native accumulation with bounded intermediate storage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np
import uproot


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".partial.json")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def inspect_root(path):
    result = {}
    with uproot.open(path) as source:
        for name, obj in source.items():
            if hasattr(obj, "arrays"):
                arrays = obj.arrays(library="np")
                result[name.split(";")[0]] = dict(
                    entries=obj.num_entries,
                    branches=len(arrays),
                )
    if not result:
        raise ValueError(f"No trees in {path}")
    return result


def verify_event_partition(expected, groups):
    actual = [event for group in groups for event in group]
    if len(actual) != len(set(actual)) or sorted(actual) != sorted(expected):
        raise ValueError("Training events duplicated or missing")


def read_tree(path):
    with uproot.open(path) as source:
        return source["TreeModuleTriplet"].arrays(library="np")


def keys(data):
    modules = np.column_stack([data[f"Module{i}"] for i in (1, 2, 3)])
    return (
        np.ascontiguousarray(modules, dtype=np.uint64)
        .view([("a", "<u8"), ("b", "<u8"), ("c", "<u8")])
        .reshape(-1)
    )


def audit_merge(output, inputs):
    merged = read_tree(output)
    order = np.argsort(keys(merged))
    ordered = keys(merged)[order]
    assert len(np.unique(ordered)) == len(ordered)
    names = [
        n
        for n in merged
        if n == "Occurence" or re.search(r"(count|min|max|sum|sumSq)(_(12|23))?$", n)
    ]
    accum = {}
    for name in names:
        initial = np.inf if "min" in name else -np.inf if "max" in name else 0
        dtype = merged[name].dtype if initial == 0 else np.float64
        accum[name] = np.full(len(order), initial, dtype=dtype)
    for path in inputs:
        data = read_tree(path)
        local = keys(data)
        indices = np.searchsorted(ordered, local)
        np.testing.assert_array_equal(ordered[indices], local)
        for name in names:
            operation = (
                np.minimum if "min" in name else np.maximum if "max" in name else np.add
            )
            operation.at(accum[name], indices, data[name])
    for name in names:
        expected = merged[name][order]
        if "sum" in name:
            np.testing.assert_allclose(
                accum[name], expected, rtol=1e-10, atol=1e-9, err_msg=name
            )
        else:
            np.testing.assert_array_equal(accum[name], expected, err_msg=name)
    return dict(module_triplets=len(order), checked_branches=names, inputs=len(inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("/shared/ModuleMapGraph"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("shards", "complete", "logs", "merged", "merge_inputs", "audits"):
        (out / name).mkdir(exist_ok=True)
    with args.split.open() as stream:
        ids = sorted(
            int(row["event_id"])
            for row in csv.DictReader(stream)
            if row["dataset"] == "trainset"
        )
    assert len(ids) == len(set(ids)) == 80000
    groups = {}
    for event in ids:
        groups.setdefault(event // 100, []).append(event)
    binary = args.repo / "agent_work/build/CPU"
    creator = binary / "ModuleMapCreatorColliderML.exe"
    merger = binary / "ModuleMapFileMergerDouble.exe"
    files = [creator, merger, *sorted(binary.glob("lib*.so"))]
    source_names = [
        "CPU/src/module_map_triplet.cpp",
        "CPU/src/module_triplet.cpp",
        "CPU/src/TTree_colliderml.cpp",
        "CPU/src/hits_infos.cpp",
        "CPU/include/MMG/triplet_physics.hpp",
        "CPU/include/MMG/scalar_statistics.hpp",
    ]
    files += [args.repo / name for name in source_names]
    config = dict(
        split_sha256=digest(args.split),
        ids=ids,
        workers=args.workers,
        batch_size=args.batch_size,
        measured_coordinates=True,
        native_population=True,
        min_pt_GeV=1,
        min_nhits=3,
        sources={str(p.resolve()): digest(p) for p in files},
        driver_sha256=digest(__file__),
    )
    configuration = out / "training.json"
    if configuration.exists() and json.loads(configuration.read_text()) != config:
        raise ValueError("Training configuration changed")
    write_json(configuration, config)
    data = Path("/eos/project/n/ngt2-4/data/ColliderML-Release-1/data")

    def products(prefix):
        return [
            Path(str(prefix) + f".{kind}.root") for kind in ("triplets", "doublets")
        ]

    def run_shard(index):
        marker = out / "complete" / f"{index:05d}.json"
        if marker.exists():
            record = json.loads(marker.read_text())
            assert record["events"] == groups[index]
            for path, checksum in record["sha256"].items():
                assert digest(path) == checksum
            return record
        prefix = out / "shards" / f"shard_{index:05d}"
        command = [
            "/usr/bin/time",
            "-v",
            "-o",
            str(out / "logs" / f"resource_{index:05d}.txt"),
            str(creator),
            "--input-hits-colliderml",
            str(
                data
                / "ttbar_pu200_tracker_hits"
                / f"train-{index:05d}-of-01000.parquet"
            ),
            "--input-particles-colliderml",
            str(data / "ttbar_pu200_particles" / f"train-{index:05d}-of-01000.parquet"),
            "--dataset-split-csv",
            str(args.split.resolve()),
            "--dataset",
            "trainset",
            "--min-pt-cut",
            "1",
            "--min-nhits",
            "3",
            "--output-module-map",
            str(prefix),
        ]
        log = out / "logs" / f"shard_{index:05d}.log"
        start = time.monotonic()
        with log.open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        assert re.findall(
            r"ColliderML shard: (\d+) matched events", log.read_text()
        ) == [str(len(groups[index]))]
        integrity = {str(p): inspect_root(p) for p in products(prefix)}
        resource = (out / "logs" / f"resource_{index:05d}.txt").read_text()
        peak = int(
            re.search(r"Maximum resident set size \(kbytes\): (\d+)", resource)[1]
        )
        record = dict(
            shard=index,
            events=groups[index],
            seconds=time.monotonic() - start,
            peak_rss_kib=peak,
            bytes=sum(p.stat().st_size for p in products(prefix)),
            integrity=integrity,
            sha256={str(p): digest(p) for p in products(prefix)},
        )
        write_json(marker, record)
        print(
            json.dumps(
                {k: record[k] for k in ("shard", "seconds", "peak_rss_kib", "bytes")}
            ),
            flush=True,
        )
        return record

    state_path = out / "checkpoint.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else dict(shards=[], prefix=None, sha256={})
    )
    for path, checksum in state["sha256"].items():
        assert digest(path) == checksum
    if args.pilot_only:
        records = [
            run_shard(index) for index in (0, 500, 999) if index not in state["shards"]
        ]
        write_json(out / "pilot_complete.json", dict(records=records))
        return
    pilot = json.loads((out / "pilot_complete.json").read_text())["records"]
    peak = max(row["peak_rss_kib"] for row in pilot) * 1024
    if peak * args.workers > 120_000_000_000:
        raise ValueError("Pilot RSS exceeds the 120 GB worker budget")
    remaining = sorted(set(groups) - set(state["shards"]))
    for offset in range(0, len(remaining), args.batch_size):
        batch = remaining[offset : offset + args.batch_size]
        if shutil.disk_usage(out).free < 20 * 2**30:
            raise ValueError("Less than 20 GiB disk headroom")
        write_json(
            out / "status.json",
            dict(state="training", committed=len(state["shards"]), total=len(groups)),
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_shard, batch))
        input_dir = out / "merge_inputs"
        for link in input_dir.glob("*.root"):
            assert link.is_symlink()
            link.unlink()
        prefixes = ([Path(state["prefix"])] if state["prefix"] else []) + [
            out / "shards" / f"shard_{i:05d}" for i in batch
        ]
        for i, prefix in enumerate(prefixes):
            for path in products(prefix):
                (
                    input_dir / f"input_{i:05d}.{path.name.split('.')[-2]}.root"
                ).symlink_to(path)
        number = len(state["shards"]) + len(batch)
        merged_prefix = out / "merged" / f"through_{number:04d}"
        with (out / "logs" / f"merge_{number:04d}.log").open("w") as stream:
            subprocess.run(
                [
                    str(merger),
                    "--input-dir",
                    str(input_dir),
                    "--output-module-map",
                    str(merged_prefix),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        for path in products(merged_prefix):
            inspect_root(path)
        audit = audit_merge(
            products(merged_prefix)[0], [products(p)[0] for p in prefixes]
        )
        write_json(out / "audits" / f"merge_{number:04d}.json", audit)
        state = dict(
            shards=sorted(state["shards"] + batch),
            prefix=str(merged_prefix),
            sha256={str(p): digest(p) for p in products(merged_prefix)},
        )
        write_json(state_path, state)
        for prefix in prefixes:
            for path in products(prefix):
                path.unlink()
        print(
            f"Committed {number}/{len(groups)} shards; intermediates released",
            flush=True,
        )
    verify_event_partition(ids, [groups[i] for i in state["shards"]])
    write_json(
        out / "training_complete.json",
        dict(
            events=len(ids),
            shards=len(groups),
            outputs=state["sha256"],
            prefix=state["prefix"],
        ),
    )
    write_json(out / "status.json", dict(state="training_complete", events=len(ids)))


if __name__ == "__main__":
    main()
