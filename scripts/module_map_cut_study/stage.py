"""Stage only frozen-manifest graph files, with a byte budget and content hashes."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dataset import event_path
from .manifest import sha256


def copy_verified(source, destination):
    destination = Path(destination)
    metadata = destination.with_suffix(destination.suffix + ".json")
    source_stat = Path(source).stat()
    if destination.exists() and metadata.exists():
        saved = json.loads(metadata.read_text())
        if (
            saved["bytes"] == source_stat.st_size
            and saved["source_mtime_ns"] == source_stat.st_mtime_ns
            and sha256(destination) == saved["sha256"]
        ):
            return saved
        raise ValueError(f"existing staged file failed validation: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    digest = hashlib.sha256()
    count = 0
    with open(source, "rb") as stream, temporary.open("wb") as output:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            output.write(block)
            digest.update(block)
            count += len(block)
    if count != source_stat.st_size:
        raise ValueError("source size changed while copying")
    temporary.replace(destination)
    result = dict(
        source=str(source),
        bytes=count,
        sha256=digest.hexdigest(),
        source_mtime_ns=source_stat.st_mtime_ns,
    )
    metadata.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--budget-gb",
        required=True,
        type=float,
        help="explicit staging allowance after checking pod quota and existing usage",
    )
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    sources = [
        event_path(manifest, role, i)
        for role, ids in manifest["splits"].items()
        for i in ids
    ]
    sources.sort(
        key=lambda p: (p.parent.name, int(p.name.split(".")[0].removeprefix("event")))
    )
    required = sum(p.stat().st_size for p in sources)
    if required > args.budget_gb * 1e9:
        raise ValueError(
            f"{required/1e9:.2f} GB required exceeds explicit staging budget"
        )
    # This supplements the explicit pod-budget check; filesystem free space alone is insufficient.
    if required > shutil.disk_usage(args.output.parent).free:
        raise ValueError("underlying filesystem has insufficient free space")
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(
        manifest_sha256=sha256(args.manifest),
        required_bytes=required,
        explicit_budget_gb=args.budget_gb,
    )
    config_path = args.output / "staging.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("staging configuration mismatch")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Staging {len(sources)} events, {required/1e9:.2f} GB", flush=True)

    def stage(source):
        return copy_verified(source, args.output / source.parent.name / source.name)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(stage, sources), 1):
            if index % 20 == 0 or index == len(sources):
                print(f'{index}/{len(sources)}; last={result["source"]}', flush=True)
    (args.output / "complete.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
