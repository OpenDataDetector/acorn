"""Fit new-variable windows and four triplet-classifier ablations."""

import argparse
import json
from pathlib import Path

import torch

from .dataset import FEATURE_SOURCES, read_samples
from .manifest import sha256, source_hashes
from .models import fit_classifier
from .windows import WindowModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scope", choices=["pixel", "full"], required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    train_ids = manifest["pilot"] if args.pilot else manifest["splits"]["train"]
    validation_ids = manifest["splits"]["validation"]
    cache = json.loads((args.samples / "cache_config.json").read_text())
    if cache["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("sample manifest mismatch")
    if cache["sources"] != source_hashes(FEATURE_SOURCES):
        raise ValueError("feature implementation changed since extraction")
    config = dict(
        manifest_sha256=sha256(args.manifest),
        scope=args.scope,
        train_ids=train_ids,
        validation_ids=validation_ids,
        seeds=args.seeds,
        epochs=args.epochs,
        pilot=args.pilot,
        min_count=32,
        min_events=5,
        windows_quantiles=[0.005, 0.995],
        fake_probability=cache["fake_probability"],
        feature_sources=cache["sources"],
        geometry_kernel=cache["geometry_kernel"],
        training_sources=source_hashes(["train.py", "models.py", "windows.py"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "training.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("refusing to mix different training runs")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    pixel = args.scope == "pixel"
    for kind in ("doublet", "triplet"):
        train = read_samples(args.samples, train_ids, kind, pixel=pixel)
        target = train["label"] == 1
        values = train["values"] if kind == "doublet" else train["physics"]
        window_path = args.output / f"{kind}_windows.npz"
        if not window_path.exists():
            windows = WindowModel.fit(
                values[target], train["groups"][target], train["event"][target]
            )
            windows.save(window_path)
        if kind == "doublet":
            del train
    validation = read_samples(args.samples, validation_ids, pixel=pixel)
    for variant in ("geometry", "linear", "existing", "augmented"):
        for seed in args.seeds:
            output = args.output / f"{variant}_{seed}.pt"
            if output.exists():
                continue
            result = fit_classifier(
                train, validation, variant, seed, args.device, epochs=args.epochs
            )
            result["training"] = config
            temporary = output.with_suffix(".partial.pt")
            torch.save(result, temporary)
            temporary.replace(output)
    artifacts = {
        p.name: sha256(p)
        for p in sorted(args.output.iterdir())
        if p.suffix in (".pt", ".npz") or p.name == "training.json"
    }
    (args.output / "artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")


if __name__ == "__main__":
    main()
