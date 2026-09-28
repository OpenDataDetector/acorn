"""Calibrate on held-out events and evaluate the union of surviving triplet edges."""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .dataset import FEATURE_SOURCES, event_path
from .evaluate import accumulate_scores, TruthConnectivity, retention_threshold
from .extract import MapIndex, load_event, reconstruct
from .features import DOUBLET_NAMES, EventFeatures
from .geometry import PHYSICS_NAMES
from .manifest import sha256, source_hashes
from .models import Classifier
from .windows import WindowModel

RETENTIONS = [0.9999, 0.999, 0.995, 0.99]
REGION_VOLUMES = {
    "pixel": [16, 17, 18],
    "shortstrip": [23, 24, 25],
    "longstrip": [28, 29, 30],
    "barrel": [17, 24, 29],
    "endcap": [16, 18, 23, 25, 28, 30],
}


def window_directions(model, values, groups):
    signed, levels = model.score(values, groups, "lower")
    uncut = (levels[:, None] == 3) | ~np.isfinite(values)
    return {
        "lower": signed,
        "upper": np.where(uncut, np.inf, -signed),
        "window": np.where(uncut, np.inf, -np.abs(signed)),
    }, levels


class Study:
    def __init__(self, models, device="cpu"):
        self.models = Path(models)
        self.config = json.loads((self.models / "training.json").read_text())
        if self.config["feature_sources"] != source_hashes(FEATURE_SOURCES):
            raise ValueError("feature implementation changed since training")
        if self.config["training_sources"] != source_hashes(
            ["train.py", "models.py", "windows.py"]
        ):
            raise ValueError("training implementation changed")
        self.artifacts = json.loads((self.models / "artifacts.json").read_text())
        for name, expected in self.artifacts.items():
            if sha256(self.models / name) != expected:
                raise ValueError(f"model artifact changed: {name}")
        self.pixel = self.config["scope"] == "pixel"
        kernel = self.config.get("geometry_kernel")
        self.geometry = None
        if kernel:
            from .cuda_geometry import InstalledGeometry

            if sha256(kernel["path"]) != kernel["sha256"]:
                raise ValueError("installed geometry kernel changed")
            self.geometry = InstalledGeometry(kernel["path"])
        self.doublet_windows = WindowModel.load(self.models / "doublet_windows.npz")
        self.triplet_windows = WindowModel.load(self.models / "triplet_windows.npz")
        self.classifiers = {
            Path(name).stem: Classifier(
                torch.load(self.models / name, map_location="cpu", weights_only=False),
                device,
            )
            for name in self.artifacts
            if name.endswith(".pt")
        }
        self.names = [
            f"doublet_{name}_{direction}"
            for direction in ("window", "lower", "upper")
            for name in DOUBLET_NAMES
        ]
        self.names += [
            f"triplet_{name}_{direction}"
            for direction in ("window", "lower", "upper")
            for name in PHYSICS_NAMES
        ]
        self.names += ["doublet_joint", "triplet_joint", "new_joint"] + list(
            self.classifiers
        )

    def score_event(self, path, module_map, thresholds=None):
        start = time.monotonic()
        features = EventFeatures(load_event(path), module_map)
        doublets = features.doublets()
        doublet_scores = {}
        directions, doublet_levels = window_directions(
            self.doublet_windows, doublets["values"], doublets["groups"]
        )
        for direction, scores in directions.items():
            for column, name in enumerate(DOUBLET_NAMES):
                doublet_scores[f"doublet_{name}_{direction}"] = scores[:, column]
        d_joint = np.column_stack(
            [doublet_scores[f"doublet_{name}_window"] for name in DOUBLET_NAMES]
        ).min(axis=1)
        n_edges = features.edges.shape[1]
        graph_matrix = np.full((n_edges, len(self.names)), -np.inf)
        graph_scores = {name: graph_matrix[:, i] for i, name in enumerate(self.names)}
        supported = np.zeros(n_edges, dtype=bool)
        target_supported = np.zeros(n_edges, dtype=bool)
        protected = np.zeros(n_edges, dtype=bool)
        triplet_counts = np.zeros(3, dtype=np.int64)
        triplet_kept = {
            name: np.zeros((len(RETENTIONS), 3), dtype=np.int64) for name in self.names
        }
        fallback = np.zeros((4, 3), dtype=np.int64)
        invalid = np.zeros(3, dtype=np.int64)
        for batch in reconstruct(
            features.edges,
            features.modules,
            features.xyz,
            module_map,
            geometry=getattr(self, "geometry", None),
        ):
            supports = batch["supports"]
            supported[supports.ravel()] = True
            data = features.triplets(batch)
            selected = (
                data["pixel"] if self.pixel else np.ones(len(supports), dtype=bool)
            )
            target_supported[supports[data["label"] == 1].ravel()] = True
            protected[supports[~selected].ravel()] = True
            triplet_counts += np.bincount(data["label"][selected], minlength=3)
            invalid += np.bincount(
                data["label"][selected & ~np.isfinite(data["physics"]).all(axis=1)],
                minlength=3,
            )
            scores = {
                name: values[supports].min(axis=1)
                for name, values in doublet_scores.items()
            }
            scores["doublet_joint"] = d_joint[supports].min(axis=1)
            directions, levels = window_directions(
                self.triplet_windows, data["physics"], data["groups"]
            )
            for level in range(4):
                fallback[level] += np.bincount(
                    data["label"][selected & (levels == level)], minlength=3
                )
            for direction, values in directions.items():
                for column, name in enumerate(PHYSICS_NAMES):
                    scores[f"triplet_{name}_{direction}"] = values[:, column]
            scores["triplet_joint"] = directions["window"].min(axis=1)
            scores["new_joint"] = np.minimum(
                scores["triplet_joint"], scores["doublet_joint"]
            )
            for name, classifier in self.classifiers.items():
                scores[name] = np.full(len(supports), np.inf)
                if selected.any():
                    scores[name][selected] = classifier.score(
                        {key: value[selected] for key, value in data.items()}
                    )
            for name, score in scores.items():
                score[~selected] = np.inf
                if thresholds is not None:
                    for k, threshold in enumerate(thresholds[name]):
                        triplet_kept[name][k] += np.bincount(
                            data["label"][selected & (score >= threshold)], minlength=3
                        )
            accumulate_scores(
                graph_matrix,
                supports,
                np.column_stack([scores[name] for name in self.names]),
            )
        if not supported.all():
            raise ValueError(
                f"baseline reproduction failed for {path}: {(~supported).sum()} edges"
            )
        scoped_targets = features.edge_target & (
            features.edge_pixel if self.pixel else True
        )
        no_target_support = scoped_targets & ~target_supported
        details = dict(
            seconds=time.monotonic() - start,
            missing_edges=0,
            triplet_counts=triplet_counts.tolist(),
            invalid_physics=invalid.tolist(),
            triplet_fallback=fallback.tolist(),
            doublet_fallback=np.bincount(doublet_levels, minlength=4).tolist(),
            scoped_target_edges=int(scoped_targets.sum()),
            target_edges_without_target_triplet=int(no_target_support.sum()),
            unprotected_target_edges_without_target_triplet=int(
                (no_target_support & ~protected).sum()
            ),
        )
        return features, graph_scores, triplet_kept, details


def metrics(features, accepted, scope_pixel):
    event = features.event
    mapping = event.track_to_edge_map.numpy()
    found = mapping >= 0
    truth_kept = np.zeros(len(mapping), dtype=bool)
    truth_kept[found] = accepted[mapping[found]]
    target = features.truth_target
    scoped = features.edge_pixel if scope_pixel else np.ones(len(accepted), dtype=bool)
    truth_edges_all = event.track_edges.numpy()
    if not hasattr(features, "truth_regions"):
        volumes = features.volume[truth_edges_all.T]
        features.truth_regions = {
            name: np.isin(volumes, ids).all(axis=1)
            for name, ids in REGION_VOLUMES.items()
        }
    if not hasattr(features, "graph_regions"):
        volumes = features.volume[features.edges.T]
        features.graph_regions = {}
        for name, ids in REGION_VOLUMES.items():
            mask = np.isin(volumes, ids).all(axis=1)
            fakes = mask & ~features.edge_true
            features.graph_regions[name] = (
                mask,
                fakes,
                int(mask.sum()),
                int(fakes.sum()),
            )
    truth_scoped = (
        features.truth_regions["pixel"]
        if scope_pixel
        else np.ones(len(mapping), dtype=bool)
    )
    values = dict(
        edges=int(accepted.sum()),
        baseline_edges=len(accepted),
        scoped_edges=int((accepted & scoped).sum()),
        scoped_baseline_edges=int(scoped.sum()),
        target_kept=int((truth_kept & target).sum()),
        target_total=int(target.sum()),
        target_baseline=int((found & target).sum()),
        scoped_target_kept=int((truth_kept & target & truth_scoped).sum()),
        scoped_target_total=int((target & truth_scoped).sum()),
        scoped_target_baseline=int((found & target & truth_scoped).sum()),
        true_kept=int(truth_kept.sum()),
        true_total=len(mapping),
        true_baseline=int(found.sum()),
        fake_kept=int((accepted & ~features.edge_true).sum()),
        fake_baseline=int((~features.edge_true).sum()),
    )
    truth_edges = truth_edges_all[:, target]
    pid = event.track_particle_id.numpy()[target]
    if not hasattr(features, "component_cache"):
        features.component_cache = {}
        features.connectivity = TruthConnectivity(truth_edges, pid)

    def components_for(mask):
        key = np.packbits(mask).tobytes()
        if key not in features.component_cache:
            features.component_cache[key] = features.connectivity(mask)
        return features.component_cache[key]

    components = components_for(truth_kept[target])
    baseline = components_for(found[target])
    values.update(
        target_particles=len(components),
        connected3=int((components >= 3).sum()),
        baseline_connected3=int((baseline >= 3).sum()),
        largest_component_preserved=int((components >= baseline).sum()),
        largest_component_hits=int(components.sum()),
        baseline_largest_component_hits=int(baseline.sum()),
    )
    bins = {
        "pt": [1, 2, 5, 10, 100, float("inf")],
        "eta": [-3, -2, -1, 0, 1, 2, 3.00001],
        "d0": [-2, -1, -0.5, 0, 0.5, 1, 2.00001],
        "z0": [-150, -100, -50, 0, 50, 100, 150.00001],
    }
    values["bins"] = {}
    if not hasattr(features, "kinematic_cache"):
        features.kinematic_cache = {}
    for name, boundaries in bins.items():
        if name not in features.kinematic_cache:
            observable = getattr(event, "track_particle_" + name).numpy()
            features.kinematic_cache[name] = (
                observable,
                np.histogram(observable[target], boundaries)[0],
                np.histogram(observable[target & found], boundaries)[0],
            )
        observable, denominator, baseline_counts = features.kinematic_cache[name]
        kept_counts = np.histogram(observable[target & truth_kept], boundaries)[0]
        values["bins"][name] = dict(
            total=denominator.tolist(),
            baseline=baseline_counts.tolist(),
            kept=kept_counts.tolist(),
            boundaries=[v if np.isfinite(v) else "inf" for v in boundaries],
        )
    for name, mask in features.truth_regions.items():
        region = mask & target
        graph_mask, fake_mask, graph_baseline, fake_baseline = features.graph_regions[
            name
        ]
        values["bins"][name] = dict(
            total=[int(region.sum())],
            baseline=[int((region & found).sum())],
            kept=[int((region & truth_kept).sum())],
            graph_baseline=graph_baseline,
            graph_kept=int((graph_mask & accepted).sum()),
            fake_baseline=fake_baseline,
            fake_kept=int((fake_mask & accepted).sum()),
        )
    return values


def evaluate_event(study, module_map, path, output, role, thresholds):
    if output.exists():
        return None
    event_start = time.monotonic()
    features, scores, triplet_kept, details = study.score_event(
        path, module_map, thresholds
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if role == "calibration":
        targets = features.edge_target & (features.edge_pixel if study.pixel else True)
        np.savez(
            output.with_suffix(".npz"),
            **{name: values[targets] for name, values in scores.items()},
        )
    else:
        details["methods"] = {}
        for name, values in scores.items():
            details["methods"][name] = []
            for k, threshold in enumerate(thresholds[name]):
                result = metrics(features, values >= threshold, study.pixel)
                result["triplet_kept"] = triplet_kept[name][k].tolist()
                details["methods"][name].append(result)
    details["processing_seconds"] = time.monotonic() - event_start
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(details, indent=2) + "\n")
    temporary.replace(output)
    return {k: v for k, v in details.items() if k != "methods"}


def initialize_worker(models, device, map_path):
    global worker_study, worker_map
    torch.set_num_threads(1)
    worker_study = Study(models, device)
    worker_map = MapIndex.read(map_path)


def evaluate_worker(task):
    event_id, path, output, role, thresholds = task
    result = evaluate_event(worker_study, worker_map, path, output, role, thresholds)
    return dict(event=event_id, **result) if result is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--role", choices=["calibration", "test"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument(
        "--graphs", type=Path, help="verified staged copy of the frozen graphs"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    if args.graphs:
        staging = json.loads((args.graphs / "complete.json").read_text())
        if staging["manifest_sha256"] != sha256(args.manifest):
            raise ValueError("staged graphs belong to a different manifest")
    study = Study(args.models, args.device)
    if (
        study.config["manifest_sha256"] != sha256(args.manifest)
        or sha256(manifest["map"]) != manifest["map_sha256"]
    ):
        raise ValueError("manifest or map mismatch")
    if args.role == "test" and study.config["pilot"]:
        raise ValueError("pilot must not inspect final test events")
    args.output.mkdir(parents=True, exist_ok=True)
    evaluation_config = dict(
        manifest_sha256=sha256(args.manifest),
        artifacts=study.artifacts,
        retentions=RETENTIONS,
        scope=study.config["scope"],
        sources=source_hashes(["graph_evaluation.py", "evaluate.py"]),
    )
    config_path = args.output / "evaluation.json"
    if (
        config_path.exists()
        and json.loads(config_path.read_text()) != evaluation_config
    ):
        raise ValueError("evaluation configuration mismatch")
    config_path.write_text(json.dumps(evaluation_config, indent=2) + "\n")
    threshold_path = args.output / "thresholds.json"
    thresholds = (
        {
            name: list(map(float, values))
            for name, values in json.loads(threshold_path.read_text()).items()
        }
        if args.role == "test"
        else None
    )
    tasks = [
        (
            event_id,
            event_path(manifest, args.role, event_id, args.graphs),
            args.output / args.role / f"event{event_id}.json",
            args.role,
            thresholds,
        )
        for event_id in sorted(manifest["splits"][args.role])
        if not (args.output / args.role / f"event{event_id}.json").exists()
    ]
    if args.workers == 1:
        global worker_study, worker_map
        worker_study, worker_map = study, MapIndex.read(manifest["map"])
        for result in map(evaluate_worker, tasks):
            if result is not None:
                print(json.dumps(result), flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(args.models, args.device, manifest["map"]),
        ) as pool:
            for result in pool.map(evaluate_worker, tasks):
                if result is not None:
                    print(json.dumps(result), flush=True)
    if args.role == "calibration":
        thresholds = {}
        for name in study.names:
            samples = []
            for event_id in manifest["splits"]["calibration"]:
                with np.load(
                    args.output / "calibration" / f"event{event_id}.npz"
                ) as data:
                    samples.append(data[name])
            values = np.concatenate(samples)
            points = [
                retention_threshold(values, retention) for retention in RETENTIONS
            ]
            thresholds[name] = [v if np.isfinite(v) else str(v) for v in points]
        threshold_path.write_text(
            json.dumps(thresholds, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
