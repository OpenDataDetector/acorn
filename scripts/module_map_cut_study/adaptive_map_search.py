"""Matched legacy/full adaptive searches with exact native graph evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
import pickle
import resource
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

BASE = Path("agent_doc/module_map_research_20261001").resolve()
RUN = BASE / "adaptive"
SOURCE = BASE / "refinement"
SYMMETRY = Path("agent_doc/odd_symmetry_20260930").resolve()
GROUPS = {
    "z0": [0, 4],
    "dphi": [1, 5],
    "phiSlope": [2, 6],
    "deta": [3, 7],
    "diff_dydx": [8],
    "diff_dzdr": [9],
    "circle_d0": [10],
    "curvature": [11],
    "delta_curvature": [12],
    "z_residual": [13],
}
MODES = ["none", "rotation", "reflection", "combined"]
CAPS = ["none", "0.5", "1", "1.5", "2", "4"]
NATIVE = Path("agent_doc/mmg_native_20261001").resolve()
ROOT_COMMAND = [
    "bash",
    "/shared/run_in_env.sh",
    "/shared/.local/bin/uv",
    "run",
    "--no-project",
    "--python",
    "/cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/bin/python3",
    "--with",
    "numpy",
    "--with",
    "scipy",
    "--with",
    "pandas",
    "--with",
    "numba",
    "--with",
    "uproot",
    "--with",
    "pyyaml",
    "python",
]


def prepare_cache():
    import uproot
    from .symmetry_maps import FEATURES, statistics

    RUN.mkdir(exist_ok=True)
    mods = np.load(SOURCE / "modules.npy")
    cfg = json.loads((SOURCE / "study.json").read_text())
    with uproot.open(Path(cfg["original"]) / "merged/through_1000.triplets.root") as f:
        raw = f["TreeModuleTriplet"].arrays(library="np")
    rawmods = np.column_stack([raw[f"Module{i}"] for i in (1, 2, 3)])
    order = np.lexsort(rawmods.T[::-1])
    np.testing.assert_array_equal(rawmods[order], mods)
    topo = np.load(SYMMETRY / "topology.npz")
    idx = topo["source_index"]
    idx = idx[np.lexsort(topo["modules"][idx].T[::-1])]
    np.testing.assert_array_equal(topo["modules"][idx], mods)
    cache = np.lib.format.open_memmap(
        RUN / "moments.npy", mode="w+", dtype="float64", shape=(4, 14, 4, len(mods))
    )
    for m, mode in enumerate(MODES):
        pooled = np.load(SYMMETRY / "statistics" / (mode + ".npz")) if m else None
        for j, name in enumerate(FEATURES):
            s = pooled[name][idx] if m else statistics(raw, name)[order]
            n = s[:, 0]
            mean = np.divide(s[:, 3], n, out=np.zeros(len(n)), where=n > 0)
            sigma = np.sqrt(
                np.maximum(
                    0,
                    np.divide(s[:, 4], n, out=np.zeros(len(n)), where=n > 0)
                    - mean**2,
                )
            )
            cache[m, j] = [
                mean,
                sigma,
                np.where(n > 0, s[:, 1], -np.inf),
                np.where(n > 0, s[:, 2], np.inf),
            ]
        if pooled:
            pooled.close()
        print("Prepared moments", mode, flush=True)
    cache.flush()
    from .manifest import sha256

    (RUN / "cache.json").write_text(
        json.dumps(
            dict(
                source=str(SOURCE),
                statistics=str(
                    Path(cfg["original"]) / "merged/through_1000.triplets.root"
                ),
                raw_sha256=cfg["raw_sha256"],
                moments_sha256=sha256(RUN / "moments.npy"),
                source_bounds_sha256=sha256(SOURCE / "bounds_sorted.npy"),
            ),
            indent=2,
        )
    )


def distributions(arm):
    from optuna.distributions import CategoricalDistribution, FloatDistribution

    d = {"pool_old": CategoricalDistribution(MODES)}
    d.update(
        {
            f"n_{g}": FloatDistribution(2, 6 if max(cols) < 10 else 12)
            for g, cols in GROUPS.items()
            if arm == "full" or max(cols) < 10
        }
    )
    return d


def parameters(trial, arm):
    p = {"pool_old": trial.suggest_categorical("pool_old", MODES)}
    if p["pool_old"] != "none":
        p["dphi_local"] = trial.suggest_categorical("dphi_local", [False, True])
        p["cap"] = trial.suggest_categorical("cap", CAPS)
    for g, cols in GROUPS.items():
        if arm == "full" or max(cols) < 10:
            p["n_" + g] = trial.suggest_float("n_" + g, 2, 6 if max(cols) < 10 else 12)
    if arm == "full":
        p["pool_new"] = trial.suggest_categorical("pool_new", MODES)
    return p


def settings(p, arm):
    result = []
    for j in range(14):
        g = next(g for g, cols in GROUPS.items() if j in cols)
        enabled = j < 10 or arm == "full"
        mode = p["pool_old"] if j < 10 else p.get("pool_new", "none")
        if j in (1, 5) and p.get("dphi_local", False):
            mode = "none"
        cap = p.get("cap", "none") if j < 10 and mode != "none" else "none"
        result.append(
            dict(
                enabled=enabled,
                estimator="rms",
                pooling=mode,
                n_sigma=p.get("n_" + g, 4),
                expansion_cap_sigma=None if cap == "none" else float(cap),
            )
        )
    return result


def make_bounds(p, arm):
    cache = np.load(RUN / "moments.npy", mmap_mode="r")
    frozen = np.load(SOURCE / "bounds_sorted.npy", mmap_mode="r")
    mods = np.load(SOURCE / "modules.npy")
    cuts = settings(p, arm)
    bounds = np.tile([-np.inf, np.inf], (len(mods), 14, 1))

    def window(j, mode, n):
        m = MODES.index(mode)
        if n == 4:
            return frozen[m, :, j].copy()
        mean, sigma, lo, hi = cache[m, j]
        b = np.column_stack(
            [np.maximum(lo, mean - n * sigma), np.minimum(hi, mean + n * sigma)]
        )
        empty = ~np.isfinite(lo) & ~np.isfinite(hi)
        b[empty] = [-np.inf, np.inf]
        return b

    for j, c in enumerate(cuts):
        if not c["enabled"]:
            continue
        b = window(j, c["pooling"], c["n_sigma"])
        if c["expansion_cap_sigma"] is not None:
            local = window(j, "none", c["n_sigma"])
            delta = c["expansion_cap_sigma"] * cache[0, j, 1]
            b[:, 0] = np.maximum(b[:, 0], local[:, 0] - delta)
            b[:, 1] = np.minimum(b[:, 1], local[:, 1] + delta)
        bounds[:, j] = b
    assert not np.isnan(bounds).any()
    # A disjoint capped intersection rejects that triplet. Retaining its row
    # preserves the fixed topology; the native inclusive checks reject it.

    return bounds


def export(task):
    import ROOT as r
    from .symmetry_maps import FEATURES, columns
    from .symmetry_root_export import validate_native_schema

    arm, number, p = task
    folder = RUN / arm / f"trial_{number:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / "map"
    mods = np.load(SOURCE / "modules.npy")
    cuts = settings(p, arm)
    bounds = make_bounds(p, arm)

    def write(suffix, tree, values):
        frame = r.RDF.FromNumpy(values)
        for k in ("Module1", "Module2", "Module3"):
            if k in values:
                frame = frame.Redefine(k, f"static_cast<ULong_t>({k})")
        frame.Snapshot(tree, str(prefix) + suffix)
        validate_native_schema(Path(str(prefix) + suffix))

    values = {f"Module{i+1}": mods[:, i].astype(np.uint64) for i in range(3)}
    values["MMG_min_version"] = np.full(len(mods), 1.3, dtype=np.float32)
    values["Occurence"] = np.zeros(len(mods), dtype=np.uint32)
    for j, name in enumerate(FEATURES[:10] if arm == "old" else FEATURES):
        lo, hi, *_ = columns(name)
        values[lo], values[hi] = bounds[:, j, 0], bounds[:, j, 1]
    write(".triplets.root", "TreeModuleTriplet", values)
    # Cache the fixed pair topology once per exporter process.
    global PAIRS, INVERSE
    if "PAIRS" not in globals():
        PAIRS, INVERSE = np.unique(
            np.concatenate([mods[:, :2], mods[:, 1:]]), axis=0, return_inverse=True
        )
    values = {
        "Module1": PAIRS[:, 0].astype(np.uint64),
        "Module2": PAIRS[:, 1].astype(np.uint64),
        "MMG_min_version": np.full(len(PAIRS), 1.3, dtype=np.float32),
    }
    for j, variable in enumerate(("z0", "dphi", "phiSlope", "deta")):
        lo, hi = np.full(len(PAIRS), np.inf), np.full(len(PAIRS), -np.inf)
        np.minimum.at(lo, INVERSE, np.r_[bounds[:, j, 0], bounds[:, j + 4, 0]])
        np.maximum.at(hi, INVERSE, np.r_[bounds[:, j, 1], bounds[:, j + 4, 1]])
        values[variable + "min_12"], values[variable + "max_12"] = lo, hi
    write(".doublets.root", "TreeModuleDoublet", values)
    import yaml

    raw = json.loads((RUN / "cache.json").read_text())
    recipe = dict(
        schema_version=1,
        statistics=raw["statistics"],
        geometry="/eos/user/b/bhuth/odd-json/odd-gen1-detectors.csv",
        output_prefix=str(prefix),
        topology="original",
        cuts=dict(zip(FEATURES, cuts)),
    )
    (folder / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    from .manifest import sha256

    (folder / "export.json").write_text(
        json.dumps(
            dict(
                arm=arm,
                trial=number,
                params=p,
                legacy_schema=arm == "old",
                map_sha256=sha256(str(prefix) + ".triplets.root"),
                doublets_sha256=sha256(str(prefix) + ".doublets.root"),
            ),
            indent=2,
        )
    )
    return str(folder)


def prepare_events(ids):
    """Persist only graph inputs and selected truth keys, one full event at a time."""
    import gc
    import shutil
    from .extract import load_event
    from .core import target_mask

    folder = RUN / "event_inputs"
    folder.mkdir(exist_ok=True)
    cfg = json.loads((SOURCE / "study.json").read_text())
    for event_id in ids:
        path = folder / f"{event_id}.npz"
        if path.exists():
            continue
        source = (
            Path("/scratch/bhuth-native80k-validation-20260930")
            / f"event{event_id}.pyg.gz"
        )
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(cfg["graphs"]) / "valset" / source.name, source)
        e = load_event(source)
        truth = e.track_edges.numpy()[:, target_mask(e)]
        values = {
            k: getattr(e, k).numpy()
            for k in ("hit_id", "hit_module_id", "hit_x", "hit_y", "hit_z")
        }
        values["truth"] = truth[0].astype(np.int64) * len(e.hit_id) + truth[1]
        temporary = path.with_suffix(".partial.npz")
        np.savez(temporary, **values)
        temporary.replace(path)
        del e, truth, values
        gc.collect()
        print("Prepared compact event", event_id, flush=True)


def init_evaluator(arm, ids):
    sys.path.insert(
        0, str(NATIVE / ("baseline_python" if arm == "old" else "native_python"))
    )
    import pymmg
    import torch
    from .extract import MapIndex

    assert bool(getattr(pymmg, "supported_triplet_cuts", ())) == (arm == "full")
    torch.set_num_threads(1)
    global EVENT_IDS, INDEX
    INDEX = MapIndex.read(SOURCE / "maps/candidate.triplets.root")
    EVENT_IDS = ids


def evaluate(folder):
    import pymmg
    import torch
    from types import SimpleNamespace
    from .native_comparison import build_edges

    folder = Path(folder)
    start = time.monotonic()
    builder = pymmg.GraphBuilder(str(folder / "map"))
    rows = []
    checkpoint = folder / "event_checkpoint.json"
    if checkpoint.exists():
        rows = json.loads(checkpoint.read_text())
        assert [r["event"] for r in rows] == EVENT_IDS[: len(rows)]
    for i in EVENT_IDS[len(rows) :]:
        with np.load(RUN / "event_inputs" / f"{i}.npz") as f:
            e = SimpleNamespace(
                **{
                    k: torch.from_numpy(f[k])
                    for k in ("hit_id", "hit_module_id", "hit_x", "hit_y", "hit_z")
                }
            )
            truth = f["truth"]
        edges = build_edges(builder, INDEX, e)
        encoded = np.sort(edges[0].astype(np.int64) * len(e.hit_id) + edges[1])
        pos = np.searchsorted(encoded, truth)
        keep = pos < len(encoded)
        if len(encoded):
            keep &= encoded[np.minimum(pos, len(encoded) - 1)] == truth
        rows.append(
            dict(
                event=i,
                edges=edges.shape[1],
                target_kept=int(keep.sum()),
                target_total=len(truth),
            )
        )
        temporary = checkpoint.with_suffix(".partial.json")
        temporary.write_text(json.dumps(rows))
        temporary.replace(checkpoint)
        del e, truth, edges, encoded, pos, keep
    data = json.loads((folder / "export.json").read_text())
    data.update(
        events=rows,
        mean_edges=float(np.mean([r["edges"] for r in rows])),
        efficiency=100
        * sum(r["target_kept"] for r in rows)
        / sum(r["target_total"] for r in rows),
        seconds=time.monotonic() - start,
        backend=pymmg.__file__,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (folder / "result.json").write_text(json.dumps(data, indent=2))
    return data


def parse_option(option):
    if option.startswith("cap"):
        cap = {"05": "0.5", "1": "1", "15": "1.5", "2": "2", "4": "4"}.get(option[3:])
        return ("combined", 4.0, cap) if cap else None
    if option[0] not in "urfc":
        return None
    n = {
        "2": 2.0,
        "25": 2.5,
        "3": 3.0,
        "35": 3.5,
        "4": 4.0,
        "425": 4.25,
        "45": 4.5,
        "5": 5.0,
        "6": 6.0,
        "7": 7.0,
        "8": 8.0,
        "9": 9.0,
        "10": 10.0,
        "12": 12.0,
    }.get(option[1:])
    return (
        (
            dict(u="none", r="rotation", f="reflection", c="combined")[option[0]],
            n,
            "none",
        )
        if n
        else None
    )


def seed_parameters(recipe, arm):
    if (
        not recipe
        or (arm == "old" and recipe[10:] != ["off"] * 4)
        or (arm == "full" and "off" in recipe)
    ):
        return None
    parsed = [parse_option(x) for x in recipe[: 10 if arm == "old" else 14]]
    if any(x is None for x in parsed):
        return None
    pool, _, cap = parsed[0]
    if any(parsed[j][0] != pool or parsed[j][2] != cap for j in [2, 3, 4, 6, 7, 8, 9]):
        return None
    p = dict(pool_old=pool)
    if pool != "none":
        if parsed[1][0] not in [pool, "none"]:
            return None
        p.update(dphi_local=parsed[1][0] == "none", cap=cap)
    elif parsed[1][0] != "none":
        return None
    for g, cols in GROUPS.items():
        if arm == "old" and min(cols) >= 10:
            continue
        if any(parsed[j] != parsed[cols[0]] for j in cols):
            return None
        n = parsed[cols[0]][1]
        if not 2 <= n <= (6 if max(cols) < 10 else 12):
            return None
        p["n_" + g] = n
    if arm == "full":
        if any(
            parsed[j][0] != parsed[10][0] or parsed[j][2] != "none"
            for j in range(10, 14)
        ):
            return None
        p["pool_new"] = parsed[10][0]
    # Guard the entire conversion, including dphi cap semantics.
    actual = settings(p, arm)
    for j, expected in enumerate(parsed):
        c = actual[j]
        got = (
            c["pooling"],
            c["n_sigma"],
            "none"
            if c["expansion_cap_sigma"] is None
            else str(c["expansion_cap_sigma"]).removesuffix(".0"),
        )
        if got != expected:
            return None
    return p


def constraints(trial):
    return [99.0 - trial.user_attrs["efficiency"]]


def search(budget, batch, seed):
    sys.path.append("/scratch/.cache/mmg-optuna-4.5")
    import optuna
    from optuna.distributions import CategoricalDistribution
    from .map_research_tradeoff import collect
    from .manifest import sha256

    limit_path = Path("/sys/fs/cgroup/memory.max")
    limit = limit_path.read_text().strip() if limit_path.exists() else "max"
    if limit == "max":
        raise RuntimeError("Determine the pod memory limit before starting this search")
    if batch != 1:
        raise ValueError(
            "Use batch=1: one streaming evaluator per arm and two exporters"
        )
    if int(limit) < 32 * 1024**3:
        raise RuntimeError(
            "This search requires a verified pod memory limit of at least 32 GiB"
        )
    history = collect()
    points = history["points"]
    ceiling = next(p["efficiency"] for p in points if p["name"] == "old_rms4")
    spec = dict(
        budget_per_arm=budget,
        batch_per_arm=batch,
        seed=seed,
        ids=history["ids"],
        efficiency_floor=99.0,
        efficiency_ceiling=ceiling,
        topology="original",
        rms_old=[2, 6],
        rms_new=[2, 12],
        pooling=MODES,
        caps=CAPS,
        tied_groups=GROUPS,
        optuna_version=optuna.__version__,
        objective="minimize mean edges and efficiency deficit capped at original efficiency",
        code_sha256=sha256(Path(__file__)),
    )
    specpath = RUN / "search.json"
    if specpath.exists():
        previous = json.loads(specpath.read_text())
        runtime_keys = {"batch_per_arm", "code_sha256"}
        assert {k: v for k, v in previous.items() if k not in runtime_keys} == {
            k: v for k, v in spec.items() if k not in runtime_keys
        }
        if previous != spec:
            journal = RUN / "runtime_changes.json"
            changes = json.loads(journal.read_text()) if journal.exists() else []
            changes.append(
                dict(
                    previous=previous,
                    current=spec,
                    reason="Bounded-memory streaming and reduced worker concurrency",
                )
            )
            journal.write_text(json.dumps(changes, indent=2))
            specpath.write_text(json.dumps(spec, indent=2))
    else:
        specpath.write_text(json.dumps(spec, indent=2))
    prepare_events(history["ids"])
    studies, pools = {}, {}
    for arm in ["old", "full"]:
        sampler = optuna.samplers.TPESampler(
            seed=seed + (arm == "full"),
            multivariate=True,
            group=True,
            constant_liar=True,
            n_startup_trials=16,
            constraints_func=constraints,
        )
        sampler_path = RUN / (arm + "_sampler.pkl")
        if sampler_path.exists():
            with sampler_path.open("rb") as f:
                sampler = pickle.load(f)
        study = optuna.create_study(
            study_name=arm,
            storage="sqlite:///" + str(RUN / "search.sqlite3"),
            load_if_exists=True,
            directions=["minimize", "minimize"],
            sampler=sampler,
        )
        studies[arm] = study
        if not study.trials:
            seen = set()
            for point in points:
                p = seed_parameters(point["recipe"], arm)
                if p is None or json.dumps(p, sort_keys=True) in seen:
                    continue
                seen.add(json.dumps(p, sort_keys=True))
                ds = distributions(arm)
                if p["pool_old"] != "none":
                    ds.update(
                        dphi_local=CategoricalDistribution([False, True]),
                        cap=CategoricalDistribution(CAPS),
                    )
                if arm == "full":
                    ds["pool_new"] = CategoricalDistribution(MODES)
                trial = optuna.trial.create_trial(
                    params=p,
                    distributions=ds,
                    values=[
                        point["mean_edges"] / 1e6,
                        max(0, ceiling - point["efficiency"]),
                    ],
                    user_attrs=dict(
                        efficiency=point["efficiency"], seed_source=point["name"]
                    ),
                    system_attrs={"constraints": (99.0 - point["efficiency"],)},
                )
                study.add_trial(trial)
            print("Seeded", arm, len(seen), flush=True)
        for frozen in study.trials:
            if frozen.state != optuna.trial.TrialState.RUNNING:
                continue
            result_path = RUN / arm / f"trial_{frozen.number:04d}" / "result.json"
            if result_path.exists():
                data = json.loads(result_path.read_text())
                trial = optuna.Trial(study, frozen._trial_id)
                trial.set_user_attr("efficiency", data["efficiency"])
                study.tell(
                    trial,
                    [data["mean_edges"] / 1e6, max(0, ceiling - data["efficiency"])],
                )
        pools[arm] = ProcessPoolExecutor(
            max_workers=batch,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_evaluator,
            initargs=(arm, history["ids"]),
        )
    try:
        for iteration in range((budget + batch - 1) // batch):
            tasks, live = [], {}
            for arm, study in studies.items():
                count = sum(
                    "seed_source" not in t.user_attrs
                    and t.state == optuna.trial.TrialState.COMPLETE
                    for t in study.trials
                )
                pending = [
                    t
                    for t in study.trials
                    if t.state == optuna.trial.TrialState.RUNNING
                ][:batch]
                for frozen in pending:
                    trial = optuna.Trial(study, frozen._trial_id)
                    tasks.append((arm, trial.number, frozen.params))
                    live[arm, trial.number] = trial
                for _ in range(
                    min(batch - len(pending), budget - count - len(pending))
                ):
                    trial = study.ask()
                    p = parameters(trial, arm)
                    tasks.append((arm, trial.number, p))
                    live[arm, trial.number] = trial
            if not tasks:
                break
            path = RUN / "export_batch.json"
            path.write_text(json.dumps(tasks))
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            with (RUN / "export.log").open("a") as log:
                subprocess.run(
                    ROOT_COMMAND
                    + [
                        "-m",
                        "scripts.module_map_cut_study.adaptive_map_search",
                        "export",
                        "--batch-file",
                        str(path),
                        "--batch",
                        str(2 * batch),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            futures = {}
            for arm, number, _ in tasks:
                folder = RUN / arm / f"trial_{number:04d}"
                futures[pools[arm].submit(evaluate, str(folder))] = (
                    arm,
                    number,
                    folder,
                )
            for future in as_completed(futures):
                arm, number, folder = futures[future]
                data = future.result()
                trial = live[arm, number]
                trial.set_user_attr("efficiency", data["efficiency"])
                studies[arm].tell(
                    trial,
                    [data["mean_edges"] / 1e6, max(0, ceiling - data["efficiency"])],
                )
                print(
                    json.dumps(
                        {
                            k: data[k]
                            for k in [
                                "arm",
                                "trial",
                                "mean_edges",
                                "efficiency",
                                "seconds",
                            ]
                        }
                    ),
                    flush=True,
                )
                # Recreate selected maps from their saved recipes after selection.
                for suffix in [".triplets.root", ".doublets.root"]:
                    Path(str(folder / "map") + suffix).unlink()
            for arm, study in studies.items():
                with (RUN / (arm + "_sampler.pkl")).open("wb") as f:
                    pickle.dump(study.sampler, f)
            (RUN / "status.json").write_text(
                json.dumps(
                    dict(
                        iteration=iteration + 1,
                        per_arm_new_trials=(iteration + 1) * batch,
                    )
                )
            )
    finally:
        for pool in pools.values():
            pool.shutdown()
    (RUN / "complete.json").write_text(json.dumps(spec, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["cache", "export", "search", "events"])
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261001)
    p.add_argument("--batch-file", type=Path)
    a = p.parse_args()
    if a.action == "cache":
        prepare_cache()
    elif a.action == "events":
        prepare_events(json.loads((SOURCE / "study.json").read_text())["ids"])
    elif a.action == "export":
        tasks = json.loads(a.batch_file.read_text())
        with ProcessPoolExecutor(
            max_workers=a.batch, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for x in pool.map(export, tasks):
                print(x, flush=True)
    else:
        search(a.budget, a.batch, a.seed)


if __name__ == "__main__":
    main()
