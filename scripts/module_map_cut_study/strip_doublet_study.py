"""Evaluate frozen original and cleaned maps before triplet cuts, on CPU."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import uproot
from numba import njit

from .core import target_mask
from .extract import load_event
from .manifest import sha256
from .strip_doublets import NAMES, RANGES, VOLUMES, coordinates, pair_values, scan

BASE = Path("/eos/project-i01/n/ngt2-4/gnn_colliderml")
MAPS = [
    BASE
    / "full_odd_meanrms4/module_maps/colliderml_full_meanrms4_80000evts.doublets.root",
    BASE / "full_odd_new_cuts/module_maps/selected_996_python_clean.doublets.root",
]
DEFAULT = Path("agent_doc/strip_doublets_20261103")


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    data = []
    for path in MAPS:
        with uproot.open(path) as f:
            data.append(f[f.keys()[0]].arrays(library="np"))
    modules = np.unique(
        np.concatenate([a[k] for a in data for k in ["Module1", "Module2"]])
    )
    keys = [
        np.searchsorted(modules, a["Module1"]) * len(modules)
        + np.searchsorted(modules, a["Module2"])
        for a in data
    ]
    union = np.unique(np.concatenate(keys))
    bounds = np.zeros((2, len(union), 4, 2))
    present = np.zeros((2, len(union)), bool)
    for m, (a, key) in enumerate(zip(data, keys)):
        assert len(np.unique(key)) == len(key)
        idx = np.searchsorted(union, key)
        present[m, idx] = True
        for v, name in enumerate(NAMES[:4]):
            bounds[m, idx, v, 0] = a[name + "min_12"]
            bounds[m, idx, v, 1] = a[name + "max_12"]
    pairs = np.column_stack([union // len(modules), union % len(modules)])
    ids = modules[pairs]
    volumes = ids >> 48
    layers = (ids >> 32) & 65535
    layer_keys, layer_ids = np.unique(
        np.column_stack([volumes[:, 0], layers[:, 0], volumes[:, 1], layers[:, 1]]),
        axis=0,
        return_inverse=True,
    )
    regions = np.full(len(pairs), 9)
    for g, volume in enumerate(VOLUMES):
        regions[(volumes[:, 0] == volume) & (volumes[:, 1] == volume)] = g
    source = Path(
        "agent_doc/module_map_extra_cuts/study_20260928/native_80k_20260929/comparison.json"
    )
    ids = json.loads(source.read_text())["ids"][:100]
    config = dict(
        ids=ids,
        maps=[dict(path=str(p), sha256=sha256(p)) for p in MAPS],
        topology_equal=bool(present.all()),
        n_pairs=len(pairs),
        bins=120,
        layer_keys=layer_keys.tolist(),
        ranges=RANGES.tolist(),
        source_manifest=str(source),
        source_sha256=sha256(source),
        map_names=["Original 4 RMS", "Cleaned selected map"],
        truth="Exact directed track_edges; label 2 passes existing target_mask",
        stage="Doublet module-pair windows, before any triplet cuts",
    )
    np.savez_compressed(
        output / "maps.npz",
        modules=modules,
        pairs=pairs,
        bounds=bounds,
        present=present,
        regions=regions,
        layer_ids=layer_ids,
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        json.dumps({k: config[k] for k in ["n_pairs", "topology_equal", "bins"]}),
        flush=True,
    )


@njit(cache=True)
def truth_values(coords, edges):
    result = np.empty((edges.shape[1], 8))
    for i in range(edges.shape[1]):
        result[i] = pair_values(coords[edges[0, i]], coords[edges[1, i]])
    return result


def truth_diagnostics(event, c, ct, maps, bins):
    edges = event.track_edges.numpy()
    values = [truth_values(c, edges), truth_values(ct, edges)]
    modules = maps["modules"]
    hi = np.searchsorted(modules, event.hit_module_id.numpy())
    valid = hi < len(modules)
    valid &= modules[np.minimum(hi, len(modules) - 1)] == event.hit_module_id.numpy()
    pair_keys = maps["pairs"][:, 0] * len(modules) + maps["pairs"][:, 1]
    ek = hi[edges[0]] * len(modules) + hi[edges[1]]
    idx = np.searchsorted(pair_keys, ek)
    covered = valid[edges].all(axis=0) & (idx < len(pair_keys))
    idx = np.minimum(idx, len(pair_keys) - 1)
    covered &= pair_keys[idx] == ek
    region = maps["regions"][idx]
    hist = np.zeros((2, 2, 2, 10, 8, bins + 3), np.int64)
    moments = np.zeros((2, 2, 10, 8, 6))
    counts = np.zeros((2, 2, 3), np.int64)
    labels = 1 + target_mask(event).astype(int)
    for m in range(2):
        support = covered & maps["present"][m, idx]
        b = maps["bounds"][m, idx]
        passed = support & (
            (values[0][:, :4] >= b[:, :, 0]) & (values[0][:, :4] <= b[:, :, 1])
        ).all(axis=1)
        for s, selected in enumerate([support, passed]):
            counts[m, s] = np.bincount(labels[selected], minlength=3)
            for g in range(10):
                take = selected & (region == g)
                for v, (lo, high) in enumerate(RANGES):
                    a, b = values[0][take, v], values[1][take, v]
                    finite = np.isfinite(a) & np.isfinite(b)
                    af, bf = a[finite], b[finite]
                    moments[m, s, g, v] = [
                        len(af),
                        af.sum(),
                        bf.sum(),
                        (af * af).sum(),
                        (bf * bf).sum(),
                        ((af - bf) ** 2).sum(),
                    ]
                    for k, arr in enumerate([a, b]):
                        edges_bin = np.linspace(lo, high, bins + 1)
                        j = np.searchsorted(edges_bin, arr, side="right")
                        j[~np.isfinite(arr)] = bins + 2
                        hist[m, s, k, g, v] = np.bincount(j, minlength=bins + 3)
    return hist, moments, counts


def evaluate(output, start, stop):
    config = json.loads((output / "config.json").read_text())
    maps = dict(np.load(output / "maps.npz"))
    destination = output / "events"
    destination.mkdir(exist_ok=True)
    for eid in config["ids"][start:stop]:
        path = destination / f"{eid}.npz"
        if path.exists():
            continue
        begin = time.monotonic()
        source = BASE / f"data_reading/valset/event{eid}-graph.pyg.gz"
        event = load_event(source)
        xyz = np.column_stack(
            [getattr(event, "hit_" + v).numpy() for v in "xyz"]
        ).astype(float)
        c = coordinates(xyz)
        ct = coordinates(
            np.column_stack(
                [getattr(event, "hit_true_" + v).numpy() for v in "xyz"]
            ).astype(float)
        )
        mid = event.hit_module_id.numpy()
        order = np.argsort(mid, kind="stable")
        inverse = np.empty(len(order), int)
        inverse[order] = np.arange(len(order))
        sorted_mid = mid[order]
        # Keep only hits belonging to the union topology.
        index = np.searchsorted(maps["modules"], sorted_mid)
        valid = index < len(maps["modules"])
        valid &= (
            maps["modules"][np.minimum(index, len(maps["modules"]) - 1)] == sorted_mid
        )
        order = order[valid]
        inverse[:] = -1
        inverse[order] = np.arange(len(order))
        offsets = np.r_[
            0, np.bincount(index[valid], minlength=len(maps["modules"])).cumsum()
        ]
        te = inverse[event.track_edges.numpy()]
        take = (te >= 0).all(axis=0)
        te, labels = te[:, take], 1 + target_mask(event)[take].astype(np.int64)
        truth_order = np.argsort(te[0], kind="stable")
        ptr = np.r_[0, np.bincount(te[0], minlength=len(order)).cumsum()]
        loaded = time.monotonic()
        arrays = scan(
            c[order],
            offsets,
            maps["pairs"],
            maps["bounds"],
            maps["present"],
            maps["regions"],
            maps["layer_ids"],
            ptr,
            te[1, truth_order],
            labels[truth_order],
            RANGES,
            config["bins"],
            len(config["layer_keys"]),
        )
        counted = time.monotonic()
        th, tm, tc = truth_diagnostics(event, c, ct, maps, config["bins"])
        counts, hist, joint, layers = arrays
        # Independent vectorized truth evaluation must match streaming labels exactly.
        np.testing.assert_array_equal(
            counts[:, :, 1:, :].sum(axis=(1, 3)), tc[:, 0, 1:]
        )
        np.testing.assert_array_equal(counts[:, :, 1:, 15].sum(axis=1), tc[:, 1, 1:])
        np.testing.assert_array_equal(joint.sum(axis=(3, 4)), counts[:, :, :, 15])
        np.testing.assert_array_equal(layers.sum(axis=1), counts.sum(axis=1))
        for m in range(2):
            for s, required in enumerate([15, 14, 13, 11, 7]):
                mask_indices = [i for i in range(16) if i & required == required]
                expected = counts[m][:, :, mask_indices].sum(axis=2)
                np.testing.assert_array_equal(
                    hist[m, s].sum(axis=-1), np.repeat(expected[:, :, None], 8, axis=2)
                )
        np.savez_compressed(
            path,
            counts=counts,
            hist=hist,
            joint=joint,
            layers=layers,
            truth_hist=th,
            truth_moments=tm,
        )
        status = dict(
            event=eid,
            hits=len(mid),
            load_seconds=loaded - begin,
            scan_seconds=counted - loaded,
            seconds=time.monotonic() - begin,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            candidate_counts=counts.sum(axis=(1, 2, 3)).tolist(),
            accepted_counts=counts[:, :, :, 15].sum(axis=(1, 2)).tolist(),
            audit="truth enumeration, stage containment and histogram totals passed",
        )
        path.with_suffix(".json").write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=2)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output)
    else:
        evaluate(args.output, args.start, args.stop)


if __name__ == "__main__":
    main()
